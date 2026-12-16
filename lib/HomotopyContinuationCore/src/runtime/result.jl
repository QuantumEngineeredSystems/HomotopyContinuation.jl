# Singular endpoints merge by proximity at `atol` and `rtol`. Two regular endpoints
# merge only when they agree to within their own accuracy, because a root resolved to
# machine precision is distinct from any other however close it lies, and `rtol` is far
# coarser than that. An exact Newton step reports accuracy zero, so the radius adds
# `2 eps()`, the spread measured between refined endpoints of one root; no more, since
# merging distinct roots is the worse error. A regular endpoint that coincides with one inside a singular cluster joins that
# cluster, so a root is listed once. A cluster of regular endpoints alone keeps
# multiplicity 1, which keeps it regular; the paths it absorbed are counted, since they
# signal path jumping.
function cluster_solutions(
        path_results::Vector{PathResult}, atol::Float64, rtol::Float64,
        actions::GroupActions,
    )::Tuple{Vector{Vector{Int}}, Vector{Int}, Int}
    multiplicity = zeros(Int, length(path_results))
    success_idx = findall(is_success, path_results)
    isempty(success_idx) && return (Vector{Int}[], multiplicity, 0)
    points = [path_results[i].solution for i in success_idx]
    norms = Float64[InfNorm()(x) for x in points]
    singular = BitVector(path_results[i].singular for i in success_idx)
    P = LowestIndexPartition(length(points))
    alone = trues(length(points))
    if any(singular)
        merge_matching_pairs!(
            P, (j, l) -> singular[j] || singular[l], points, norms, InfNorm(), atol, rtol,
        )
        fill!(alone, false)
        for group in partition_groups(P, eachindex(points))
            length(group) == 1 && (alone[only(group)] = !singular[only(group)])
        end
    end
    accuracy = Float64[path_results[i].accuracy for i in success_idx]
    # Only regular pairs merge here, so singular accuracies never widen the search.
    max_reg_acc = 0.0
    @inbounds for j in eachindex(accuracy)
        if !singular[j] && isfinite(accuracy[j]) && accuracy[j] > max_reg_acc
            max_reg_acc = accuracy[j]
        end
    end
    max_tol = 8 * max_reg_acc + 2 * eps()
    foreach_candidate_pair(points, norms, InfNorm(), max_tol, max_tol) do j, l
        (singular[j] || singular[l]) && return
        tol = min(8 * max(accuracy[j], accuracy[l]) + 2 * eps(), max_tol)
        if points_match(InfNorm(), points[j], points[l], norms[j], norms[l], tol, tol)
            merge_sets!(P, j, l)
        end
    end
    # Before the orbit merge, so that the group sizes are the multiplicities.
    groups = partition_groups(P, eachindex(points))
    coincident_paths = 0
    for group in groups
        is_regular = all(j -> alone[j], group)
        is_regular && (coincident_paths += length(group) - 1)
        for j in group
            multiplicity[success_idx[j]] = is_regular ? 1 : length(group)
        end
    end
    merge_orbits!(P, points, norms, InfNorm(), atol, rtol, actions)
    groups = partition_groups(P, eachindex(points))
    return ([success_idx[g] for g in groups], multiplicity, coincident_paths)
end

"""
    AbstractSolutionResult

Supertype of the results that hold a set of solution points, each backed by a
[`PathResult`](@ref). `solutions`, `nsolutions`, `results` and `real_solutions`
are defined once for all of them against `path_results`.
"""
abstract type AbstractSolutionResult end

"""
    Result

What a path-tracking [`solve`](@ref) returns: one [`PathResult`](@ref) per tracked
path, [`npaths`](@ref) of them, with the successful endpoints clustered into
distinct solutions, so that no solution is listed twice. Endpoints within the
clustering tolerance of a singular endpoint form one singular solution of that
[`multiplicity`](@ref). Regular endpoints that agree to within their
[`accuracy`](@ref) form one regular solution of multiplicity 1; as several paths
reaching one regular root signal path jumping, `statistics(r).coincident_paths`
counts the paths so absorbed.

[`solutions`](@ref), [`nsolutions`](@ref) and [`results`](@ref) see the distinct
nonsingular solutions unless their `singularity` filter says otherwise.
[`path_results`](@ref) returns every path, failed and diverging ones included.
"""
struct Result <: AbstractSolutionResult
    path_results::Vector{PathResult}
    tracked_paths::Int
    seed::UInt32
    clusters::Vector{Vector{Int}}
    multiplicity::Vector{Int}
    coincident_paths::Int
end

function build_result!(
        path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32,
    )::Result
    clusters, multiplicity, coincident_paths = cluster_solutions(
        path_results, DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL, GroupActions(),
    )
    @inbounds for i in eachindex(path_results, multiplicity)
        m = multiplicity[i]
        pr = path_results[i]
        m != pr.multiplicity && (path_results[i] = with_multiplicity(pr, m))
    end
    return Result(path_results, tracked_paths, seed, clusters, multiplicity, coincident_paths)
end

function Result(path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32)
    clusters, multiplicity, coincident_paths = cluster_solutions(
        path_results, DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL, GroupActions(),
    )
    prs = PathResult[with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(path_results)]
    return Result(prs, tracked_paths, seed, clusters, multiplicity, coincident_paths)
end

"""
    recluster(r::Result; group_actions = (), max_orbit_size = 10_000,
              atol = DEFAULT_CLUSTER_ATOL, rtol = DEFAULT_CLUSTER_RTOL)

Redo the solution clustering of `r` and return the reclustered [`Result`](@ref).

With `group_actions` (generators of a symmetry group, see [`orbit`](@ref)),
solutions in a common orbit are collapsed into one cluster, so `nsolutions`,
`results` and `solutions` count and return orbits rather than individual points,
represented by their lowest-numbered path. `multiplicity` is unaffected by the
collapse.

`atol` and `rtol` set the merge tolerance, by the rule of [`clusters`](@ref): two
endpoints match when every coordinate satisfies
`|xᵢ - yᵢ| ≤ max(atol, rtol * max(|xᵢ|, |yᵢ|))`. A pair is merged by this rule only
if at least one of the two endpoints is singular. Two regular endpoints merge, whatever
`atol` and `rtol`, only when every coordinate satisfies
`|xᵢ - yᵢ| ≤ (8 a + 2 eps()) * max(1, |xᵢ|, |yᵢ|)` with `a` the larger of their
[`accuracy`](@ref) values, so two regular roots resolved apart stay
distinct however close they lie. A regular endpoint that so matches one inside a
singular cluster joins that cluster. As a regular endpoint has accuracy at most `singular_accuracy` (see
[`EndgameOptions`](@ref)), raising that option raises the regular merge radius.
Orbit collapse matches a solution against the images of another by the
`atol`/`rtol` rule, and applies to regular endpoints too.

## Example
```julia
julia> @polyvar x y;

julia> r = solve(System([x^2 + y^2 - 5, x * y - 2]));

julia> nsolutions(r)
4

julia> nsolutions(recluster(r; group_actions = s -> [s[2], s[1]]))
2
```
"""
function recluster(
        r::Result;
        group_actions = (),
        max_orbit_size::Integer = DEFAULT_MAX_ORBIT_SIZE,
        atol::Float64 = DEFAULT_CLUSTER_ATOL,
        rtol::Float64 = DEFAULT_CLUSTER_RTOL,
    )::Result
    clusters, multiplicity, coincident_paths = cluster_solutions(
        r.path_results, atol, rtol, GroupActions(group_actions, max_orbit_size),
    )
    prs = PathResult[
        with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(r.path_results)
    ]
    return Result(prs, r.tracked_paths, r.seed, clusters, multiplicity, coincident_paths)
end

"""
    path_results(r::Result)

The full vector of per-path [`PathResult`](@ref)s, including failures and
excess solutions. Use this for path-level diagnostics; `results(r)` returns
only the deduplicated successful solutions.
"""
path_results(r::Result)::Vector{PathResult} = r.path_results

solution_indices(r::AbstractSolutionResult) = eachindex(path_results(r))
solution_indices(r::Result) = (first(c) for c in r.clusters)

"""
    Singularity.ANY
    Singularity.NONSINGULAR
    Singularity.SINGULAR

Which solutions the `singularity` filter of [`solutions`](@ref),
[`nsolutions`](@ref), [`results`](@ref) and [`real_solutions`](@ref) keeps: all of
them, only the non-singular ones (the default), or only the singular ones.
"""
@enumx Singularity::Int8 begin
    ANY
    NONSINGULAR
    SINGULAR
end

@inline function passes_filter(
        pr::PathResult, only_real::Bool, singularity::Singularity.T,
        real_tol::Float64,
    )::Bool
    singularity == Singularity.NONSINGULAR && counts_as_singular(pr) && return false
    singularity == Singularity.SINGULAR && !counts_as_singular(pr) && return false
    only_real && !is_real(pr; real_tol = real_tol) && return false
    return true
end

"""
    npaths(r::Result) -> Int

The number of paths the solve tracked, failed and diverging ones included.
"""
npaths(r::Result)::Int = r.tracked_paths

"""
    statistics(r::Result) -> NamedTuple

The paths of the run counted by outcome, and its seed:
* `success`, `at_infinity`, `excess_solution`, `failed`: the paths for which
  [`is_success`](@ref), [`is_at_infinity`](@ref), [`is_excess_solution`](@ref)
  and [`is_failed`](@ref) hold; every path has exactly one of these outcomes, so
  they sum to [`npaths`](@ref);
* `coincident_paths`: the successful paths whose regular endpoint was merged into
  that of another path (see [`Result`](@ref)); a positive count signals path
  jumping, so some regular solutions may be missing;
* `seed`: the seed of the run, which reproduces it.

Solution counts are [`nsolutions`](@ref) with its filters.
"""
function statistics(
        r::Result,
    )::@NamedTuple{
        success::Int, at_infinity::Int, excess_solution::Int, failed::Int,
        coincident_paths::Int, seed::UInt32,
    }
    prs = r.path_results
    return (;
        success = count(is_success, prs), at_infinity = count(is_at_infinity, prs),
        excess_solution = count(is_excess_solution, prs), failed = count(is_failed, prs),
        coincident_paths = r.coincident_paths, seed = r.seed,
    )
end

function finalize_result(
        path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32,
        excess_checkers::ExcessCheckers,
        executor::AbstractExecutor = SerialExecutor(),
    )::Result
    check_excess_solutions!(path_results, excess_checkers, executor)
    return build_result!(path_results, tracked_paths, seed)
end

function Base.show(io::IO, r::Result)
    n_nonsing = nsolutions(r)
    n_real = nsolutions(r; only_real = true)
    n_sing = nsolutions(r; singularity = Singularity.SINGULAR)
    print(io, "Result with ", r.tracked_paths, " tracked paths\n")
    print(io, " • ", n_nonsing, " non-singular solutions (", n_real, " real)\n")
    if n_sing > 0
        print(io, " • ", n_sing, " singular solutions\n")
    end
    s = statistics(r)
    if s.excess_solution > 0
        print(io, " • ", s.excess_solution, " excess solutions\n")
    end
    if s.failed > 0
        print(io, " • ", s.failed, " paths failed\n")
    end
    if s.at_infinity > 0
        print(io, " • ", s.at_infinity, " paths at infinity\n")
    end
    if s.coincident_paths > 0
        print(io, " • ", s.coincident_paths, " paths coincided on regular solutions\n")
    end
    return nothing
end

"""
    nsolutions(r; only_real = false, singularity = Singularity.NONSINGULAR, real_tol = 1e-6) -> Int

The number of distinct solutions of `r` that pass the filters, the length of
[`solutions`](@ref) with the same keywords: `singularity` is a
[`Singularity`](@ref) value, and `only_real` keeps the solutions [`is_real`](@ref)
accepts at `real_tol`. Singular solutions are excluded by default.
"""
function nsolutions(
        r::AbstractSolutionResult;
        only_real::Bool = false,
        singularity::Singularity.T = Singularity.NONSINGULAR,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Int
    prs = path_results(r)
    n = 0
    for i in solution_indices(r)
        passes_filter(prs[i], only_real, singularity, real_tol) && (n += 1)
    end
    return n
end

# A result over a `ResultIterator` selection holds a subsequence of `1:n`, so a path
# number is not always its position. Paths numbered 0 are addressed positionally.
function path_position(r::Result, i::Int)::Int
    prs = r.path_results
    checkbounds(Bool, prs, i) && path_number(prs[i]) == i && return i
    if isempty(prs) || path_number(first(prs)) == 0
        checkbounds(prs, i)
        return i
    end
    lo, hi = firstindex(prs), lastindex(prs)
    while lo <= hi
        mid = (lo + hi) >>> 1
        num = path_number(prs[mid])
        if num == i
            return mid
        elseif num < i
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    j = findfirst(pr -> path_number(pr) == i, prs)
    j === nothing && throw(BoundsError(prs, i))
    return j
end

"""
    multiplicity(r, i) -> Int

Multiplicity of path `i`: the number of paths that converged to the same singular
point, 1 for a regular solution however many paths reached it (see [`Result`](@ref)).
Returns 0 for non-success paths. Unaffected by an orbit merge, so it reports the
multiplicity of the solution even after [`recluster`](@ref) with a group action.
"""
multiplicity(r::Result, i::Int)::Int = r.multiplicity[path_position(r, i)]

"""
    clusters(r::Result) -> Vector{Vector{Int}}

The deduplication partition of the successful paths, as indices into
[`path_results`](@ref)`(r)`: one group per distinct solution, representative first,
in the order `results(r; singularity = Singularity.ANY)` returns the representatives.
After [`recluster`](@ref) with a group action each group is one orbit. The group of
path `i` is `only(filter(∋(i), clusters(r)))`.
"""
clusters(r::Result)::Vector{Vector{Int}} = [copy(c) for c in r.clusters]

"""
    results(r; only_real = false, singularity = Singularity.NONSINGULAR,
            multiple_results = false, real_tol = 1e-6) -> Vector{PathResult}

The [`PathResult`](@ref)s of the distinct solutions of `r` that pass the filters,
singular solutions excluded by default: `singularity` is a [`Singularity`](@ref)
value, and `only_real` keeps the solutions [`is_real`](@ref) accepts at
`real_tol`. One representative per solution by default; `multiple_results = true`
returns every successful path of each solution. Each `PathResult` keeps its
endpoint as tracked, so a real projective point may be stored with a non-real
scaling; [`real_solutions`](@ref) returns the rescaled real representative.
"""
function results(
        r::AbstractSolutionResult;
        only_real::Bool = false,
        singularity::Singularity.T = Singularity.NONSINGULAR,
        multiple_results::Bool = false,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{PathResult}
    prs = path_results(r)
    out = PathResult[]
    idxs = multiple_results ? eachindex(prs) : solution_indices(r)
    for i in idxs
        pr = prs[i]
        multiple_results && !is_success(pr) && continue
        passes_filter(pr, only_real, singularity, real_tol) &&
            push!(out, pr)
    end
    return out
end

"""
    solutions(r; only_real = false, singularity = Singularity.NONSINGULAR, real_tol = 1e-6)

The distinct solutions of `r`, each listed once however many paths reached it
(see [`Result`](@ref)), singular solutions excluded by default, as a
`Vector{Vector{ComplexF64}}`: `singularity` is a [`Singularity`](@ref) value, and
`only_real` keeps the solutions [`is_real`](@ref) accepts at `real_tol`. A
solution is returned as tracked, so a real projective point may be stored with a
non-real scaling; [`real_solutions`](@ref) returns the rescaled real representative.
"""
function solutions(
        r::AbstractSolutionResult;
        only_real::Bool = false,
        singularity::Singularity.T = Singularity.NONSINGULAR,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{Vector{ComplexF64}}
    prs = path_results(r)
    out = Vector{ComplexF64}[]
    for i in solution_indices(r)
        pr = prs[i]
        passes_filter(pr, only_real, singularity, real_tol) && push!(out, pr.solution)
    end
    return out
end

"""
    real_solutions(r; singularity = Singularity.NONSINGULAR, real_tol = 1e-6) -> Vector{Vector{Float64}}

The real parts of the distinct solutions of `r` that [`is_real`](@ref) accepts at
`real_tol` and that pass the `singularity` filter, singular ones excluded by
default. A solution that represents a projective point is returned in the
representative `is_real` tests, with each variable group divided by its
coordinate of largest modulus.
"""
function real_solutions(
        r::AbstractSolutionResult;
        singularity::Singularity.T = Singularity.NONSINGULAR,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{Vector{Float64}}
    prs = path_results(r)
    out = Vector{Float64}[]
    for i in solution_indices(r)
        pr = prs[i]
        passes_filter(pr, true, singularity, real_tol) &&
            push!(out, Float64.(real.(real_representative(pr))))
    end
    return out
end

# Points are owned copies, never aliases.
"""
    start_points(starts) -> Vector{Vector{ComplexF64}}

Normalize start points (from a collection of vectors, a [`Result`](@ref), or a
[`ResultIterator`](@ref)) into owned `Vector{ComplexF64}` copies.
"""
start_points(
    starts::AbstractVector{<:AbstractVector{<:Number}},
)::Vector{Vector{ComplexF64}} = [Vector{ComplexF64}(ComplexF64.(s)) for s in starts]
start_points(r::Result)::Vector{Vector{ComplexF64}} = [copy(s) for s in solutions(r)]
