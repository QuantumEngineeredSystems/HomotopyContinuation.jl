# Only singular endpoints may merge: two regular roots resolved to machine precision
# are distinct however close they lie, and `rtol` is far coarser than that.
function cluster_solutions(
        path_results::Vector{PathResult}, atol::Float64, rtol::Float64, group_actions::GA,
    )::Tuple{Vector{Vector{Int}}, Vector{Int}} where {GA <: GroupActions}
    n = length(path_results)
    multiplicity = zeros(Int, n)
    clusters = Vector{Int}[]

    success_idx = Int[i for i in 1:n if is_success(path_results[i])]
    isempty(success_idx) && return (clusters, multiplicity)

    k = length(success_idx)

    parent = collect(1:k)
    rank = zeros(Int, k)

    function find_root(x::Int)::Int
        while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end

    function union_roots!(a::Int, b::Int)::Nothing
        ra = find_root(a)
        rb = find_root(b)
        ra == rb && return nothing
        if rank[ra] < rank[rb]
            parent[ra] = rb
        elseif rank[ra] > rank[rb]
            parent[rb] = ra
        else
            parent[rb] = ra
            rank[ra] += 1
        end
        return nothing
    end

    # The key is 1-Lipschitz in Re(x₁) and Im(x₁), so InfNorm()(x, y) ≤ tol implies
    # |Δkey| ≤ 2 tol.
    norms = Vector{Float64}(undef, k)
    keys = Vector{Float64}(undef, k)
    max_norm = 0.0
    for j in 1:k
        sol = path_results[success_idx[j]].solution
        norms[j] = InfNorm()(sol)
        keys[j] = isempty(sol) ? 0.0 : real(sol[1]) + imag(sol[1])
        max_norm = max(max_norm, norms[j])
    end
    window = 2.0 * max(atol, rtol * max_norm)
    order = stable_sortperm(keys, isless)

    mergeable = BitVector(path_results[i].singular for i in success_idx)
    for a in 1:k
        j = order[a]
        sol_j = path_results[success_idx[j]].solution
        norm_j = norms[j]
        key_j = keys[j]
        for b in (a + 1):k
            l = order[b]
            keys[l] - key_j > window && break
            (mergeable[j] || mergeable[l]) || continue
            d = InfNorm()(sol_j, path_results[success_idx[l]].solution)
            tol = max(atol, rtol * max(norm_j, norms[l]))
            if d <= tol
                union_roots!(j, l)
            end
        end
    end

    # Before any orbit merge, so the component sizes are the multiplicities.
    prox_root = Vector{Int}(undef, k)
    prox_size = zeros(Int, k)
    for j in 1:k
        root = find_root(j)
        prox_root[j] = root
        prox_size[root] += 1
    end
    for j in 1:k
        multiplicity[success_idx[j]] = prox_size[prox_root[j]]
    end

    if has_actions(group_actions)
        orbit_merge!(
            union_roots!, path_results, success_idx, prox_root, norms,
            atol, rtol, group_actions,
        )
    end

    comp = Dict{Int, Vector{Int}}()
    for j in 1:k
        root = find_root(j)
        idx = success_idx[j]
        if haskey(comp, root)
            push!(comp[root], idx)
        else
            comp[root] = Int[idx]
        end
    end

    for cluster in values(comp)
        push!(clusters, cluster)
    end

    return (clusters, multiplicity)
end

# A representative that matches no orbit listed so far lists its own, so every orbit
# is listed once and each representative is one tree search.
function orbit_merge!(
        do_union!::F, path_results::Vector{PathResult}, success_idx::Vector{Int},
        prox_root::Vector{Int}, norms::Vector{Float64},
        atol::Float64, rtol::Float64, actions::GroupActions,
    )::Nothing where {F}
    k = length(success_idx)
    d = length(path_results[success_idx[1]].solution)
    d == 0 && return nothing
    tree = VoronoiTree{ComplexF64}(d; distance = InfNorm())
    orbit = Vector{ComplexF64}[]
    for j in 1:k
        prox_root[j] == j || continue
        x = path_results[success_idx[j]].solution
        tol = max(atol, rtol * norms[j])
        l = search_in_radius(tree, x, nextfloat(tol))
        if iszero(l)
            list_orbit!(orbit, actions, x, ComplexF64[], InfNorm(), tol)
            for w in orbit
                insert!(tree, w, j)
            end
        else
            do_union!(j, l)
        end
    end
    return nothing
end

"""
    AbstractResult

Supertype of what a [`solve`](@ref) route returns.
"""
abstract type AbstractResult end

"""
    AbstractSolutionResult

Supertype of the results that hold a set of solution points, each backed by a
[`PathResult`](@ref). `solutions`, `nsolutions`, `results` and `real_solutions`
are defined once for all of them against `path_results`.
"""
abstract type AbstractSolutionResult <: AbstractResult end

"""
    Result

What a path-tracking [`solve`](@ref) returns: one [`PathResult`](@ref) per tracked
path, [`npaths`](@ref) of them, with the successful endpoints clustered into
distinct solutions. A cluster of several paths is one singular solution of that
[`multiplicity`](@ref).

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
end

function Result(path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32)
    clusters, multiplicity = cluster_solutions(
        path_results, DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL, no_group_actions(),
    )
    prs = PathResult[with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(path_results)]
    return Result(prs, tracked_paths, seed, clusters, multiplicity)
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

`atol` and `rtol` set the merge tolerance: points are treated as one when their
infinity-norm distance is at most `max(atol, rtol * norm(solution))`. A pair is
merged by proximity only if at least one of the two endpoints is singular; two
regular roots are distinct solutions however close they lie. Orbit collapse uses the same tolerance to match
a solution against the image of another, and applies to regular endpoints too.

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
    clusters, multiplicity = cluster_solutions(
        r.path_results, atol, rtol, as_group_actions(group_actions, max_orbit_size),
    )
    prs = PathResult[
        with_multiplicity(pr, multiplicity[i]) for (i, pr) in enumerate(r.path_results)
    ]
    return Result(prs, r.tracked_paths, r.seed, clusters, multiplicity)
end

"""
    path_results(r::Result)

The full vector of per-path [`PathResult`](@ref)s, including failures and
excess solutions. Use this for path-level diagnostics; `results(r)` returns
only the deduplicated successful solutions.
"""
path_results(r::Result)::Vector{PathResult} = r.path_results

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
    failed(r::Result)

The path results whose tracking failed (see [`is_failed`](@ref)).
"""
failed(r::Result)::Vector{PathResult} = filter(is_failed, r.path_results)

"""
    at_infinity(r::Result)

The path results that diverged to infinity or zero (see [`is_at_infinity`](@ref)).
"""
at_infinity(r::Result)::Vector{PathResult} = filter(is_at_infinity, r.path_results)

"""
    statistics(r::Result) -> NamedTuple

The paths of the run counted by outcome, and its seed:
* `success`, `at_infinity`, `excess_solution`, `failed`: the paths for which
  [`is_success`](@ref), [`is_at_infinity`](@ref), [`is_excess_solution`](@ref)
  and [`is_failed`](@ref) hold; every path has exactly one of these outcomes, so
  they sum to [`npaths`](@ref);
* `seed`: the seed of the run, which reproduces it.

Solution counts are [`nsolutions`](@ref) with its filters.
"""
function statistics(
        r::Result,
    )::@NamedTuple{success::Int, at_infinity::Int, excess_solution::Int, failed::Int, seed::UInt32}
    prs = r.path_results
    return (;
        success = count(is_success, prs), at_infinity = count(is_at_infinity, prs),
        excess_solution = count(is_excess_solution, prs), failed = count(is_failed, prs),
        seed = r.seed,
    )
end

function finalize_result(
        path_results::Vector{PathResult}, tracked_paths::Int, seed::UInt32,
        excess_checkers::ExcessCheckers,
    )::Result
    check_excess_solutions!(path_results, excess_checkers)
    return Result(path_results, tracked_paths, seed)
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
    j = findfirst(pr -> path_number(pr) == i, prs)
    j === nothing && throw(BoundsError(prs, i))
    return j
end

"""
    multiplicity(r, i) -> Int

Multiplicity of path `i`: the number of paths that converged to the same point.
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
returns every successful path of each solution.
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

The distinct solutions of `r`, singular solutions excluded by default, as a
`Vector{Vector{ComplexF64}}`: `singularity` is a [`Singularity`](@ref) value, and
`only_real` keeps the solutions [`is_real`](@ref) accepts at `real_tol`.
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
default.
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
            push!(out, Float64.(real.(pr.solution)))
    end
    return out
end

# Points are owned copies, never aliases.
start_points(
    starts::AbstractVector{<:AbstractVector{<:Number}},
)::Vector{Vector{ComplexF64}} = [Vector{ComplexF64}(ComplexF64.(s)) for s in starts]
start_points(r::Result)::Vector{Vector{ComplexF64}} = [copy(s) for s in solutions(r)]
