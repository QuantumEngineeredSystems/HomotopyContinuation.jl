"""
    Irreducibility

Whether a [`WitnessSet`](@ref) has been shown to be irreducible:
`Irreducibility.IRREDUCIBLE`, or `Irreducibility.UNKNOWN` before
[`Decomposition`](@ref) has decided.
"""
@enumx Irreducibility::Int8 begin
    UNKNOWN
    IRREDUCIBLE
end

@enumx Geometry::Int8 begin
    AFFINE
    PROJECTIVE
end

witness_geometry(F::System, L::LinearSubspace)::Geometry.T =
    is_linear(L) && is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE

"""
    WitnessSetCode.SUCCESS
    WitnessSetCode.MONODROMY_STOPPED
    WitnessSetCode.PATHS_LOST
    WitnessSetCode.UNDECIDED_QUERIES

What the computation of a [`WitnessSet`](@ref) knows it may have missed, read with
[`return_code`](@ref). `SUCCESS` when nothing is known to be missing.
`MONODROMY_STOPPED` when the last [`Monodromy`](@ref) run that filled the set
ended short of `MonodromyCode.SUCCESS`. `PATHS_LOST` when [`nlost_paths`](@ref) is
positive. `UNDECIDED_QUERIES` when [`undecided_queries`](@ref) is positive. When
several hold, the first in this list is returned. A witness set other than
`SUCCESS` may miss witness points.
"""
@enumx WitnessSetCode::Int8 begin
    SUCCESS
    MONODROMY_STOPPED
    PATHS_LOST
    UNDECIDED_QUERIES
end

"""
    WitnessSet(F, L, points; undecided = [], undecided_queries = 0, lost_paths = 0,
               monodromy_stopped = false)

Store the points `points` of `V(F) ∩ L` as a witness set. `F` is the system,
`L` the (affine) linear subspace, and `points` the witness points (only the
nonsingular solutions are kept). `undecided` holds points of `V(F) ∩ L` whose
place a membership query could not decide, see [`undecided_points`](@ref); they
are not witness points and do not count towards the degree. `undecided_queries`
counts the points of this slice that a hypersurface query could not place, see
[`undecided_queries`](@ref). `lost_paths` counts the paths towards witness points
that failed, see [`nlost_paths`](@ref), and `monodromy_stopped` records that the
monodromy run that filled the set stopped short of success; both enter its
[`return_code`](@ref).
"""
struct WitnessSet{S <: System} <: AbstractResult
    F::S
    L::LinearSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    geometry::Geometry.T
    irreducibility::Irreducibility.T
    undecided::Vector{Vector{ComplexF64}}
    undecided_queries::Int
    lost_paths::Int
    monodromy_stopped::Bool
end

function WitnessSet(
        F::System,
        L::LinearSubspace,
        R::Vector{Vector{ComplexF64}};
        geometry::Geometry.T = witness_geometry(F, L),
        irreducibility::Irreducibility.T = Irreducibility.UNKNOWN,
        undecided::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[],
        undecided_queries::Int = 0,
        lost_paths::Int = 0,
        monodromy_stopped::Bool = false,
    )
    check_no_variable_groups(F, "a `WitnessSet`")
    nparameters(F) == 0 || throw(
        ArgumentError(
            "a `WitnessSet` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    n = nvariables(F)
    ambient_dim(L) == n || throw(
        ArgumentError(
            "the subspace lives in dimension $(ambient_dim(L)), but the system has $n variables.",
        ),
    )
    geometry == Geometry.PROJECTIVE && dim(L) < 1 && throw(
        ArgumentError("a projective `WitnessSet` requires a subspace of dimension at least 1."),
    )
    for p in R
        length(p) == n || throw(
            ArgumentError("a witness point has length $(length(p)), expected $n."),
        )
        all(isfinite, p) || throw(
            ArgumentError("witness points must have finite coordinates."),
        )
    end
    check_option(lost_paths >= 0, :lost_paths, lost_paths, "non-negative")
    check_option(undecided_queries >= 0, :undecided_queries, undecided_queries, "non-negative")
    return WitnessSet(
        F, convert(LinearSubspace{ComplexF64}, L), R, geometry, irreducibility,
        undecided, undecided_queries, lost_paths, monodromy_stopped,
    )
end

"""
    system(W::WitnessSet)

Return the system stored in `W`.
"""
system(W::WitnessSet) = W.F

"""
    linear_subspace(W::WitnessSet)

Return the linear subspace stored in `W`.
"""
linear_subspace(W::WitnessSet) = W.L

"""
    solutions(W::WitnessSet)

Return the witness points stored in `W`.
"""
solutions(W::WitnessSet) = W.R

"""
    degree(W::WitnessSet)

Return the degree of the witness set, i.e. the number of witness points.
"""
degree(W::WitnessSet)::Int = length(W.R)

"""
    dim(W::WitnessSet)

The dimension of the algebraic set encoded by the witness set.
"""
dim(W::WitnessSet)::Int = codim(W.L)

dim_greater(a, b)::Bool = dim(a) > dim(b)

"""
    codim(W::WitnessSet)

The codimension of the algebraic set encoded by the witness set.
"""
codim(W::WitnessSet)::Int = dim(W.L)

"""
    irreducibility(W::WitnessSet) -> Irreducibility.T

`Irreducibility.IRREDUCIBLE` if `W` was computed to be irreducible and
`Irreducibility.UNKNOWN` if [`Decomposition`](@ref) has not decided.
"""
irreducibility(W::WitnessSet)::Irreducibility.T = W.irreducibility

"""
    undecided_points(W::WitnessSet)

The points of `V(F) ∩ L` that [`Regeneration`](@ref) or
[`Intersection`](@ref) could not place: the membership query that decides whether
the point is junk failed on every attempt (`MembershipCode.UNDECIDED`). They are
kept here rather than dropped or counted as witness points;
[`Decomposition`](@ref) reports them as an unresolved witness set.
"""
undecided_points(W::WitnessSet)::Vector{Vector{ComplexF64}} = W.undecided

"""
    undecided_queries(W::WitnessSet) -> Int

How many points of this slice [`Regeneration`](@ref) or [`Intersection`](@ref)
could not test against a later hypersurface: the membership query failed on every
attempt (`MembershipCode.UNDECIDED`). Such a point is regenerated into the next
codimension as a point off the hypersurface, so a positive count means `W` may
miss up to that many witness points.
"""
undecided_queries(W::WitnessSet)::Int = W.undecided_queries

"""
    nlost_paths(W::WitnessSet) -> Int

How many paths towards witness points of `W` failed: the u-homotopy paths of
[`Regeneration`](@ref) or [`Intersection`](@ref) that failed before reaching the
endgame, and the points that did not arrive when `W` was moved to a new subspace. A positive count means `W` may miss up to that many witness points.
"""
nlost_paths(W::WitnessSet)::Int = W.lost_paths

"""
    return_code(W::WitnessSet) -> WitnessSetCode.T

The [`WitnessSetCode`](@ref) that says whether the computation of `W` knows it may
have missed witness points, and why.
"""
function return_code(W::WitnessSet)::WitnessSetCode.T
    W.monodromy_stopped && return WitnessSetCode.MONODROMY_STOPPED
    W.lost_paths > 0 && return WitnessSetCode.PATHS_LOST
    W.undecided_queries > 0 && return WitnessSetCode.UNDECIDED_QUERIES
    return WitnessSetCode.SUCCESS
end

function Base.show(io::IO, W::WitnessSet)
    print(io, "Witness set for dimension $(dim(W)) of degree $(degree(W))")
    u = length(W.undecided)
    u > 0 && print(io, " and $u undecided point(s)")
    q = W.undecided_queries
    q > 0 && print(io, ", $q undecided hypersurface quer$(q == 1 ? "y" : "ies")")
    l = W.lost_paths
    l > 0 && print(io, ", $l lost path(s)")
    W.monodromy_stopped && print(io, ", monodromy stopped before its trace test passed")
    return
end

# An upper bound on the dimension of `V(F)`: the corank of the Jacobian at a random
# point.
corank(F::System, rng::Random.AbstractRNG)::Int =
    nvariables(F) - LA.rank(jacobian(F, randn(rng, ComplexF64, nvariables(F))))

const SliceSolver = Union{TotalDegree, Polyhedral}

# The step limits let a move that degenerates fail fast. `Witness()` keeps the default
# limits for its slice solve, because some nonsingular slice points need more steps.
const WITNESS_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100,
)

@enumx DimensionSpec::Int8 begin
    RANK
    DIM
    CODIM
end

"""
    Witness(solver = TotalDegree(); dim, codim)

Compute a [`WitnessSet`](@ref) for a system by intersecting it with a random
linear subspace of complementary dimension, or move an existing witness set to a
new subspace.

`solver` is the algorithm of the underlying intersection, [`TotalDegree`](@ref)
or [`Polyhedral`](@ref), and carries the tracker and endgame options of that
intersection and of every move `solve(W, L, alg)` and [`trace_test`](@ref); with a
[`Monodromy`](@ref) solver, which runs no endgame, neither do the moves. With a
[`Monodromy`](@ref) solver the witness points are found by tracking loops of
subspaces from one point of the component, which avoids the paths of a full solve.
This needs `dim` or `codim`, since the rank only bounds the dimension. The loops
stop on a trace test, and a run that ends without passing it warns that the
witness set may be incomplete and returns it with [`return_code`](@ref)
`WitnessSetCode.MONODROMY_STOPPED`; [`trace_test`](@ref) checks a witness set
afterwards.

## Options

* `dim`, `codim`: the dimension (resp. codimension) of the component of interest.
  Give at most one; with neither, the dimension is estimated from the rank of the
  system. Non-negative.

The run keywords of [`solve`](@ref) govern `solver` too: its seed descends from the
run's `seed`, and `show_progress` lets it draw its progress bar.
"""
struct Witness{S <: Union{SliceSolver, Monodromy}} <: AbstractAlgorithm
    dimension::DimensionSpec.T
    # Unused under `RANK`, where the dimension is read off the system.
    k::Int
    solver::S
end

function Base.show(io::IO, ::MIME"text/plain", alg::Witness)
    print(io, "Witness")
    alg.dimension == DimensionSpec.DIM && print(io, "\n • dim → ", alg.k)
    alg.dimension == DimensionSpec.CODIM && print(io, "\n • codim → ", alg.k)
    print(io, "\n • solver → ")
    show(io, alg.solver)
    return nothing
end

function Witness(
        solver::Union{SliceSolver, Monodromy} = TotalDegree();
        dimension...,
    )
    spec, k = dimension_spec(values(dimension))
    solver isa Monodromy && spec == DimensionSpec.RANK && throw(
        ArgumentError(
            "`Witness` with a `Monodromy` solver needs the `dim` or `codim` of " *
                "the component of interest.",
        ),
    )
    return Witness(spec, k, solver)
end

algorithm_tracker_options(alg::Witness)::TrackerOptions =
    algorithm_tracker_options(alg.solver)
algorithm_endgame_options(alg::Witness)::EndgameOptions =
    algorithm_endgame_options(alg.solver)

dimension_spec(::@NamedTuple{})::Tuple{DimensionSpec.T, Int} = (DimensionSpec.RANK, 0)
dimension_spec(d::NamedTuple{(:dim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.DIM, checked_dimension(d.dim, :dim))
dimension_spec(d::NamedTuple{(:codim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.CODIM, checked_dimension(d.codim, :codim))
function dimension_spec(d::NamedTuple)::Tuple{DimensionSpec.T, Int}
    ks = keys(d)
    issubset(ks, (:dim, :codim)) && length(ks) == 2 && throw(
        ArgumentError("`Witness` takes at most one of `dim` and `codim`."),
    )
    throw(
        ArgumentError(
            "`Witness` got unsupported keyword(s) or values $(d); `dim` and `codim` " *
                "take an integer.",
        ),
    )
end

function checked_dimension(k::Integer, name::Symbol)::Int
    check_option(k >= 0, name, k, "non-negative")
    check_option(k <= typemax(Int), name, k, "at most $(typemax(Int))")
    return Int(k)
end

# The slice draws its chart off `rng` and the solve its seed after it, so one seed
# reproduces subspace and solve.
function witness_init(
        F::System,
        L::LinearSubspace,
        rng::Random.MersenneTwister,
        alg::Witness{<:SliceSolver},
        run::RunSettings,
    )::Vector{Vector{ComplexF64}}
    S = slice(F, L; seed = rand(rng, UInt32))
    res = solve(S, alg.solver, with_seed(run, rand(rng, UInt32)))
    return [solution(pr) for pr in results(res; singularity = Singularity.NONSINGULAR)]
end

# Each move draws its own chart and gamma from a seed off `rng`; points on a
# projective chart represent their lines, so a caller comparing moves maps them onto
# one chart.
move_witness_points(
    F::System, starts::AbstractVector{<:AbstractVector}, L_start::LinearSubspace,
    L_target::LinearSubspace, rng::Random.MersenneTwister, alg::Witness,
    run::RunSettings,
)::Result = solve(
    F,
    Continuation(
        starts, L_start => L_target;
        tracker_options = algorithm_tracker_options(alg),
        endgame_options = algorithm_endgame_options(alg),
    ),
    with_seed(run, rand(rng, UInt32)),
)

# A regular endpoint near a singular one is still a witness point, so each path is
# judged on its own endgame: at zero tolerance only an identical singular endpoint
# merges with it. Two regular paths on one point mean a path jumped: one copy is
# kept and the caller counts the other.
function arrived_points(res::Result)::Vector{Vector{ComplexF64}}
    paths = path_results(recluster(res; atol = 0.0, rtol = 0.0))
    R = Vector{ComplexF64}[solution(pr) for pr in paths if is_nonsingular(pr)]
    isempty(R) && return R
    return unique_points(R)
end

"""
    solve(F, alg::Witness; run...)

Compute a [`WitnessSet`](@ref) for `F` in the dimension (resp. codimension) the
algorithm names, by sampling a random affine linear subspace `L` and solving
`V(F) ∩ L`.

    solve(F, L::LinearSubspace, alg::Witness; run...)

Compute a [`WitnessSet`](@ref) for `F` and the given (affine) linear subspace `L`.

    solve(W::WitnessSet, L::LinearSubspace, alg = Witness(); run...)

Move the witness set `W` to the new linear subspace `L`. A point whose path
fails, ends singular or ends on the endpoint of another path is lost; the moved
set keeps one copy of a shared endpoint, adds the lost points to its
[`nlost_paths`](@ref) and a warning counts them.
The [`undecided_points`](@ref) move along, and a second warning counts those lost.

`F` may be any system input [`solve`](@ref) takes, and must be parameter-free;
fix the values first with [`fix_parameters`](@ref): the parameters are
substituted into `F` and the returned witness set stores the resulting
parameter-free `System`.

Every random choice descends from the run's `seed`, so passing the same `seed`
reproduces the same witness set regardless of the state of the global random
number generator.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
W = solve(F, Witness())   # Witness set for dimension 1 of degree 2
```
"""
function solve(
        F::SystemInput,
        alg::Witness{<:SliceSolver},
        run::RunSettings,
    )::WitnessSet
    F = as_system(F)
    check_parameter_free(F, "`Witness`")
    rng = Random.MersenneTwister(seed(run))
    n = nvariables(F)
    projective = is_homogeneous(F)
    variety_dim = if alg.dimension == DimensionSpec.RANK
        corank(F, rng) - Int(projective)
    elseif alg.dimension == DimensionSpec.CODIM
        n - alg.k - Int(projective)
    else
        alg.k
    end
    variety_dim < 0 && throw(
        ArgumentError(
            "The variety has negative dimension $variety_dim (V(F) is empty).",
        ),
    )
    L = variety_dim == 0 ? LinearSubspace(zeros(ComplexF64, 0, n), ComplexF64[]) :
        rand_subspace(rng, n; codim = variety_dim, linear = projective)
    # `rng` and not a fresh one from `seed`, so the chart drawn downstream is
    # independent of `L`.
    return witness_set(F, L, rng, alg, run)
end

function solve(
        F::SystemInput,
        alg::Witness{<:Monodromy},
        run::RunSettings,
    )::WitnessSet
    rng = Random.MersenneTwister(seed(run))
    solver = alg.solver
    solver_run = with_seed(run, rand(rng, UInt32))
    G = as_system(F)
    check_parameter_free(G, "`Witness`")
    x = find_start_pair(G; seed = rand(rng, UInt32)).x
    projective = is_homogeneous(G)
    n = length(x)
    L = if alg.dimension == DimensionSpec.DIM
        rand_subspace(rng, n; codim = alg.k, linear = projective, through = x)
    else
        rand_subspace(rng, n; dim = alg.k + Int(projective), linear = projective, through = x)
    end
    result = solve(G, rebase(solver, [x], L), solver_run)
    solver.warning && return_code(result) != MonodromyCode.SUCCESS && @warn(
        "Monodromy stopped with $(return_code(result)) before the trace test " *
            "passed: the witness set may be incomplete."
    )
    return WitnessSet(
        G, L, solutions(result);
        monodromy_stopped = return_code(result) != MonodromyCode.SUCCESS,
    )
end

function solve(
        F::SystemInput,
        L::LinearSubspace,
        alg::Witness{<:SliceSolver},
        run::RunSettings,
    )::WitnessSet
    F = as_system(F)
    check_parameter_free(F, "`Witness`")
    return witness_set(F, L, Random.MersenneTwister(seed(run)), alg, run)
end

solve(
    ::SystemInput, ::LinearSubspace, ::Witness{<:Monodromy},
    ::RunSettings,
) = throw(
    ArgumentError(
        "`Witness` with a `Monodromy` solver draws its own subspace. To intersect " *
            "with a given subspace `L` from known points, use " *
            "`solve(F, Monodromy(starts, L))`.",
    ),
)

function witness_set(
        F::System, L::LinearSubspace, rng::Random.MersenneTwister,
        alg::Witness{<:SliceSolver}, run::RunSettings,
    )::WitnessSet
    return WitnessSet(F, L, witness_init(F, L, rng, alg, run))
end

solve(W::WitnessSet, L::LinearSubspace, run::RunSettings)::WitnessSet =
    solve(W, L, Witness(), run)

function solve(
        W::WitnessSet,
        L::LinearSubspace,
        alg::Witness,
        run::RunSettings,
    )::WitnessSet
    if W.geometry == Geometry.PROJECTIVE && !is_linear(L)
        error(
            "The given space is an affine linear subspace (b ≠ 0). Expected a " *
                "linear subspace since the given witness set is projective.",
        )
    end
    rng = Random.MersenneTwister(seed(run))
    R = arrived_points(move_witness_points(W.F, W.R, W.L, L, rng, alg, run))
    U = isempty(W.undecided) ? W.undecided :
        arrived_points(move_witness_points(W.F, W.undecided, W.L, L, rng, alg, run))
    lost = degree(W) - length(R)
    lost > 0 && @warn(
        "$lost of $(degree(W)) witness point(s) did not arrive at the new " *
            "subspace as distinct nonsingular solutions: the moved witness set is " *
            "incomplete."
    )
    lost_undecided = length(W.undecided) - length(U)
    lost_undecided > 0 && @warn(
        "$lost_undecided of $(length(W.undecided)) undecided point(s) did not " *
            "arrive at the new subspace as distinct nonsingular solutions and were " *
            "dropped."
    )
    return WitnessSet(
        W.F, convert(LinearSubspace{ComplexF64}, L), R;
        geometry = is_linear(L) ? W.geometry : Geometry.AFFINE, undecided = U,
        undecided_queries = W.undecided_queries, lost_paths = W.lost_paths + lost,
        monodromy_stopped = W.monodromy_stopped,
    )
end

"""
    trace_test(W::WitnessSet, alg::Witness = Witness(); run...) -> TraceTestResult

Trace test of the witness set `W`: move its points to two parallel translates of
its subspace on `run`, and compare the three barycenters. The
[`trace_residual`](@ref) of the returned [`TraceTestResult`](@ref) is their relative
deviation from a line, the smallest over the largest singular value of the trace
matrix. It vanishes for a complete witness set; in floating point it is small but
nonzero, so compare it against a tolerance. When a witness point does not reach a
translate as a distinct nonsingular solution, nothing shows the set complete: the return code is
`TraceTestCode.POINT_LOST` and there is no residual.

The solver of `alg` supplies the tracker and endgame options of the moves; the run's
`seed` reproduces the same trace regardless of the state of the global random number
generator. Throws an `ArgumentError` for a witness set without
points.

[^LRS18]: Leykin, Rodriguez, Sottile. "Trace test." Arnold Math. J. 4.1 (2018).
"""
trace_test(W::WitnessSet, alg::Witness = Witness(); run...)::TraceTestResult =
    trace_test(W, alg, RunSettings(; run...))

function trace_test(
        W::WitnessSet, alg::Witness, run::RunSettings,
    )::TraceTestResult
    L₀ = W.L
    F = W.F
    S₀ = W.R
    isempty(S₀) && throw(ArgumentError("the trace test needs a witness set with points."))
    rng = Random.MersenneTwister(seed(run))

    # One chart for the witness points and both translates, so the barycenters compare.
    chart = W.geometry == Geometry.PROJECTIVE ?
        randn(rng, ComplexF64, nvariables(F)) : ComplexF64[]
    on_one_chart(X) = isempty(chart) ? X : map(X) do s
            y = ComplexF64.(s)
            on_chart!(y, chart)
            return y
    end

    # On the chart `c·x = 1` a translate `A x = b` is the linear `(A - b cᵀ) x = 0`,
    # which a projective move tracks between linear subspaces.
    on_chart_subspace(L) = isempty(chart) ? L :
        LinearSubspace(extrinsic(L).A - extrinsic(L).b * transpose(chart), zeros(ComplexF64, codim(L)))

    s₀ = sum(on_one_chart(S₀))
    v = randn(rng, ComplexF64, codim(L₀))
    L₁ = on_chart_subspace(translate(L₀, v))
    L₋₁ = on_chart_subspace(translate(L₀, -v))

    lost = TraceTestResult(TraceTestCode.POINT_LOST, NaN)
    R₁ = arrived_points(move_witness_points(F, S₀, L₀, L₁, rng, alg, run))
    length(R₁) == degree(W) || return lost
    R₋₁ = arrived_points(move_witness_points(F, S₀, L₀, L₋₁, rng, alg, run))
    length(R₋₁) == degree(W) || return lost

    s₁ = sum(on_one_chart(R₁))
    s₋₁ = sum(on_one_chart(R₋₁))

    M = [reshape(s₋₁, :, 1) reshape(s₀, :, 1) reshape(s₁, :, 1); ones(ComplexF64, 1, 3)]
    σ = LA.svdvals(M)
    return TraceTestResult(TraceTestCode.CONCLUSIVE, σ[3] / σ[1])
end
