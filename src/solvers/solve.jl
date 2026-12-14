function check_square_or_overdetermined(F::CloneableSystem)::Nothing
    m, n = size(F)
    m < n || return nothing
    throw(
        ArgumentError(
            "The system has $m equation(s) in $n variables. The solution set is " *
                "positive-dimensional; only square or overdetermined systems with " *
                "finitely many solutions are supported.",
        ),
    )
end

function check_projective_determined(
        F::CloneableSystem, ncharts::Int, route::String,
    )::Nothing
    m, n = size(F)
    m + ncharts >= n || throw(
        ArgumentError(
            "$route puts the system on $ncharts affine chart(s), so $m equation(s) " *
                "in $n variables give $(m + ncharts). The projective solution set is " *
                "positive-dimensional; only finitely many solutions are supported.",
        ),
    )
    return nothing
end

is_grouped(F::System)::Bool = !isempty(F.variable_groups)
is_grouped(F::FixedParameterSystem)::Bool = !isempty(variable_groups(System(F)))
is_grouped(::CloneableSystem)::Bool = false

# A solution is a projective point on the groups charted by the route or `SlicedSystem`.
projective_groups(::CloneableSystem, chart::AffineChart)::Vector{Vector{Int}} =
    chart.groups
projective_groups(S::SlicedSystem, ::AffineChart)::Vector{Vector{Int}} =
    S.chart.groups
projective_groups(::AbstractHomotopy)::Vector{Vector{Int}} = Vector{Int}[]
projective_groups(H::AffineChartHomotopy)::Vector{Vector{Int}} = H.chart.groups
projective_groups(H::FixedParameterHomotopy)::Vector{Vector{Int}} = projective_groups(H.homotopy)
projective_groups(H::HomotopyEvaluator)::Vector{Vector{Int}} = @match H begin
    HomotopyBackend.Charted(_, chart) => chart.groups
    _ => Vector{Int}[]
end

function init_projective(
        F::CloneableSystem, alg::TotalDegree, run::RunSettings{E}, route::String,
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_projective_determined(F, length(projective_groups(F)), route)
    L = full_subspace(nvariables(F))
    return solve_cache(slice(F, L; seed = run.seed), alg, run)
end

function check_parameter_free(F::CloneableSystem, route::String)::Nothing
    np = nparameters(F)
    np == 0 || throw(
        ArgumentError(
            "$route requires a parameter-free system, but the system has $np " *
                "parameter(s). Fix them first with `fix_parameters(F, p)`, or track " *
                "from known start solutions with a parameter homotopy " *
                "(`solve(F, Continuation(starts, p₁ => p₀))`).",
        ),
    )
    return nothing
end

# `System` records a non-polynomial equation with degree `-1`.
function check_polynomial(F::System, route::String)::Nothing
    any(<(0), F.degrees) || return nothing
    throw(
        ArgumentError(
            "$route requires a system that is polynomial in its variables, but at " *
                "least one equation uses division by a variable, a negative power, " *
                "or a unary function of a variable. Clear denominators first, or " *
                "track from known start solutions with a parameter homotopy or " *
                "`Monodromy`.",
        ),
    )
end

check_polynomial(F::FixedParameterSystem, route::String)::Nothing =
    check_polynomial(F.system, route)

function check_polynomial(C::CompositionSystem, route::String)::Nothing
    any(<(0), degrees(C)) || return nothing
    throw(
        ArgumentError(
            "$route requires a composition whose stages are polynomial in their " *
                "variables, but at least one stage equation uses division by a " *
                "variable, a negative power, or a unary function of a variable. " *
                "Clear denominators first, or track from known start solutions " *
                "with a parameter homotopy or `Monodromy`.",
        ),
    )
end

function solve_cache(
        F::CloneableSystem, alg::TotalDegree,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_parameter_free(F, "`TotalDegree`")
    check_polynomial(F, "`TotalDegree`")
    # A grouped system is homogeneous per group, so grouping is decided first.
    is_grouped(F) && return init_multi_homogeneous(F, alg, run)
    !isempty(projective_groups(F)) && return init_projective(F, alg, run, "`TotalDegree`")
    check_square_or_overdetermined(F)

    rng = Random.MersenneTwister(run.seed)
    γ = random_gamma(rng)
    is_overdetermined(F) || return init_total_degree_square(F, alg, run, γ)
    return init_total_degree_overdetermined(F, alg, run, rng, γ)
end

function is_overdetermined(F::CloneableSystem)::Bool
    m, n = size(F)
    return m > n
end

function init_total_degree_square(
        F::CloneableSystem, alg::TotalDegree, run::RunSettings{E}, γ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    degs = degrees(F)
    scales = total_degree_scales(F)
    route = TotalDegreeRoute(total_degree_startevaluator(degs, scales), F, γ)
    plan = TrackingPlan(
        route, total_degree_start_solutions(degs), projective_groups(F, AffineChart()), alg.common, run,
    )
    return SolveCache(run, plan, alg)
end

function init_total_degree_overdetermined(
        F::CloneableSystem, alg::TotalDegree,
        run::RunSettings{E}, rng::Random.MersenneTwister, γ::ComplexF64,
    )::SolveCache{E} where {E <: AbstractExecutor}
    n = nvariables(F)
    A, perm, excess_checker =
        square_up(rng, system_evaluator(F), degrees(F), alg.excess_residual_tol)
    degs = degrees(F)[perm[1:n]]
    scales = randomized_scales(total_degree_scales(F), A, perm)
    route = TotalDegreeRoute(total_degree_startevaluator(degs, scales), F, γ; A, perm)
    plan = TrackingPlan(
        route, total_degree_start_solutions(degs), projective_groups(F, AffineChart()), alg.common, run,
        ExcessCheckers([excess_checker]),
    )
    return SolveCache(run, plan, alg)
end

"""
    solve(F::System, alg = TotalDegree(); run...)

Solve a polynomial system using homotopy continuation.

The algorithm decides what is computed and so the type of the result:
`solve(F, TotalDegree())`, `solve(slice(F, L), TotalDegree())` and every other
path-tracking route return a [`Result`](@ref), `solve(F, Monodromy())` a
[`MonodromyResult`](@ref), and a [`ParameterSweep`](@ref) one entry per target.
NumericalAlgebraicGeometry adds the witness set and decomposition algorithms.

Every route takes a [`System`](@ref), a [`CompositionSystem`](@ref), a
[`FixedParameterSystem`](@ref) or a [`SlicedSystem`](@ref) for `F`; build a `System` from polynomials or
[`Expression`](@ref)s first. A route that cannot use one of them throws an `ArgumentError` for it.

`F` must be parameter-free; for a parametric system fix the values first with
[`fix_parameters`](@ref).

A homogeneous `F` is solved projectively, on a random affine chart drawn from the
run's `seed`. One equation fewer than there are variables is therefore square,
and the returned solutions are representatives of projective points, so any two of
them that agree up to a complex scaling are the same solution.

A [`CompositionSystem`](@ref) is accepted too: the total-degree start system
needs only the composed degrees, which are folded from the stages, so the
equations are never rebuilt.
"""
function solve(
        F::CloneableSystem,
        alg::TotalDegree,
        run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(F, alg, run))
end

function solve(F::CloneableSystem, run::RunSettings{E})::Result where {E <: AbstractExecutor}
    return solve(F, TotalDegree(), run)
end

# The algorithms whose run is a set of independent paths, which a `ResultIterator`
# hands out one at a time.
const PathsAlgorithm = Union{TotalDegree, Polyhedral, Continuation}

@noinline function unsupported_paths_algorithm(verb::String, alg::AbstractAlgorithm)
    Base.@nospecialize alg
    throw(
        ArgumentError(
            "`$verb` takes a `TotalDegree`, `Polyhedral` or `Continuation`, got " *
                "`$(nameof(typeof(alg)))`; use `solve` for every other algorithm.",
        ),
    )
end

"""
    HC.init(problem, alg = TotalDegree(); executor, seed, show_progress) -> ResultIterator

Set up the run of `solve(problem, alg; executor, seed, show_progress)` without
tracking any path, and return a [`ResultIterator`](@ref) over its paths. `alg` is
a [`TotalDegree`](@ref), [`Polyhedral`](@ref) or [`Continuation`](@ref), and
`problem` anything `solve` takes with it; any other algorithm is an
`ArgumentError`.

Iterating the result tracks one path at a time, serially and without progress;
`HC.solve!` tracks every selected path with the run's `executor` and
`show_progress`. The nonsingular endpoints start another `Continuation` as
`[solution(p) for p in ri if is_success(p) && !is_singular(p)]`.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
L = rand_subspace(2; codim = 1)
ri = HC.init(slice(F, L))
first(ri)                  # tracks exactly one path
real_paths = filter(is_real, ri)

# Record which paths are worth tracking, then run only those.
keep = select_paths(is_success, ri)
HC.solve!(restrict(ri, keep))
```
"""
CommonSolve.init(F::CloneableSystem, run::RunSettings)::ResultIterator =
    CommonSolve.init(F, TotalDegree(), run)

CommonSolve.init(
    problem::Union{CloneableSystem, HomotopyLike}, alg::PathsAlgorithm, run::RunSettings,
)::ResultIterator = ResultIterator(solve_cache(problem, alg, run))

CommonSolve.init(
    ::Union{CloneableSystem, HomotopyLike}, alg::AbstractAlgorithm, ::RunSettings,
) = unsupported_paths_algorithm("HC.init", alg)

"""
    npaths(F, alg = TotalDegree(); seed) -> Int

Number of paths [`solve`](@ref) would track for `F` under `alg`, without tracking
any of them. `F` and `alg` are what `HC.init` takes: `alg` is a
[`TotalDegree`](@ref), [`Polyhedral`](@ref) or [`Continuation`](@ref), and any
other algorithm is an `ArgumentError`. Throws whatever `solve` would throw for
input it cannot handle.
`seed` is the run keyword of `solve`: it draws the combination that squares up an
overdetermined `F` and the chart of a homogeneous one.

For a system built with `variable_groups` this is the multi-homogeneous Bezout
number, which is at most the total Bezout number and usually far below it.

# Example
```julia
@polyvar x y
npaths(System([x * y - 2, x^2 - 4]))                                # 4
npaths(System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]))  # 2
```
"""
function npaths(
        problem::CloneableSystem, alg::PathsAlgorithm = TotalDegree();
        seed::Integer = random_seed(),
    )::Int
    run = RunSettings(; executor = SerialExecutor(), seed, show_progress = false)
    return length(solve_cache(problem, alg, run).plan.starts)
end

function npaths(
        problem::HomotopyLike, alg::Continuation{HomotopyEnds};
        seed::Integer = random_seed(),
    )::Int
    run = RunSettings(; executor = SerialExecutor(), seed, show_progress = false)
    return length(solve_cache(problem, alg, run).plan.starts)
end

function npaths(
        ::Union{CloneableSystem, HomotopyLike}, alg::AbstractAlgorithm; seed::Integer = 0,
    )
    return unsupported_paths_algorithm("npaths", alg)
end

# The mixed volume rather than a solve, whose start solutions would be discarded.
function npaths(
        F::CloneableSystem, alg::Polyhedral;
        seed::Integer = random_seed(),
    )::Int
    s = checked_seed(seed)
    return with_polyhedral_system(as_system(F), alg, s) do G, _
        support_mixed_volume(polyhedral_support(G, alg, s), Threads.nthreads() > 1)
    end
end

"""
    mixed_volume(F::System) -> Int

Mixed volume (BKK bound) of the Newton polytopes of `F`: the number of solutions
with all coordinates non-zero, counted with multiplicity, for a generic system
with `F`'s support. This is the number of paths
`solve(F, Polyhedral(; only_torus = true))` tracks.

An overdetermined `F` is squared up and a homogeneous one is put on an affine
chart first, as [`Polyhedral`](@ref) does.
"""
mixed_volume(F::System)::Int = npaths(F, Polyhedral(; only_torus = true))

"""
    SemialgebraicSetsHCSolver(alg = TotalDegree(); real_tol, compile, run...)

A `SemialgebraicSets.AbstractAlgebraicSolver` backed by homotopy continuation,
for use with `SemialgebraicSets.@set` and `algebraicset`. Load SemialgebraicSets
to make it available.

`alg` (a [`TotalDegree`](@ref) or [`Polyhedral`](@ref)) and the run keywords
`executor`, `seed` and `show_progress` are forwarded to [`solve`](@ref), with the
same defaults; the seed is drawn once, so every solve of one solver repeats it.
`compile` goes to [`System`](@ref), and `real_tol` to [`real_solutions`](@ref),
which is what selects the returned points.

With SemialgebraicSets loaded, [`solve`](@ref) also takes an algebraic set
directly and returns the full [`Result`](@ref).

```julia
using HomotopyContinuation, SemialgebraicSets
@polyvar x y
collect(SemialgebraicSets.@set x^2 == 1 && y^2 == 2 SemialgebraicSetsHCSolver())
```
"""
function SemialgebraicSetsHCSolver(args...; kwargs...)
    Base.@nospecialize args kwargs
    # The extension's zero-argument method is more specific than this `Vararg` one,
    # so it takes over once SemialgebraicSets is loaded.
    throw(
        ArgumentError(
            "`SemialgebraicSetsHCSolver` needs the SemialgebraicSets extension. " *
                "Run `using SemialgebraicSets`.",
        ),
    )
end

function solve(
        F::CloneableSystem, alg::Polyhedral, run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(F, alg, run))
end

"""
    solve(F, alg::Continuation; run...)
    solve(H::AbstractHomotopy, alg::Continuation; run...)

Track the start points of `alg` along the path its ends give: `F` between the
parameters or the slices of the ends, from the start system of the ends to `F`,
or along the homotopy `H`, which carries both ends. See [`Continuation`](@ref).

A homotopy's start points are in `H`'s own coordinates, except for an
[`AffineChartHomotopy`](@ref), which takes projective representatives. Any
executor but `SerialExecutor()`, the default `ThreadedExecutor()` included,
rebuilds `H` per task, since it owns the buffers it evaluates through; custom
homotopies use `deepcopy` by default, so a type that cannot be deep-copied safely
or cheaply is tracked with `executor = SerialExecutor()`.

# Example
```julia
@polyvar x y a b
F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
solve(F, Continuation([[1, 1]], [1, 0] => [2, 4]))
solve(ParameterHomotopy(F, [1, 0] => [2, 4]), Continuation([[1, 1]]))
```
"""
function solve(
        problem::Union{CloneableSystem, HomotopyLike}, alg::Continuation,
        run::RunSettings{E},
    )::Result where {E <: AbstractExecutor}
    return CommonSolve.solve!(CommonSolve.init(problem, alg, run))
end

# Charting mutates the points, and the algorithm may be run again.
tracked_starts(alg::Union{Continuation, ParameterSweep})::Vector{Vector{ComplexF64}} =
    map(copy, alg.starts)

function solve_cache(
        F::CloneableSystem, alg::Continuation{ParameterEnds}, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    F isa FixedParameterSystem && throw(
        ArgumentError(
            "a parameter homotopy moves the parameters, which a " *
                "`FixedParameterSystem` has fixed; pass the parametric system.",
        ),
    )
    F isa SlicedSystem && throw(
        ArgumentError(
            "a parameter homotopy does not take a `SlicedSystem`; pass `System(S)`, " *
                "which carries the slice as equations.",
        ),
    )
    proj = projective_groups(F)
    if isempty(proj)
        check_square_or_overdetermined(F)
    else
        check_projective_determined(F, length(proj), "`Continuation(starts, p₁ => p₀)`")
    end
    np = nparameters(F)
    np > 0 || throw(
        ArgumentError(
            "a parameter homotopy requires a parametric system, but the system has " *
                "no parameters.",
        ),
    )
    p₁, p₀ = alg.ends.start, alg.ends.target
    length(p₁) == np || throw(
        ArgumentError("The ends have $(length(p₁)) parameter(s), but the system has $np."),
    )
    points = tracked_starts(alg)
    check_start_length(points, nvariables(F))
    chart = isempty(proj) ? AffineChart() :
        conditioned_chart(Random.MersenneTwister(run.seed), proj, nvariables(F), points)
    isempty(chart) || place_on_chart!(points, chart)
    route = ParameterRoute(F, p₁, p₀, chart)
    return SolveCache(run, TrackingPlan(route, points, projective_groups(F, chart), alg.common, run), alg)
end

function solve_cache(::CloneableSystem, ::Continuation{HomotopyEnds}, ::RunSettings)
    throw(
        ArgumentError(
            "`Continuation(starts)` tracks a homotopy, which carries both ends of " *
                "its path; a system needs them given: `Continuation(starts, p₁ => p₀)` " *
                "for parameters, `Continuation(starts, L₁ => L₀)` for slices, or " *
                "`Continuation(starts, G)` for a start system `G`.",
        ),
    )
end
