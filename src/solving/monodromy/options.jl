"""
    MonodromyCode

Why a monodromy run stopped, as [`return_code`](@ref) reports it:

* `SUCCESS`: the run reached `target_solutions_count`, the trace test passed, or
  the single loop of `single_loop_per_start_solution` is exhausted.
* `HEURISTIC_STOP`: as many generations in a row found no new solution as the
  run's own estimate asks for, see [`Monodromy`](@ref). The solutions may be
  incomplete.
* `MAX_LOOPS_NO_PROGRESS`: `max_loops_no_progress` generations in a row found no new
  solution before the run's own estimate was met. The solutions may be incomplete;
  `statistics(result).fruitless_bound` reports the estimate.
* `INCOMPLETE`: a subspace run reached `max_loops_no_progress` while its trace failed,
  and [`trace_test`](@ref) of the returned points says
  `TraceTestCode.INCOMPLETE`, which proves a point missing.
* `TIMEOUT`: the run exceeded `timeout` seconds.
* `TERMINATED_CALLBACK`: `loop_finished_callback` returned `true`.
* `INVALID_STARTVALUE`: no given start solution was valid at the base parameters.
* `INTERRUPTED`: the run caught an interrupt and returned its partial result.
* `IN_PROGRESS`: the run has not stopped; a returned result never carries it.
"""
@enumx MonodromyCode::Int8 begin
    IN_PROGRESS
    SUCCESS
    HEURISTIC_STOP
    MAX_LOOPS_NO_PROGRESS
    INCOMPLETE
    TIMEOUT
    TERMINATED_CALLBACK
    INVALID_STARTVALUE
    INTERRUPTED
end

"""
    ReuseLoops

Which existing loops a newly found solution is tracked along, the `reuse_loops`
option of [`Monodromy`](@ref):

* `ALL`: every loop.
* `RANDOM`: one loop drawn from the seeded generator, besides the loop that found
  the solution.
* `NONE`: only the loop that found the solution.
"""
@enumx ReuseLoops::Int8 begin
    ALL
    RANDOM
    NONE
end

"""
    AbstractDuplicateCheck

Supertype of the `duplicate_check` option of [`Monodromy`](@ref), which decides how
a monodromy run recognizes a solution it has already found:
[`HeuristicDuplicates`](@ref) or [`CertifiedDuplicates`](@ref).
"""
abstract type AbstractDuplicateCheck end

"""
    HeuristicDuplicates()

The default `duplicate_check` of [`Monodromy`](@ref): a solution is the same as one
already found when it lies within the deduplication distance of it, as
[`UniquePoints`](@ref) decides.
"""
struct HeuristicDuplicates <: AbstractDuplicateCheck end

"""
    CertifiedDuplicates(; max_precision = 256, refine = true)

The `duplicate_check` of [`Monodromy`](@ref) that accepts a solution only if it
certifies as distinct from every solution found so far, and discards an endpoint
that certifies as neither. Needs `using HomotopyContinuationCertification`;
[`Monodromy`](@ref) throws an `ArgumentError` without it.

* `max_precision = 256`: largest precision, in bits, used when certifying. At
  least `53`.
* `refine = true`: refine an endpoint with Newton's method before certifying it.
"""
struct CertifiedDuplicates <: AbstractDuplicateCheck
    max_precision::Int
    refine::Bool
end

function CertifiedDuplicates(; max_precision::Int = 256, refine::Bool = true)
    check_option(max_precision >= 53, :max_precision, max_precision, "at least 53")
    return CertifiedDuplicates(max_precision, refine)
end

"""
    AddSolutionCode

The verdict on a solution offered to an accumulator of certified-distinct solutions:
`NEW` (certified, and distinct from every stored solution), `DUPLICATE`
(certified, and the same true solution as a stored one) or `INCONCLUSIVE`.
"""
@enumx AddSolutionCode::Int8 begin
    NEW
    DUPLICATE
    INCONCLUSIVE
end

@noinline certification_required() = throw(
    ArgumentError(
        "`duplicate_check = CertifiedDuplicates()` needs Krawczyk certification: run " *
            "`using HomotopyContinuationCertification`.",
    ),
)

# `NoCertifiedSolutions` and `AbstractCertifiedSolutions` are disjoint, so the
# certification hooks have no method for the heuristic check.
abstract type DuplicateCheckStore end

"""
    AbstractCertifiedSolutions

Supertype of the accumulator of certified-distinct solutions that
`duplicate_check = CertifiedDuplicates()` files monodromy endpoints into.
`HomotopyContinuationCertification` provides the implementation.
"""
abstract type AbstractCertifiedSolutions <: DuplicateCheckStore end

"""
    AbstractCertifiedCandidate

Supertype of a monodromy endpoint that has been certified but not yet filed into an
[`AbstractCertifiedSolutions`](@ref).
"""
abstract type AbstractCertifiedCandidate end

struct NoCandidate <: AbstractCertifiedCandidate end

struct NoCertifiedSolutions <: DuplicateCheckStore end

"""
    monodromy_certified_solutions(F::System, p::Vector{ComplexF64},
                                  check::CertifiedDuplicates) -> AbstractCertifiedSolutions

An empty accumulator of certified-distinct solutions of `F` at the parameters `p`,
which are empty for a parameter-free `F`, certified with the options of `check`.
Hook of `duplicate_check = CertifiedDuplicates()`, implemented by
`HomotopyContinuationCertification`. It has no fallback method, so a method exists
exactly when that package is loaded.
"""
function monodromy_certified_solutions end

"""
    monodromy_certify_candidate(store::AbstractCertifiedSolutions,
                                x::Vector{ComplexF64}) -> AbstractCertifiedCandidate

Certify the endpoint `x` against `store` without filing it. Called by one task at a
time.
"""
function monodromy_certify_candidate(
        ::AbstractCertifiedSolutions, ::Vector{ComplexF64},
    )::AbstractCertifiedCandidate
    return certification_required()
end

"""
    monodromy_file_certified!(store::AbstractCertifiedSolutions,
                              candidate::AbstractCertifiedCandidate, index::Int)
        -> Tuple{AddSolutionCode.T, Int}

File `candidate` under `index` and return the verdict with the index of the stored
solution the candidate represents. Called by one task at a time.
"""
function monodromy_file_certified!(
        ::AbstractCertifiedSolutions, ::AbstractCertifiedCandidate, ::Int,
    )::Tuple{AddSolutionCode.T, Int}
    return certification_required()
end

"""
    monodromy_certified_endpoint(store::AbstractCertifiedSolutions,
                                 candidate::AbstractCertifiedCandidate)
        -> @NamedTuple{solution::Vector{ComplexF64}, accuracy::Float64,
                       residual::Float64, condition::Float64}

The endpoint stored for a candidate that filed as `NEW`: the midpoint
of its certified enclosure, with the Newton update norm, the residual and the Jacobian
condition estimate measured at that point.
"""
function monodromy_certified_endpoint(
        ::AbstractCertifiedSolutions, ::AbstractCertifiedCandidate,
    )::CertifiedEndpoint
    return certification_required()
end

# Declared with the certification hooks so the certified route infers in core alone.
Base.empty!(::AbstractCertifiedSolutions) = certification_required()

always_false(args...) = false

as_complex_subspace(L::AffineSubspace{ComplexF64})::AffineSubspace{ComplexF64} = L
as_complex_subspace(L::AffineSubspace)::AffineSubspace{ComplexF64} =
    convert(AffineSubspace{ComplexF64}, L)

"""
    independent_normal(rng, p::AbstractVector)

Sample `p + z`, where each entry of `z` is drawn independently from the complex
normal distribution by calling `randn(rng, ComplexF64)`.

    independent_normal(rng, L::AffineSubspace)

Creates a random linear subspace by calling [`rand_subspace`](@ref).

Usable as the `parameter_sampler` of [`Monodromy`](@ref), whose contract
is `sampler(rng, p)`.
"""
independent_normal(rng::Random.AbstractRNG, p::AbstractVector)::Vector{ComplexF64} =
    p .+ randn(rng, ComplexF64, length(p))
independent_normal(
    rng::Random.AbstractRNG, L::AffineSubspace,
)::AffineSubspace{ComplexF64} = as_complex_subspace(
    rand_subspace(rng, ambient_dim(L); dim = dim(L)),
)

"""
    weighted_normal(rng, p::AbstractVector)

Sample a vector `q` where each entry `q[i]` is drawn from the complex normal
distribution with mean `p[i]` and variance `|p[i]|^2`.

    weighted_normal(rng, L::AffineSubspace)

Sample a linear subspace `A x = a` where the entries of `A` and `a` are drawn
from the complex normal distribution with variances `|B[i,j]|^2` and `|b[i]|^2`,
where `L = {B x = b}`. Unlike [`independent_normal`](@ref), this preserves the
zero structure of `L` (entries where `B`/`b` vanish stay zero), which is
essential for the structured flag subspaces of a regeneration.

Usable as the `parameter_sampler` of [`Monodromy`](@ref), whose contract
is `sampler(rng, p)`.
"""
weighted_normal(rng::Random.AbstractRNG, p::AbstractVector)::Vector{ComplexF64} =
    p .+ randn(rng, ComplexF64, length(p)) .* abs.(p)
function weighted_normal(
        rng::Random.AbstractRNG, L::AffineSubspace,
    )::AffineSubspace{ComplexF64}
    E = extrinsic(L)
    B, b = E.A, E.b
    A = randn(rng, ComplexF64, size(B)...) .* abs.(B)
    a = randn(rng, ComplexF64, length(b)) .* abs.(b)
    return as_complex_subspace(AffineSubspace(A, a))
end

"""
    MonodromyOptions(; timeout = Inf, reuse_loops = ReuseLoops.ALL, check_start_solutions = true)

What a monodromy stage may vary: taken by [`Monodromy`](@ref), and by the
algorithms of NumericalAlgebraicGeometry that run monodromy stages.

* `timeout = Inf`: stop a run after this many seconds. A stage that makes several
  runs applies it to each. Non-negative.
* `reuse_loops = ReuseLoops.ALL`: which existing loops a newly found solution is
  tracked along: `ReuseLoops.ALL`, `ReuseLoops.RANDOM` or `ReuseLoops.NONE`. It
  acts in the runs that look for new solutions, so not in the single loop per
  point of a decomposition.
* `check_start_solutions = true`: track each given start solution at the base and
  drop any that fails to converge. With `false` the start solutions are refined
  but trusted, and a point that does not converge is kept.
"""
struct MonodromyOptions
    timeout::Float64
    reuse_loops::ReuseLoops.T
    check_start_solutions::Bool
end

function MonodromyOptions(;
        timeout::Real = Inf,
        reuse_loops::ReuseLoops.T = ReuseLoops.ALL,
        check_start_solutions::Bool = true,
    )
    check_option(timeout >= 0, :timeout, timeout, "non-negative")
    return MonodromyOptions(Float64(timeout), reuse_loops, check_start_solutions)
end

show_field(io::IO, ::Symbol, x::MonodromyOptions)::Nothing = show_fields(io, x)

# Every setting of a monodromy run: the user's `MonodromyOptions` and the values a
# stage fixes.
struct MonodromySettings{D, GA <: GroupActions, CB, PS, DC <: AbstractDuplicateCheck}
    monodromy_options::MonodromyOptions
    group_actions::GA
    loop_finished_callback::CB
    parameter_sampler::PS
    equivalence_classes::Bool
    stop_on_trace_test::Bool
    trace_tol::Float64
    # `0` sums all variables; `1..n` sums the first `trace_vars` ambient coordinates.
    trace_vars::Int
    # `typemax(Int)` is the no-target sentinel, which no solution count reaches.
    target_solutions_count::Int
    min_solutions::Int
    max_loops_no_progress::Int
    record_permutations::Bool
    duplicate_check::DC
    distance::D
    atol::Float64
    # `uniqueness_rtol(res)` needs the endpoint, so the rule is resolved per point.
    endpoint_rtol::Bool
    # Read only when `endpoint_rtol` is false.
    rtol::Float64
    single_loop_per_start_solution::Bool
end

show_field(io::IO, ::Symbol, x::MonodromySettings)::Nothing = show_fields(io, x)

"""
    EndpointRtol()

The relative tolerance of [`Monodromy`](@ref) deduplication derived from each
endpoint: `clamp(1 / (4ω²), 1e-14, max(1e-14, sqrt(accuracy)))`, with `ω` the
tracker's estimate of the Newton contraction constant at the endpoint and
`accuracy` its [`accuracy`](@ref). Within this radius Newton's method contracts to
the same solution. The default `rtol` of [`Monodromy`](@ref).
"""
struct EndpointRtol end

rtol_rule(::EndpointRtol)::Tuple{Bool, Float64} = (true, 0.0)
rtol_rule(rtol) = throw(ArgumentError("`rtol` must be non-negative or `EndpointRtol()`, got $(repr(rtol))"))
function rtol_rule(rtol::Real)::Tuple{Bool, Float64}
    check_option(rtol >= 0, :rtol, rtol, "non-negative or `EndpointRtol()`")
    return (false, Float64(rtol))
end

# A loop returns to the base parameters, where the solutions are regular, so no
# endgame runs.
const MONODROMY_ENDGAME = EndgameOptions(; endgame_start = 0.0)

"""
    Monodromy(starts, p; options...)
    Monodromy(starts, L::AffineSubspace; options...)
    Monodromy(; options...)

Find solutions of `F(x; p)` by tracking loops in the parameter space of `F`.

`solve(F, Monodromy(starts, p))` bases the loops at the parameters `p`, where the
points `starts` (one point or a collection) are solutions, and
`solve(F, Monodromy(starts, L))` loops the [`AffineSubspace`](@ref) `L` that
`starts` lie on, which intersects `F = 0` with `L`. Without starts and base,
`solve(F, Monodromy())` computes a start pair itself, which needs the parameters to
occur linearly in `F`.

A parameter-free system has no parameter space to loop in. To compute a witness
set of one of its components by monodromy, pass this algorithm to `Witness` of
NumericalAlgebraicGeometry.

## Options

Input:
* `coords = SubspaceCoords.AUTO`: the [`SubspaceCoords`](@ref) to track loops of
  linear subspaces in; `AUTO` tracks intrinsically when `dim(L) <= codim(L)`. Any
  other value on a parameter base is an `ArgumentError`.
* `monodromy_options = MonodromyOptions()`: the [`MonodromyOptions`](@ref)
  `timeout`, `reuse_loops` and `check_start_solutions`.

Run:
* `tracker_options = TrackerOptions()`: the [`TrackerOptions`](@ref) of every
  loop. There is no `endgame_options`: this route runs no endgame.

Loops:

The run proceeds in generations: each draws a new loop and tracks every known
solution along it. In a parameter run the first new solution of generation 1
also opens a second loop for every known solution, so that generation 1 is not a
single chain of loops; a run that finds nothing new in generation 1 tracks one
loop there. A subspace run and `single_loop_per_start_solution` keep one loop per
generation.

* `parameter_sampler = independent_normal`: a function `sampler(rng, p)` returning
  new random parameters `q` near `p`, see [`independent_normal`](@ref) and
  [`weighted_normal`](@ref). Drawing from the given `rng` is what makes the run's `seed`
  determine the result. A loop of a parameter run from `p` passes through
  `p + s (q - p)` for two draws `q`, with one scale `s` drawn log-uniformly from
  `[1, 1000]`, so that loops also encircle the branch points far from the base. A
  parameter that the sampler keeps at its value in `p` stays there.
* `record_permutations = false`: record the permutation of the solutions each loop
  induces. The target count then stops the run only at the end of a loop
  generation, so it may return more solutions than `target_solutions_count`, the
  same ones on every executor.
* `single_loop_per_start_solution = false`: track every solution along a single
  loop and stop after it.
* `loop_finished_callback = always_false`: called with all current
  [`PathResult`](@ref)s after a loop is exhausted; return `true` to stop.

Symmetry:
* `group_actions = ()`: one function or a tuple of functions, each mapping a
  solution to a solution, that generate a symmetry group, see [`orbit`](@ref).
  Empty means none. A group must map the fiber over the base to itself, so group
  actions on a subspace base are an `ArgumentError`.
* `max_orbit_size = 10_000`: an orbit of more points is an `ArgumentError`.
* `equivalence_classes = true`: with group actions, consider two solutions
  equivalent when one maps to the other, and track one solution per class.
  Without group actions it is `false`.

Stopping:
* `target_solutions_count = typemax(Int)`: stop once this many solutions are
  found; the default sets no target. At least `1`. A target above the true
  number of solutions is never reached, so such a run ends only by
  `max_loops_no_progress` or the `timeout` of `monodromy_options`.
* Without a target the run stops with `HEURISTIC_STOP` after `k = ⌈log ε / log f⌉`
  generations in a row found no new solution, with `ε = 1e-6` and `f` the run's
  estimate of the probability that a generation finds nothing new: the larger of
  the highest frequency with which a loop returns a point to itself and the
  frequency of loops that move no point, each smoothed as
  `(hits + 2φ) / (trials + 2)` towards `φ = 0.77`, so that a run without any
  counted track stops after `53` generations. This is a heuristic, not a
  guarantee: `ε` is the miss probability only under the model that a missing
  solution is no harder for a loop to reach than the known ones are to move, and a
  solution that no loop has reached tells `f` nothing. With a single known point
  every successful loop returns it, so `f` grows towards `1` and such a run ends
  on `max_loops_no_progress`.
* `max_loops_no_progress`: stop with `MAX_LOOPS_NO_PROGRESS` after this many loop
  generations in a row found no new solution, if the estimate above has not
  stopped the run before, with or without a `target_solutions_count`. `100`
  without a target; with a target the bound is off unless set, so a target above
  the true number of solutions ends only by this bound or by the `timeout` of
  `monodromy_options`. Non-negative.
* `min_solutions = 0`: neither stop above applies before this many solutions are
  found. Non-negative.
* `stop_on_trace_test = true`: for loops of linear subspaces, stop once the trace test
  passes. While the trace residual over every known point exceeds
  `max(1e-6, trace_tol)`, which indicates a point missing, the run does not stop
  on its estimate; at `max_loops_no_progress` it returns `INCOMPLETE` if
  [`trace_test`](@ref) of its points proves a point missing, and
  `MAX_LOOPS_NO_PROGRESS` otherwise. A trace test that lost a path decides
  nothing, and the run stops as without a trace test.
* `trace_tol = 1e-6`: the trace test passes when the trace residual, the second
  difference of the traces relative to the norms of the points, is below this
  tolerance. Positive and finite.
* `trace_vars = 0`: when positive, sums the trace test over the first `trace_vars`
  ambient coordinates rather than all variables (for lifted or deflated systems).

Deduplication:
* `duplicate_check = HeuristicDuplicates()`: how a new solution is recognized as
  one already found, an [`AbstractDuplicateCheck`](@ref).
  [`HeuristicDuplicates`](@ref) deduplicates by distance through
  [`UniquePoints`](@ref). [`CertifiedDuplicates`](@ref) accepts a solution only if
  it certifies as distinct from every solution found so far, and discards an
  endpoint that certifies as neither; the accepted solutions are the certified
  interval midpoints, so [`solutions`](@ref) returns certified approximations, and
  the `certified_duplicates` and `discarded_uncertified` keys of
  [`statistics`](@ref) report the counts. It needs
  `using HomotopyContinuationCertification`, and without it the constructor throws
  an `ArgumentError`.
* `distance = InfNorm()`: the distance `distance(x, y)` of the deduplication.
  A distance that declares [`satisfies_triangle_inequality`](@ref) is searched
  faster.
* `atol = 1e-14`: absolute distance below which two solutions are the same.
  Non-negative.
* `rtol = EndpointRtol()`: relative distance below which two solutions are the
  same: a non-negative number, or [`EndpointRtol`](@ref) to
  derive it from each endpoint.
"""
struct Monodromy{DC <: AbstractDuplicateCheck, MO <: MonodromySettings, B} <: AbstractAlgorithm
    common::CommonOptions
    options::MO
    coords::SubspaceCoords.T
    starts::Vector{Vector{ComplexF64}}
    base::B
end

# `DC` repeats the check of `options` so that an algorithm is dispatched on it.
Monodromy(
    common::CommonOptions, options::MonodromySettings{D, GA, CB, PS, DC},
    coords::SubspaceCoords.T, starts::Vector{Vector{ComplexF64}}, base::B,
) where {D, GA, CB, PS, DC, B} =
    Monodromy{DC, typeof(options), B}(common, options, coords, starts, base)

# The base of `Monodromy()`, which the algorithm using it supplies.
struct NoBase end

monodromy_base(::NoBase)::NoBase = NoBase()
monodromy_base(p::AbstractVector{<:Number})::Vector{ComplexF64} = Vector{ComplexF64}(p)
monodromy_base(L::AffineSubspace)::AffineSubspace{ComplexF64} =
    copy(as_complex_subspace(L))

monodromy_starts(x::AbstractVector{<:Number})::Vector{Vector{ComplexF64}} =
    [Vector{ComplexF64}(x)]
# A `Result` drops a regular endpoint its clustering merges with a singular one; a
# `ResultIterator` never clusters and keeps it.
monodromy_starts(
    starts::Union{AbstractVector{<:AbstractVector{<:Number}}, Result, ResultIterator},
)::Vector{Vector{ComplexF64}} = start_points(starts)

@noinline function monodromy_starts(starts)
    Base.@nospecialize starts
    throw(
        ArgumentError(
            "monodromy starts must be a point, a vector of points, a `Result` or a " *
                "`ResultIterator`, got a $(typeof(starts)).",
        ),
    )
end

check_monodromy_base(::Type{NoBase}, ::SubspaceCoords.T, ::GroupActions)::Nothing =
    nothing
function check_monodromy_base(
        ::Type{Vector{ComplexF64}}, coords::SubspaceCoords.T, ::GroupActions,
    )::Nothing
    coords == SubspaceCoords.AUTO || throw(
        ArgumentError(
            "`coords` chooses the coordinates of a subspace base, but the base is a " *
                "parameter vector.",
        ),
    )
    return nothing
end
function check_monodromy_base(
        ::Type{AffineSubspace{ComplexF64}}, ::SubspaceCoords.T, actions::GroupActions,
    )::Nothing
    has_actions(actions) && throw(
        ArgumentError(
            "`group_actions` must map the fiber over the base to itself, which a " *
                "linear subspace base does not have; drop them.",
        ),
    )
    return nothing
end

Monodromy(; options...) = Monodromy(Vector{ComplexF64}[], NoBase(); options...)

"""
    rebase(alg::Monodromy, starts, base) -> Monodromy

The algorithm `Monodromy(starts, base; options...)` for the options of `alg`, a
`Monodromy(; options...)` without starts and base. `base` is a parameter vector or
an [`AffineSubspace`](@ref), checked against the options as the constructor checks
it. Throws an `ArgumentError` when `alg` has a base already.
"""
function rebase(alg::Monodromy, starts, base)::Monodromy
    alg.base isa NoBase || throw(
        ArgumentError(
            "the monodromy algorithm has its starts and base already; rebase a " *
                "`Monodromy(; options...)`.",
        ),
    )
    B = monodromy_base(base)
    check_monodromy_base(typeof(B), alg.coords, alg.options.group_actions)
    return Monodromy(
        alg.common, alg.options, alg.coords, monodromy_starts(starts), B,
    )
end

function Monodromy(
        starts, base;
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        monodromy_options::MonodromyOptions = MonodromyOptions(),
        tracker_options::TrackerOptions = TrackerOptions(),
        parameter_sampler = independent_normal,
        record_permutations::Bool = false,
        single_loop_per_start_solution::Bool = false,
        loop_finished_callback = always_false,
        group_actions = (),
        max_orbit_size::Integer = DEFAULT_MAX_ORBIT_SIZE,
        equivalence_classes::Bool = true,
        target_solutions_count::Int = typemax(Int),
        max_loops_no_progress::Int = target_solutions_count == typemax(Int) ? 100 : typemax(Int),
        min_solutions::Int = 0,
        stop_on_trace_test::Bool = true,
        trace_tol::Real = 1.0e-6,
        trace_vars::Int = 0,
        duplicate_check::AbstractDuplicateCheck = HeuristicDuplicates(),
        distance = InfNorm(),
        atol::Real = 1.0e-14,
        rtol = EndpointRtol(),
    )
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    check_option(trace_vars >= 0, :trace_vars, trace_vars, "non-negative")
    check_option(
        target_solutions_count >= 1, :target_solutions_count, target_solutions_count,
        "at least 1",
    )
    check_option(min_solutions >= 0, :min_solutions, min_solutions, "non-negative")
    check_option(
        max_loops_no_progress >= 0, :max_loops_no_progress, max_loops_no_progress,
        "non-negative",
    )
    check_duplicate_check(duplicate_check)
    check_option(atol >= 0, :atol, atol, "non-negative")
    endpoint_rtol, rtol_value = rtol_rule(rtol)
    actions = as_group_actions(group_actions, max_orbit_size)
    B = monodromy_base(base)
    check_monodromy_base(typeof(B), coords, actions)
    options = MonodromySettings(
        monodromy_options,
        actions,
        loop_finished_callback,
        parameter_sampler,
        equivalence_classes & has_actions(actions),
        stop_on_trace_test,
        Float64(trace_tol),
        trace_vars,
        target_solutions_count,
        min_solutions,
        max_loops_no_progress,
        record_permutations,
        duplicate_check,
        distance,
        Float64(atol),
        endpoint_rtol,
        rtol_value,
        single_loop_per_start_solution,
    )
    return Monodromy(
        CommonOptions(tracker_options, MONODROMY_ENDGAME),
        options, coords, monodromy_starts(starts), B,
    )
end

check_duplicate_check(::HeuristicDuplicates)::Nothing = nothing
function check_duplicate_check(::CertifiedDuplicates)::Nothing
    hasmethod(
        monodromy_certified_solutions,
        Tuple{System, Vector{ComplexF64}, CertifiedDuplicates},
    ) || certification_required()
    return nothing
end

# Unannotated on purpose: an annotation would assert the UnionAll and lose the
# concrete `System` parameters.
monodromy_system(F::SystemLike) = F
monodromy_system(F::FixedParameterSystem) = as_system(F)
monodromy_system(::SlicedSystem) = throw(
    ArgumentError(
        "Monodromy does not take a `SlicedSystem`: to move the slice, pass " *
            "`system(S)` with `Monodromy(starts, subspace(S))`.",
    ),
)
