"""
    AbstractAlgorithm

The supertype of the algorithms `solve` takes. A subtype shows as `Name()`, and in
the REPL as its name followed by one line per field. An algorithm defined in
another package subtypes it and implements `solve(problem, alg, run::RunSettings)`.
"""
abstract type AbstractAlgorithm end

"""
    AbstractPathsAlgorithm <: AbstractAlgorithm

Abstract supertype for algorithms whose solve is a set of independent paths,
supporting lazy [`ResultIterator`](@ref) execution via `CommonSolve.init`.
"""
abstract type AbstractPathsAlgorithm <: AbstractAlgorithm end

"""
    AbstractStartSystemAlgorithm <: AbstractPathsAlgorithm

Abstract supertype for start-system algorithms (such as [`TotalDegree`](@ref) and
`Polyhedral`) that solve a parameter-free system from scratch without given start
solutions.
"""
abstract type AbstractStartSystemAlgorithm <: AbstractPathsAlgorithm end

"""
    RunSettings(; executor = ThreadedExecutor(), seed = rand(RandomDevice(), UInt32),
                show_progress = true)

The settings of one run, which every verb that tracks paths takes as its keywords
`executor`, `seed` and `show_progress`: the [`AbstractExecutor`](@ref) the paths
are tracked on, the seed every random choice of the run descends from, and whether
progress is shown. A seed is an integer in `0:typemax(UInt32)`; the same seed
reproduces the same run on every executor, whatever the state of the global random
number generator.

An algorithm defined in another package implements
`solve(problem, alg, run::RunSettings)` and reads the settings with
[`executor`](@ref), [`seed`](@ref), [`show_progress`](@ref) and
[`is_nested`](@ref), and derives the runs of its stages with [`with_seed`](@ref),
[`without_progress`](@ref) and [`nested_run`](@ref).
"""
struct RunSettings{E <: AbstractExecutor}
    executor::E
    seed::UInt32
    show_progress::Bool
    nested::Bool
end

function RunSettings(;
        executor::AbstractExecutor = ThreadedExecutor(),
        seed::Integer = random_seed(),
        show_progress::Bool = true,
    )::RunSettings
    return RunSettings(executor, checked_seed(seed), show_progress, false)
end

"""
    executor(run::RunSettings) -> AbstractExecutor

The executor of a run.
"""
executor(run::RunSettings) = run.executor

"""
    show_progress(run::RunSettings) -> Bool

Whether a run shows progress.
"""
show_progress(run::RunSettings)::Bool = run.show_progress

"""
    is_nested(run::RunSettings) -> Bool

Whether `run` is a stage of another run. A run warns at the API boundary only when
it is not nested, so the warnings of a stage are left to the run that called it.
"""
is_nested(run::RunSettings)::Bool = run.nested

"""
    with_seed(run::RunSettings, seed::UInt32) -> RunSettings

`run` with another seed, for a part of the same run.
"""
with_seed(run::RunSettings{E}, seed::UInt32) where {E} =
    RunSettings{E}(run.executor, seed, run.show_progress, run.nested)

"""
    without_progress(run::RunSettings) -> RunSettings

`run` as a stage: on the same executor and seed, without progress or warnings.
"""
without_progress(run::RunSettings{E}) where {E} =
    RunSettings{E}(run.executor, run.seed, false, true)

"""
    nested_run(run::RunSettings, seed::UInt32) -> RunSettings

A stage of `run` on its own seed, without progress or warnings.
"""
nested_run(run::RunSettings{E}, seed::UInt32) where {E} =
    RunSettings{E}(run.executor, seed, false, true)

"""
    CommonOptions(tracker_options::TrackerOptions, endgame_options::EndgameOptions)

Bundle of [`TrackerOptions`](@ref) and [`EndgameOptions`](@ref) shared by path-tracking
algorithms.
"""
struct CommonOptions
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

# Unannotated: `::System` would assert the UnionAll and lose the concrete parameters
# of the system.
"""
    as_system(F) -> System

Materialize a [`CloneableSystem`](@ref) (`System`, `CompositionSystem`,
`FixedParameterSystem`, or `SlicedSystem`) as a plain [`System`](@ref).
"""
as_system(F::System) = F
as_system(C::CompositionSystem)::System = System(C)
as_system(F::FixedParameterSystem)::System =
    fix_parameters(as_system(F.system), F.parameters)

"""
    algorithm_tracker_options(alg::AbstractAlgorithm) -> TrackerOptions

The [`TrackerOptions`](@ref) the algorithm `alg` tracks its paths with, its
`tracker_options` keyword. An algorithm of another package that tracks paths adds
a method.
"""
algorithm_tracker_options(alg::AbstractAlgorithm)::TrackerOptions = alg.common.tracker_options

"""
    algorithm_endgame_options(alg::AbstractAlgorithm) -> EndgameOptions

The [`EndgameOptions`](@ref) of the endgame of the algorithm `alg`, its
`endgame_options` keyword. An algorithm of another package that runs an endgame
adds a method.
"""
algorithm_endgame_options(alg::AbstractAlgorithm)::EndgameOptions = alg.common.endgame_options

"""
    seed(run::RunSettings) -> UInt32

The seed every random choice of a run descends from.
"""
seed(run::RunSettings)::UInt32 = run.seed

# Wrapped so the algorithm stays one concrete type whatever the callback is.
"""
    EarlyStop()
    EarlyStop(f)

Type-erased predicate tested after each completed path to stop a run early.
`EarlyStop()` never stops; `EarlyStop(f)` wraps a callable `f(::PathResult) -> Bool`.
"""
struct EarlyStop
    f::FunctionWrapper{Bool, Tuple{PathResult}}
    EarlyStop(f::FunctionWrapper{Bool, Tuple{PathResult}}) = new(f)
end

never_stop(::PathResult)::Bool = false

const NEVER_STOP = EarlyStop(FunctionWrapper{Bool, Tuple{PathResult}}(never_stop))

EarlyStop()::EarlyStop = NEVER_STOP
EarlyStop(f::EarlyStop)::EarlyStop = f
EarlyStop(::typeof(never_stop))::EarlyStop = NEVER_STOP
EarlyStop(f)::EarlyStop = EarlyStop(FunctionWrapper{Bool, Tuple{PathResult}}(f))
(s::EarlyStop)(r::PathResult)::Bool = s.f(r)

function Base.show(io::IO, alg::AbstractAlgorithm)
    print(io, nameof(typeof(alg)), "()")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", alg::AbstractAlgorithm)
    print(io, nameof(typeof(alg)))
    show_fields(io, alg)
    return nothing
end

"""
    show_fields(io::IO, x)

Print every field of struct `x` using [`show_field`](@ref) for `MIME"text/plain"` display.
"""
show_fields(io::IO, x::T) where {T} =
    foreach(name -> show_field(io, name, getfield(x, name)), fieldnames(T))

"""
    show_field(io::IO, name::Symbol, x)

Format a single field `name => x` line in `MIME"text/plain"` option and algorithm display.
"""
function show_field(io::IO, name::Symbol, x)::Nothing
    print(io, "\n • ", name, " → ")
    show(io, x)
    return nothing
end

# Option bundles are listed in place, one line per option.
show_field(io::IO, ::Symbol, x::CommonOptions)::Nothing = show_fields(io, x)

function show_field(io::IO, name::Symbol, f::EarlyStop)::Nothing
    print(io, "\n • ", name, " → ", f === NEVER_STOP ? "never" : "callback")
    return nothing
end

# Paths already running still finish, so which extra results appear is not
# reproducible under `ThreadedExecutor` or `DistributedExecutor`.
"""
    early_stop_callback(alg::AbstractAlgorithm) -> EarlyStop

Return the [`EarlyStop`](@ref) callback configured on `alg` (defaults to never stopping).
"""
early_stop_callback(alg::AbstractAlgorithm)::EarlyStop = NEVER_STOP

"""
    excess_residual_tol(alg) -> Float64

The bound on `‖F(x)‖∞` at which an endpoint that solves only the squared-up
system is still reported as a solution, set by the `excess_residual_tol` keyword
of [`TotalDegree`](@ref) and `Polyhedral`. For an overdetermined system an
endpoint solving the squared-up system but not the original one is otherwise
reported as an excess solution; a positive bound keeps it, which is what a system
consistent only up to a measurement error needs. The bound is read on the
equations [`evaluate`](@ref) gives rather than on the squared-up system the
[`residual`](@ref) of a [`PathResult`](@ref) is measured on; divide by
[`equation_scales`](@ref) to state it in the units of a system whose coefficients
were normalized. `0.0` for a strict check, and for every algorithm that does not
square a system up.
"""
excess_residual_tol(::AbstractAlgorithm)::Float64 = 0.0

"""
    checked_excess_residual_tol(tol::Real) -> Float64

Validate that `tol` is non-negative and convert it to `Float64`.
"""
function checked_excess_residual_tol(tol::Real)::Float64
    check_option(tol >= 0, :excess_residual_tol, tol, "non-negative")
    return tol
end

abstract type PathEnds end

struct ParameterEnds <: PathEnds
    start::Vector{ComplexF64}
    target::Vector{ComplexF64}
end

struct SubspaceEnds <: PathEnds
    start::AffineSubspace{ComplexF64}
    target::AffineSubspace{ComplexF64}
end

struct StartSystemEnd{G <: CloneableSystem} <: PathEnds
    system::G
end

struct HomotopyEnds <: PathEnds end

function Base.show(io::IO, ends::Union{ParameterEnds, SubspaceEnds})
    show(io, ends.start)
    print(io, " => ")
    show(io, ends.target)
    return nothing
end

Base.show(io::IO, ends::StartSystemEnd) = show(io, ends.system)
Base.show(io::IO, ::HomotopyEnds) = print(io, "none")

"""
    Continuation(starts, p₁ => p₀; early_stop_callback, options...)
    Continuation(starts, L₁ => L₀; coords, early_stop_callback, options...)
    Continuation(starts, G; early_stop_callback, options...)
    Continuation(starts; early_stop_callback, options...)

Track the points `starts` along a path from its start at `t = 1` to its target at
`t = 0`. The ends of the path say which one:

* `p₁ => p₀`: a parameter continuation of a parametric system `F`, from the
  parameters `p₁`, over which `starts` solve `F`, to `p₀`; the equations are left
  untouched.
* `L₁ => L₀`: moving the slice, from the points `starts` of `V(F) ∩ L₁` to
  `V(F) ∩ L₀` for [`AffineSubspace`](@ref)s of equal dimension. The points are
  ambient, i.e. in the coordinates of `F`.
* `G`: from the solutions `starts` of the start system `G` to the problem `F`
  along `γ·t·G(x) + (1 - t)·F(x)`, with `γ` drawn from the run's `seed`. Both
  systems are parameter-free and of one size; a homogeneous pair is tracked on a
  random affine chart, so `starts` may be any projective representatives.
* no ends: the homotopy `H` of `solve(H, Continuation(starts))` carries both.

`starts` is a vector of points, copied into a `Vector{Vector{ComplexF64}}` here;
pass a [`Result`](@ref) as `solutions(r)`. A mismatched pair of ends, or `coords`
on any but subspace ends, is an `ArgumentError`.

## Options

* `coords = SubspaceCoords.AUTO`: the [`SubspaceCoords`](@ref) to track subspace
  ends in; `AUTO` picks intrinsic when `dim(L₁) <= codim(L₁)`.
* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `options...`: the keywords `tracker_options` and `endgame_options`.

# Example
```julia
@polyvar x y a
F = System([x^2 - a, y^2 - a]; variables = [x, y], parameters = [a])
starts = solutions(solve(fix_parameters(F, [1.0])))
solve(F, Continuation(starts, [1.0] => [4.0]))
```
"""
struct Continuation{E <: PathEnds} <: AbstractPathsAlgorithm
    starts::Vector{Vector{ComplexF64}}
    ends::E
    common::CommonOptions
    coords::SubspaceCoords.T
    early_stop::EarlyStop
end

Continuation(starts, ends; options...)::Continuation =
    continuation(starts, path_ends(ends); options...)
Continuation(starts; options...)::Continuation =
    continuation(starts, HomotopyEnds(); options...)

function continuation(
        starts, ends::E;
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        early_stop_callback = EarlyStop(),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )::Continuation{E} where {E <: PathEnds}
    check_subspace_coords(coords, ends)
    return Continuation{E}(
        start_vectors(starts), ends, CommonOptions(tracker_options, endgame_options),
        coords, EarlyStop(early_stop_callback),
    )
end

early_stop_callback(alg::Continuation)::EarlyStop = alg.early_stop

start_vectors(starts::AbstractVector{<:AbstractVector{<:Number}})::Vector{Vector{ComplexF64}} =
    [Vector{ComplexF64}(x) for x in starts]

@noinline function start_vectors(starts)
    Base.@nospecialize starts
    throw(
        ArgumentError(
            "`starts` must be a vector of points, got a $(typeof(starts)); pass a " *
                "`Result` as `solutions(r)`.",
        ),
    )
end

function path_ends(
        ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:Number}},
    )::ParameterEnds
    p₁, p₀ = ends
    length(p₁) == length(p₀) || throw(
        ArgumentError(
            "The start parameters have length $(length(p₁)) and the target " *
                "parameters $(length(p₀)); both ends need one value per parameter.",
        ),
    )
    return ParameterEnds(Vector{ComplexF64}(p₁), Vector{ComplexF64}(p₀))
end

function path_ends(ends::Pair{<:AffineSubspace, <:AffineSubspace})::SubspaceEnds
    L₁, L₀ = ends
    check_subspace_pair(L₁, L₀)
    return SubspaceEnds(
        convert(AffineSubspace{ComplexF64}, L₁), convert(AffineSubspace{ComplexF64}, L₀),
    )
end

path_ends(G::CloneableSystem)::StartSystemEnd = StartSystemEnd(G)

@noinline function path_ends(ends)
    Base.@nospecialize ends
    got = ends isa Pair ? "`$(typeof(first(ends))) => $(typeof(last(ends)))`" :
        "a $(typeof(ends))"
    throw(
        ArgumentError(
            "The ends of a `Continuation` are two parameter vectors `p₁ => p₀`, two " *
                "subspaces `L₁ => L₀` or a start system `G`, got $got.",
        ),
    )
end

check_subspace_coords(::SubspaceCoords.T, ::SubspaceEnds)::Nothing = nothing
check_subspace_coords(::SubspaceCoords.T, ::AffineSubspace)::Nothing = nothing

function check_subspace_coords(coords::SubspaceCoords.T, ::Any)::Nothing
    coords == SubspaceCoords.AUTO || throw(
        ArgumentError(
            "Only a path between subspaces has coordinates to choose, so " *
                "`coords = $coords` is not taken by other ends.",
        ),
    )
    return nothing
end

"""
    ParameterSweep(starts, p₁ => targets; transform_result, options...)
    ParameterSweep(starts, L₁ => Ls; transform_result, coords, options...)

One [`Continuation`](@ref) per target: track `starts` from the parameters `p₁`
to every parameter vector in `targets`, or from the subspace `L₁` to every
[`AffineSubspace`](@ref) in `Ls`, retargeting a single homotopy per target.
`solve(F, alg)` returns a `Vector` with one entry per target.

The targets are taken as given (map a transform over them at the call site) and
checked here: at least one, each of the start's length or dimension.

## Options

* `transform_result = tuple`: `transform_result(result, target)` builds each
  entry, so a long sweep need not retain every [`Result`](@ref). It must return
  one concrete type for every target, because the entry vector's element type is
  taken from the first entry.
* `coords = SubspaceCoords.AUTO`: as for [`Continuation`](@ref); parameter ends
  throw an `ArgumentError` for any other value.
* `options...`: the keywords `tracker_options` and `endgame_options`.

# Example
```julia
@polyvar x y a b c
F = System([x^2 + y^2 - 1, a * x + b * y + c]; variables = [x, y], parameters = [a, b, c])
p₁ = randn(ComplexF64, 3)
S₁ = solutions(solve(fix_parameters(F, p₁)))
targets = [rand(3) for _ in 1:100]
solve(F, ParameterSweep(S₁, p₁ => targets; transform_result = (r, p) -> real_solutions(r)))
```
"""
struct ParameterSweep{X <: Union{Vector{ComplexF64}, AffineSubspace{ComplexF64}}, TR} <:
    AbstractAlgorithm
    starts::Vector{Vector{ComplexF64}}
    start::X
    targets::Vector{X}
    common::CommonOptions
    coords::SubspaceCoords.T
    transform_result::TR
end

function ParameterSweep(
        starts, ends::Pair;
        transform_result::TR = tuple,
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )::ParameterSweep where {TR}
    targets = last(ends)
    targets isa AbstractVector && isempty(targets) &&
        throw(ArgumentError("A `ParameterSweep` needs at least one target."))
    return parameter_sweep(
        start_vectors(starts), sweep_ends(ends),
        CommonOptions(tracker_options, endgame_options), coords, transform_result,
    )
end

# Typed on both ends at once, so inference never pairs a start of one kind with
# targets of the other.
function parameter_sweep(
        starts::Vector{Vector{ComplexF64}}, (start, targets)::Tuple{X, Vector{X}},
        common::CommonOptions, coords::SubspaceCoords.T, transform_result::TR,
    )::ParameterSweep{X, TR} where {X, TR}
    check_subspace_coords(coords, start)
    return ParameterSweep(starts, start, targets, common, coords, transform_result)
end

function sweep_ends(
        ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:AbstractVector{<:Number}}},
    )::Tuple{Vector{ComplexF64}, Vector{Vector{ComplexF64}}}
    p₁ = Vector{ComplexF64}(first(ends))
    targets = Vector{ComplexF64}[path_ends(p₁ => q).target for q in last(ends)]
    return p₁, targets
end

function sweep_ends(
        ends::Pair{<:AffineSubspace, <:AbstractVector{<:AffineSubspace}},
    )::Tuple{AffineSubspace{ComplexF64}, Vector{AffineSubspace{ComplexF64}}}
    L₁ = convert(AffineSubspace{ComplexF64}, first(ends))
    targets = AffineSubspace{ComplexF64}[path_ends(L₁ => L).target for L in last(ends)]
    return L₁, targets
end

@noinline function sweep_ends(ends::Pair)
    Base.@nospecialize ends
    throw(
        ArgumentError(
            "The ends of a `ParameterSweep` are a parameter vector and a vector of " *
                "target parameters `p₁ => targets`, or a subspace and a vector of " *
                "target subspaces `L₁ => Ls`, got " *
                "`$(typeof(first(ends))) => $(typeof(last(ends)))`.",
        ),
    )
end
