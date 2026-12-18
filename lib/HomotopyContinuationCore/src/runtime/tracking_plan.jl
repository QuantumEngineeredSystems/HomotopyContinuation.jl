"""
    PathRoute

Abstract supertype for tracking-route descriptors carried by a [`TrackingPlan`](@ref).
"""
abstract type PathRoute end

"""
    HomotopyRoute <: PathRoute

Abstract supertype for [`PathRoute`](@ref) descriptors whose worker is an
[`EndgameTracker`](@ref) tracking an [`AbstractHomotopy`](@ref). Subtypes
implement [`route_homotopy`](@ref) and inherit [`worker_pool`](@ref),
[`path_worker`](@ref), and [`track_route!`](@ref) automatically.
"""
abstract type HomotopyRoute <: PathRoute end

builds_independent_workers(::PathRoute)::Bool = true

# A `DistributedExecutor` ships `CustomHomotopyRoute`'s factory, so a user type
# defined outside `Main` must be loaded on every worker process.
"""
    TrackingPlan{R <: PathRoute, X, S <: AbstractVector{X}} <: PathWork{PathResult}

Immutable work item describing a route `R`, start data `starts::S`, projective
groups, tracking/endgame options, excess-solution checkers, and run seed.
"""
struct TrackingPlan{R <: PathRoute, X, S <: AbstractVector{X}} <: PathWork{PathResult}
    route::R
    starts::S
    projective_groups::Vector{Vector{Int}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    excess_checkers::ExcessCheckers
    seed::UInt32
end

TrackingPlan(
    route::PathRoute, starts::AbstractVector, projective_groups::Vector{Vector{Int}},
    options::CommonOptions, run::RunSettings,
    excess_checkers::ExcessCheckers = ExcessCheckers(),
) = TrackingPlan(
    route, starts, projective_groups, options.tracker_options,
    options.endgame_options, excess_checkers, run.seed,
)

"""
    plan_route(plan::TrackingPlan) -> PathRoute

Return the [`PathRoute`](@ref) carried by `plan`.
"""
plan_route(plan::TrackingPlan) = plan.route

"""
    tracker_options(plan::TrackingPlan) -> TrackerOptions

Return the [`TrackerOptions`](@ref) configured on `plan`.
"""
tracker_options(plan::TrackingPlan)::TrackerOptions = plan.tracker_options

"""
    endgame_options(plan::TrackingPlan) -> EndgameOptions

Return the [`EndgameOptions`](@ref) configured on `plan`.
"""
endgame_options(plan::TrackingPlan)::EndgameOptions = plan.endgame_options

builds_independent_workers(plan::TrackingPlan)::Bool =
    builds_independent_workers(plan.route)

route_module(r::PathRoute)::Module = parentmodule(typeof(r))

work_modules(plan::TrackingPlan)::Tuple{Module, Module} =
    (parentmodule(typeof(plan)), route_module(plan.route))

"""
    route_homotopy(route::HomotopyRoute) -> AbstractHomotopy

Build a fresh task-local [`AbstractHomotopy`](@ref) instance for `route`.
[`HomotopyRoute`](@ref) subtypes implement this hook so [`path_worker`](@ref)
can wrap it in an [`EndgameTracker`](@ref) automatically.
"""
function route_homotopy end

path_worker(plan::TrackingPlan{<:HomotopyRoute})::EndgameTracker =
    route_tracker(plan.route, plan.tracker_options, plan.endgame_options)

route_tracker(r::HomotopyRoute, topts::TrackerOptions, eopts::EndgameOptions)::EndgameTracker =
    endgame_tracker(route_homotopy(r), topts, eopts)

"""
    worker_pool(route::PathRoute) -> WorkerPool

Allocate an empty [`WorkerPool`](@ref) whose element type matches the worker state
built for `route`.
"""
worker_pool(::HomotopyRoute)::WorkerPool{EndgameTracker} = WorkerPool{EndgameTracker}()

# `start_solution` is copied: the caller's `starts` vector outlives the result.
function track_path!(
        eg::EndgameTracker, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    track!(eg, x₀)
    return PathResult(eg; path_number = k, start_solution = copy(x₀))
end

"""
    track_route!(route::PathRoute, worker, start, i::Int) -> PathResult

Track the `i`-th path of `route` from `start` using the task-local `worker` built by
[`path_worker`](@ref). [`TrackingPlan`](@ref) calls `track_route!` and attaches its
projective groups to the returned [`PathResult`](@ref).
"""
track_route!(::PathRoute, worker, x₀::Vector{ComplexF64}, k::Int)::PathResult =
    track_path!(worker, x₀, k)

(plan::TrackingPlan)(worker, i::Int)::PathResult =
    with_projective_groups(
    track_route!(plan.route, worker, plan.starts[i], i), plan.projective_groups,
)

"""
    SolveCache

Prepared execution state for a path-tracking solve: executor, [`TrackingPlan`](@ref),
[`WorkerPool`](@ref), progress flag, and [`EarlyStop`](@ref) predicate.
"""
struct SolveCache{E <: AbstractExecutor, P <: TrackingPlan, S}
    executor::E
    plan::P
    workers::WorkerPool{S}
    show_progress::Bool
    early_stop::EarlyStop
end

SolveCache(
    run::RunSettings{E}, plan::TrackingPlan{R}, alg::AbstractAlgorithm,
    workers::WorkerPool = worker_pool(plan.route),
) where {E <: AbstractExecutor, R <: PathRoute} = SolveCache(
    run.executor, plan, workers, run.show_progress, early_stop_callback(alg),
)

# Closed lightweight target description so `TotalDegreeRoute` stays one concrete type
# across affine and projective (sliced) solves without allocating prototype target tapes.
@data TargetSpec begin
    struct Plain
        sys::System
    end
    struct Composed
        sys::CompositionSystem
    end
    struct FixedParam
        inner::TargetSpec
        parameters::Vector{ComplexF64}
    end
    struct Sliced
        inner::TargetSpec
        subspace::AffineSubspace{ComplexF64}
        chart::AffineChart
    end
end

const TargetSpecT = TargetSpec.Type

target_spec(F::System)::TargetSpecT = TargetSpec.Plain(F)
target_spec(F::CompositionSystem)::TargetSpecT = TargetSpec.Composed(F)
target_spec(F::FixedParameterSystem)::TargetSpecT =
    TargetSpec.FixedParam(target_spec(F.system), F.parameters)
target_spec(F::SlicedSystem)::TargetSpecT =
    TargetSpec.Sliced(target_spec(F.system), F.subspace, F.chart)

function system_evaluator(T::TargetSpecT)::SystemEvaluator
    return @match T begin
        TargetSpec.Plain(sys) => system_evaluator(sys)
        TargetSpec.Composed(sys) => system_evaluator(sys)
        TargetSpec.FixedParam(inner, p) => bound_evaluator(system_evaluator(inner), p)
        TargetSpec.Sliced(inner, subspace, chart) =>
            sliced_evaluator(system_evaluator(inner), subspace, chart)
    end
end

# `start` is a prototype evaluator; `target` stays lightweight so no extra prototype
# target tapes are allocated before workers are built.
struct TotalDegreeRoute <: HomotopyRoute
    start::SystemEvaluator
    target::TargetSpecT
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    chart::AffineChart
    γ::ComplexF64
end

TotalDegreeRoute(
    start::SystemEvaluator, target::CloneableSystem, γ::ComplexF64;
    A::FSMat{ComplexF64} = FSMat{ComplexF64}(zeros(ComplexF64, 0, 0)),
    perm::Vector{Int} = Int[],
    chart::AffineChart = AffineChart(),
)::TotalDegreeRoute = TotalDegreeRoute(
    start, target_spec(target), A, perm, chart, γ,
)

function route_homotopy(r::TotalDegreeRoute)::StraightLineHomotopy
    ev = system_evaluator(r.target)
    charted = isempty(r.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, r.chart))
    target = isempty(r.perm) ? charted : randomized_evaluator(charted, r.A, r.perm)
    return StraightLineHomotopy(system_evaluator(r.start), target, r.γ)
end

struct StartTargetRoute{G <: CloneableSystem, S <: CloneableSystem} <: HomotopyRoute
    start::G
    target::S
    chart::AffineChart
    γ::ComplexF64
end

function route_tracker(
        r::StartTargetRoute, topts::TrackerOptions, eopts::EndgameOptions,
    )::EndgameTracker
    H = StraightLineHomotopy(
        system_evaluator(r.start), system_evaluator(r.target), r.γ,
    )
    isempty(r.chart) && return endgame_tracker(H, topts, eopts)
    return endgame_tracker(AffineChartHomotopy(H, r.chart), topts, eopts)
end

# `homogeneous_in_parameters = false`, since the order-1 tangent shortcut is valid
# only for systems linear and homogeneous in the parameters.
struct ParameterRoute{S <: SystemLike} <: HomotopyRoute
    system::S
    start_parameters::Vector{ComplexF64}
    target_parameters::Vector{ComplexF64}
    chart::AffineChart
end

ParameterRoute(
    system::S, start_p::Vector{ComplexF64}, target_p::Vector{ComplexF64},
) where {S <: SystemLike} = ParameterRoute{S}(system, start_p, target_p, AffineChart())

function route_tracker(
        r::ParameterRoute, topts::TrackerOptions, eopts::EndgameOptions,
    )::EndgameTracker
    H = ParameterHomotopy(
        system_evaluator(r.system), r.start_parameters => r.target_parameters,
    )
    isempty(r.chart) && return endgame_tracker(H, topts, eopts)
    return endgame_tracker(AffineChartHomotopy(H, r.chart), topts, eopts)
end

struct SharedHomotopyFactory{H <: AbstractHomotopy}
    homotopy::H
end

(f::SharedHomotopyFactory)()::HomotopyEvaluator = HomotopyEvaluator(f.homotopy)

struct ClonedHomotopyFactory{H <: AbstractHomotopy}
    homotopy::H
end

(f::ClonedHomotopyFactory)()::HomotopyEvaluator =
    HomotopyEvaluator(clone_homotopy(f.homotopy))

homotopy_module(H::AbstractHomotopy)::Module = parentmodule(typeof(H))
homotopy_module(H::AffineChartHomotopy)::Module = homotopy_module(H.homotopy)
homotopy_module(H::FixedParameterHomotopy)::Module = homotopy_module(H.homotopy)

# Erases user homotopy types so `TrackingPlan`, `SolveCache`,
# and the executor loops compile once regardless of the concrete homotopy.
struct CustomHomotopyRoute <: HomotopyRoute
    factory::Base.RefValue{Any}
    independent::Bool
    mod::Module

    CustomHomotopyRoute(factory::SharedHomotopyFactory) =
        new(Ref{Any}(factory), false, homotopy_module(factory.homotopy))
    CustomHomotopyRoute(factory::ClonedHomotopyFactory) =
        new(Ref{Any}(factory), true, homotopy_module(factory.homotopy))
end

builds_independent_workers(r::CustomHomotopyRoute)::Bool = r.independent
route_module(r::CustomHomotopyRoute)::Module = r.mod

@noinline route_tracker(
    r::CustomHomotopyRoute, topts::TrackerOptions, eopts::EndgameOptions,
)::EndgameTracker = EndgameTracker(
    Tracker((r.factory[])()::HomotopyEvaluator; options = topts); options = eopts,
)
