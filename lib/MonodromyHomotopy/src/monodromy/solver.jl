abstract type MonodromyWorker{P} end

# The homotopy in `parameter` is the instance the tracker captured, so retargeting it
# retargets the tracker.
struct ParameterMonodromyWorker <: MonodromyWorker{Vector{ComplexF64}}
    tracker::EndgameTracker
    segment_tracker::Tracker
    base::Vector{ComplexF64}
    x_buffer::Vector{ComplexF64}
    u_buffer::Vector{ComplexF64}
    chart::AffineChart
    parameter::ParameterHomotopy
end

struct SubspaceMonodromyWorker <: MonodromyWorker{AffineSubspace{ComplexF64}}
    tracker::SubspaceTracker
    base::AffineSubspace{ComplexF64}
    x_buffer::Vector{ComplexF64}
end

function retarget!(
        ws::ParameterMonodromyWorker, p::Vector{ComplexF64},
        q::Vector{ComplexF64},
    )::Nothing
    set_parameters!(ws.parameter, p => q)
    return nothing
end
function retarget!(
        ws::SubspaceMonodromyWorker,
        p::AffineSubspace{ComplexF64}, q::AffineSubspace{ComplexF64},
    )::Nothing
    set_parameters!(ws.tracker, p => q)
    return nothing
end

function set_loop_segment!(
        ws::ParameterMonodromyWorker, loop::MonodromyLoop{Vector{ComplexF64}}, segment::Int,
    )::Nothing
    segment == 1 && return retarget!(ws, loop.p, loop.p₁)
    segment == 2 && return retarget!(ws, loop.p₁, loop.p₂)
    segment == 3 && return retarget!(ws, loop.p₂, loop.p)
    throw(ArgumentError("Vector-parameter loops have 3 segments, got $segment."))
end
function set_loop_segment!(
        ws::SubspaceMonodromyWorker, loop::MonodromyLoop{AffineSubspace{ComplexF64}},
        segment::Int,
    )::Nothing
    segment == 1 && return retarget!(ws, loop.p, loop.p₀₁)
    segment == 2 && return retarget!(ws, loop.p₀₁, loop.p₁)
    segment == 3 && return retarget!(ws, loop.p₁, loop.p₂)
    segment == 4 && return retarget!(ws, loop.p₂, loop.p)
    throw(ArgumentError("Subspace loops have 4 segments, got $segment."))
end

function tracker_input!(ws::ParameterMonodromyWorker)::Vector{ComplexF64}
    copyto!(ws.u_buffer, ws.x_buffer)
    isempty(ws.chart) || on_chart!(ws.u_buffer, ws.chart)
    return ws.u_buffer
end

function track_middle_segment!(
        ws::ParameterMonodromyWorker, seed::TrackSeed,
    )::Tuple{Bool, TrackSeed}
    tr = ws.segment_tracker
    u = tracker_input!(ws)
    code = track!(tr, u, 1.0 => 0.0, seed)
    code == TrackerCode.SUCCESS || return false, seed
    copyto!(ws.x_buffer, current_point(tr))
    return true, track_seed(tr)
end

function track_middle_segment!(
        ws::SubspaceMonodromyWorker, seed::TrackSeed,
    )::Tuple{Bool, TrackSeed}
    code, next_seed = track_segment!(ws.tracker, ws.x_buffer, seed)
    return code == TrackerCode.SUCCESS, next_seed
end

function track_start!(
        ws::ParameterMonodromyWorker, x::AbstractVector{ComplexF64},
    )::PathResult
    retarget!(ws, ws.base, ws.base)
    copyto!(ws.x_buffer, x)
    u = tracker_input!(ws)
    track!(ws.tracker, u, 1.0 => 0.0, TrackSeed())
    r = PathResult(ws.tracker)
    copyto!(ws.x_buffer, solution(r))
    isempty(ws.chart) || on_chart!(ws.x_buffer, ws.chart)
    return update_path_result(r; solution = copy(ws.x_buffer))
end

function track_start!(
        ws::SubspaceMonodromyWorker, x::AbstractVector{ComplexF64},
    )::PathResult
    retarget!(ws, ws.base, ws.base)
    copyto!(ws.x_buffer, x)
    track!(ws.tracker, ws.x_buffer, TrackSeed())
    return PathResult(ws.tracker)
end

struct LoopWork{B} <: PathWork{MonodromyJobResult}
    builder::B
end

# Only the admitting task writes it.
mutable struct MonodromySolver{
        P, W <: MonodromyWorker{P}, B, UP <: UniquePoints, MO <: MonodromySettings,
        CS <: DuplicateCheckStore,
    }
    const work::LoopWork{B}
    const pool::WorkerPool{W}
    loops::Vector{MonodromyLoop{P}}
    const unique_points::UP
    const certified_solutions::CS
    const options::MO
    statistics::MonodromyStatistics
    const trace::Matrix{ComplexF64}
    trace_scale::Float64
    trace_paths::Int
    trace_dropped::Int
end

# The two aliases partition the `CS` bound, so the deduplication path has a
# method for every solver.
const HeuristicMonodromySolver = MonodromySolver{
    P, W, B, UP, MO, NoCertifiedSolutions,
} where {P, W <: MonodromyWorker{P}, B, UP <: UniquePoints, MO <: MonodromySettings}
const CertifiedMonodromySolver = MonodromySolver{
    P, W, B, UP, MO, CS,
} where {
    P, W <: MonodromyWorker{P}, B, UP <: UniquePoints, MO <: MonodromySettings,
    CS <: AbstractCertifiedSolutions,
}

# `isempty` is a constant of the `GroupActions` type, so only one branch compiles.
function with_chart_actions(
        f::Fn, options::MonodromySettings, chart::AffineChart, use_chart::Bool,
    ) where {Fn}
    actions = options.group_actions
    (!isempty(actions) && options.equivalence_classes) ||
        return f(GroupActions(), AffineChart())
    return f(actions, use_chart ? chart : AffineChart())
end

function with_monodromy_solver_from_builder(
        f::Fn, worker::W, builder::B, n::Int,
        options::MO, chart::AffineChart, use_chart::Bool,
        # Required, so a new route cannot silently downgrade to the heuristic check.
        certified_solutions::CS,
    ) where {
        Fn, P, W <: MonodromyWorker{P}, B, MO <: MonodromySettings, CS <: DuplicateCheckStore,
    }
    return with_chart_actions(options, chart, use_chart) do group_actions, orbit_chart
        f(
            monodromy_solver_from_builder(
                worker, builder, n, options, group_actions, orbit_chart,
                certified_solutions,
            ),
        )
    end
end

function monodromy_solver_from_builder(
        worker::W, builder::B, n::Int, options::MO,
        group_actions::GA, orbit_chart::AffineChart, certified_solutions::CS,
    ) where {
        P, W <: MonodromyWorker{P}, B, GA <: GroupActions, MO <: MonodromySettings,
        CS <: DuplicateCheckStore,
    }
    unique_points = UniquePoints(
        n; distance = options.distance, group_actions = group_actions, chart = orbit_chart,
    )
    tv = options.trace_vars
    0 <= tv <= n || throw(ArgumentError("`trace_vars` must be in 0:$n, got $tv."))
    trace = zeros(ComplexF64, tv == 0 ? n : tv, 3)
    return MonodromySolver(
        LoopWork(builder),
        WorkerPool([worker]),
        MonodromyLoop{P}[],
        unique_points,
        certified_solutions,
        options,
        MonodromyStatistics(),
        trace,
        0.0,
        0,
        0,
    )
end

# Every worker tracks the same homotopy, so `gamma` is drawn once.
struct MonodromyBuilder{S <: SystemLike, P}
    system::S
    base::P
    chart::AffineChart
    nvariables::Int
    tracker_options::TrackerOptions
    gamma::ComplexF64
    coords::SubspaceCoords.T
end

(builder::MonodromyBuilder{S, Vector{ComplexF64}})() where {S} =
    monodromy_worker(system_evaluator(builder.system), builder)
(builder::MonodromyBuilder{S, AffineSubspace{ComplexF64}})() where {S} =
    monodromy_worker(builder)

function monodromy_worker(
        sys_eval::SystemEvaluator, b::MonodromyBuilder{S, Vector{ComplexF64}},
    )::ParameterMonodromyWorker where {S}
    H = ParameterHomotopy(sys_eval, b.base => b.base)
    tracked = isempty(b.chart) ? H : AffineChartHomotopy(H, b.chart)
    tr = Tracker(tracked; options = b.tracker_options)
    eg = EndgameTracker(tr; options = MONODROMY_ENDGAME)
    return ParameterMonodromyWorker(
        eg, tr, copy(b.base), zeros(ComplexF64, b.nvariables),
        zeros(ComplexF64, b.nvariables), b.chart, H,
    )
end

function monodromy_worker(
        b::MonodromyBuilder{S, AffineSubspace{ComplexF64}},
    )::SubspaceMonodromyWorker where {S}
    T = SubspaceTracker(
        b.system, b.base => b.base;
        chart = b.chart, gamma = b.gamma, coords = b.coords,
        tracker_options = b.tracker_options, endgame_options = MONODROMY_ENDGAME,
    )
    return SubspaceMonodromyWorker(T, copy(b.base), zeros(ComplexF64, b.nvariables))
end

@noinline certification_needs_equations(F) = throw(
    ArgumentError(
        "`duplicate_check = CertifiedDuplicates()` certifies the equations of a " *
            "`System`, which a $(typeof(F)) does not carry.",
    ),
)

with_certified_system(fn::F, G::System, chart::AffineChart) where {F} =
    isempty(chart) ? fn(G) :
    fn(rebuild_sliced(G, full_subspace(nvariables(G)), chart))
with_certified_system(
    fn::F, G::System, L::AffineSubspace{ComplexF64}, chart::AffineChart,
) where {F} = fn(rebuild_sliced(G, L, chart))
with_certified_system(::F, G::SystemLike, ::AffineChart) where {F} =
    certification_needs_equations(G)
with_certified_system(
    ::F, G::SystemLike, ::AffineSubspace{ComplexF64}, ::AffineChart,
) where {F} = certification_needs_equations(G)

with_certified_accumulator(
    f::Fn, ::SystemLike, ::HeuristicDuplicates, base, ::AffineChart,
) where {Fn} = f(NoCertifiedSolutions())

function with_certified_accumulator(
        f::Fn, F::SystemLike, check::CertifiedDuplicates, p::Vector{ComplexF64},
        chart::AffineChart,
    ) where {Fn}
    return with_certified_system(F, chart) do G
        f(monodromy_certified_solutions(G, p, check))
    end
end

function with_certified_accumulator(
        f::Fn, F::SystemLike, check::CertifiedDuplicates,
        L::AffineSubspace{ComplexF64}, chart::AffineChart,
    ) where {Fn}
    # The sliced system is parameter-free.
    return with_certified_system(F, L, chart) do G
        f(monodromy_certified_solutions(G, ComplexF64[], check))
    end
end

# All workers share one affine chart so that deduplication is consistent.
function with_monodromy_solver(
        f::Fn, F::SystemLike, p::Vector{ComplexF64}, options::MonodromySettings,
        tracker_options::TrackerOptions, rng::Random.AbstractRNG,
        start_solutions::AbstractVector{<:AbstractVector},
        ev::SystemEvaluator = system_evaluator(F),
    ) where {Fn}
    n = nvariables(F)
    proj = projective_groups(F)
    projective = !isempty(proj)
    chart = projective ? conditioned_chart(rng, proj, n, start_solutions) : AffineChart()
    builder = MonodromyBuilder(
        F, copy(p), chart, n, tracker_options, complex(1.0),
        SubspaceCoords.EXTRINSIC,
    )
    worker = monodromy_worker(ev, builder)
    return with_certified_accumulator(F, options.duplicate_check, copy(p), chart) do cs
        with_monodromy_solver_from_builder(
            f, worker, builder, n, options, chart, projective, cs,
        )
    end
end

function with_monodromy_solver(
        f::Fn, F::SystemLike, L::AffineSubspace{ComplexF64}, options::MonodromySettings,
        tracker_options::TrackerOptions, coords::SubspaceCoords.T,
        rng::Random.AbstractRNG,
        start_solutions::AbstractVector{<:AbstractVector},
    ) where {Fn}
    n = nvariables(F)
    proj = compatible_projective_groups(F, L)
    projective = !isempty(proj)
    # Drawn even affinely, to keep the random stream in step.
    drawn = projective ? conditioned_chart(rng, proj, n, start_solutions) :
        AffineChart(randn(rng, ComplexF64, n))
    chart = projective ? drawn : AffineChart()
    gamma = random_gamma(rng)
    builder = MonodromyBuilder(
        F, copy(L), chart, n, tracker_options, gamma, coords,
    )
    return with_certified_accumulator(F, options.duplicate_check, L, chart) do cs
        with_monodromy_solver_from_builder(
            f, builder(), builder, n, options, drawn, projective, cs,
        )
    end
end

function add_loop!(
        MS::MonodromySolver, rng::Random.AbstractRNG,
        results::Vector{PathResult},
    )
    base = MS.pool.states[1].base
    push!(
        MS.loops,
        MonodromyLoop(
            base, MS.options.parameter_sampler, rng,
            trace_step(base, results, size(MS.trace, 1)),
        ),
    )
    Threads.atomic_add!(MS.statistics.generated_loops, 1)
    if MS.options.record_permutations
        push!(MS.statistics.permutations, zeros(Int, length(MS.unique_points)))
    end
    return MS
end
loop(MS::MonodromySolver, i::Int) = MS.loops[i]
nloops(MS::MonodromySolver)::Int = length(MS.loops)

reset_certified!(::HeuristicMonodromySolver) = nothing
reset_certified!(MS::CertifiedMonodromySolver) =
    (empty!(MS.certified_solutions); nothing)

function reset_loops!(MS::MonodromySolver{P}) where {P}
    MS.loops = MonodromyLoop{P}[]
    return MS
end

function reset_trace!(MS::MonodromySolver)::Nothing
    MS.trace .= 0
    MS.trace_scale = 0.0
    MS.trace_paths = 0
    MS.trace_dropped = 0
    return nothing
end

# A trace that lost paths is short by their contribution, so a failed
# trace test is attributed through this first.
trace_complete(MS::MonodromySolver)::Bool = MS.trace_dropped == 0

# The trace is a sum over all `nsolutions` points along the newest loop. A stop inside
# a generation, or a solution that only ran older loops, leaves it short.
trace_conclusive(MS::MonodromySolver, nsolutions::Int)::Bool =
    nsolutions > 0 && MS.trace_paths == nsolutions && trace_complete(MS)

"""
    trace_residual(sums::AbstractMatrix{ComplexF64}, scale::Float64) -> Float64

The trace residual of the sums `sums = [s₋ s₀ s₊]` of the points on three equally
spaced slices, whose norms sum to `scale` over the three: `‖s₋ - 2s₀ + s₊‖ / scale`.
The sums of a complete set of points move affinely with the slice, so the residual
vanishes exactly then, up to the points' relative accuracy, and it does not change
when the coordinates are scaled. A non-positive or non-finite `scale` gives `NaN`.
"""
function trace_residual(sums::AbstractMatrix{ComplexF64}, scale::Float64)::Float64
    # The scale of the points and not the spread of the sums: the sums of a complete
    # fiber in the parameter form can stand still. Summed over the three slices, since
    # one of them may hold only the origin.
    size(sums, 2) == 3 || throw(
        ArgumentError(
            "`trace_residual` requires a 3-column matrix, got $(size(sums, 2)) columns.",
        ),
    )
    (isfinite(scale) && scale > 0) || return NaN
    return LA.norm(view(sums, :, 1) - 2 * view(sums, :, 2) + view(sums, :, 3)) / scale
end

# The outer `max` keeps the clamp bounds ordered when sqrt(accuracy) < 1e-14.
# Within this radius Newton's method contracts to the same solution.
uniqueness_rtol(ω::Float64, acc::Float64)::Float64 =
    clamp(0.25 * inv(ω)^2, 1.0e-14, max(1.0e-14, sqrt(acc)))
uniqueness_rtol(res::PathResult)::Float64 =
    uniqueness_rtol(track_seed(res).ω, accuracy(res))
uniqueness_rtol(res::MonodromyJobResult)::Float64 =
    uniqueness_rtol(res.ω, res.accuracy)

function count_trace_dropped!(MS::MonodromySolver)::Nothing
    MS.trace_dropped += 1
    return nothing
end

function accumulate_trace!(MS::MonodromySolver, columns::Matrix{ComplexF64})::Nothing
    tv = size(MS.trace, 1)
    @inbounds for j in 1:3, i in 1:tv
        MS.trace[i, j] += columns[i, j]
    end
    for j in 1:3
        MS.trace_scale += LA.norm(view(columns, 1:tv, j))
    end
    MS.trace_paths += 1
    return nothing
end

function monodromy_job_result(
        tracker::Union{EndgameTracker, SubspaceTracker}, job::MonodromyJob,
        x::Vector{ComplexF64}, trace::Matrix{ComplexF64},
    )::MonodromyJobResult
    acc = accuracy(tracker)
    sd = track_seed(tracker)
    is_singular(tracker) && return MonodromyJobResult(
        job.id, job.loop_id, true, true, ComplexF64[], acc,
        sd.ω, sd.μ, accepted_steps(tracker), rejected_steps(tracker),
        endgame_steps(tracker), used_extended_precision(tracker), trace,
    )
    return MonodromyJobResult(
        job.id, job.loop_id, true, false, copy(x), acc, sd.ω, sd.μ,
        accepted_steps(tracker), rejected_steps(tracker), endgame_steps(tracker),
        used_extended_precision(tracker), trace,
    )
end

function finish_loop_segment!(
        ws::ParameterMonodromyWorker, job::MonodromyJob{Vector{ComplexF64}},
        seed::TrackSeed, trace::Matrix{ComplexF64},
    )::MonodromyJobResult
    u = tracker_input!(ws)
    eg = ws.tracker
    eg_code = track!(eg, u, 1.0 => 0.0, seed)
    eg_code == EndgameCode.SUCCESS || return failed_job_result(job, trace)
    if !is_singular(eg)
        copyto!(ws.x_buffer, solution(eg))
        isempty(ws.chart) || on_chart!(ws.x_buffer, ws.chart)
    end
    return monodromy_job_result(eg, job, ws.x_buffer, trace)
end

function finish_loop_segment!(
        ws::SubspaceMonodromyWorker, job::MonodromyJob{AffineSubspace{ComplexF64}},
        seed::TrackSeed, trace::Matrix{ComplexF64},
    )::MonodromyJobResult
    eg_code = track!(ws.tracker, ws.x_buffer, seed)
    eg_code == EndgameCode.SUCCESS || return failed_job_result(job, trace)
    return monodromy_job_result(ws.tracker, job, ws.x_buffer, trace)
end

function track_loop!(
        ws::MonodromyWorker{P}, job::MonodromyJob{P},
    )::MonodromyJobResult where {P}
    x = ws.x_buffer
    loop = job.loop
    copyto!(x, job.x)
    trace = EMPTY_TRACE_COLUMNS
    seed = job.seed

    if P === AffineSubspace{ComplexF64} && job.collect_trace
        cols = Matrix{ComplexF64}(undef, length(x), 3)
        copyto!(view(cols, :, 1), x)
        set_loop_segment!(ws, loop, 1)
        ok, seed = track_middle_segment!(ws, seed)
        ok || return failed_job_result(job, trace)
        copyto!(view(cols, :, 2), x)
        set_loop_segment!(ws, loop, 2)
        ok, seed = track_middle_segment!(ws, seed)
        ok || return failed_job_result(job, trace)
        copyto!(view(cols, :, 3), x)
        trace = cols
    else
        retarget!(ws, loop.p, loop.p₁)
        ok, seed = track_middle_segment!(ws, seed)
        ok || return failed_job_result(job, trace)
    end

    retarget!(ws, loop.p₁, loop.p₂)
    ok, seed = track_middle_segment!(ws, seed)
    ok || return failed_job_result(job, trace)

    retarget!(ws, loop.p₂, loop.p)
    return finish_loop_segment!(ws, job, seed, trace)
end
