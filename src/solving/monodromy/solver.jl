# The homotopy in `parameter`, `intrinsic` or `extrinsic` is the instance the
# tracker captured, so retargeting it retargets the tracker.
struct MonodromyWorkerState{P}
    tracker::EndgameTracker
    base::P
    x_buffer::Vector{ComplexF64}
    u_buffer::Vector{ComplexF64}
    chart::Vector{ComplexF64}
    parameter::Vector{ParameterHomotopy}
    intrinsic::Vector{IntrinsicSubspaceHomotopy}
    extrinsic::Vector{ExtrinsicSubspaceHomotopy}
    homotopy_size::Tuple{Int, Int}
end

function retarget!(
        ws::MonodromyWorkerState{Vector{ComplexF64}}, p::Vector{ComplexF64},
        q::Vector{ComplexF64},
    )::Nothing
    set_parameters!(ws.parameter[1], p => q)
    return nothing
end
function retarget!(
        ws::MonodromyWorkerState{AffineSubspace{ComplexF64}},
        p::AffineSubspace{ComplexF64}, q::AffineSubspace{ComplexF64},
    )::Nothing
    if isempty(ws.intrinsic)
        set_parameters!(ws.extrinsic[1], p => q)
    else
        set_parameters!(ws.intrinsic[1], p => q)
    end
    return nothing
end

function set_loop_segment!(
        ws::MonodromyWorkerState, loop::MonodromyLoop{Vector{ComplexF64}}, segment::Int,
    )::Nothing
    segment == 1 && return retarget!(ws, loop.p, loop.p₁)
    segment == 2 && return retarget!(ws, loop.p₁, loop.p₂)
    segment == 3 && return retarget!(ws, loop.p₂, loop.p)
    throw(ArgumentError("Vector-parameter loops have 3 segments, got $segment."))
end
function set_loop_segment!(
        ws::MonodromyWorkerState, loop::MonodromyLoop{AffineSubspace{ComplexF64}},
        segment::Int,
    )::Nothing
    segment == 1 && return retarget!(ws, loop.p, loop.p₀₁)
    segment == 2 && return retarget!(ws, loop.p₀₁, loop.p₁)
    segment == 3 && return retarget!(ws, loop.p₁, loop.p₂)
    segment == 4 && return retarget!(ws, loop.p₂, loop.p)
    throw(ArgumentError("Subspace loops have 4 segments, got $segment."))
end

function tracker_input!(ws::MonodromyWorkerState)::Vector{ComplexF64}
    if isempty(ws.intrinsic)
        copyto!(ws.u_buffer, ws.x_buffer)
        isempty(ws.chart) || on_chart!(ws.u_buffer, ws.chart)
    else
        isempty(ws.chart) || on_chart!(ws.x_buffer, ws.chart)
        intrinsic_coordinates!(ws.u_buffer, ws.intrinsic[1], ws.x_buffer, complex(1.0))
    end
    return ws.u_buffer
end

function tracker_output!(
        ws::MonodromyWorkerState, u::AbstractVector{ComplexF64},
    )::Nothing
    if isempty(ws.intrinsic)
        copyto!(ws.x_buffer, u)
    else
        ambient_coordinates!(ws.x_buffer, ws.intrinsic[1], u, complex(0.0))
    end
    return nothing
end

# The intrinsic route's ambient points already lie on its chart.
function normalize_solution!(
        ws::MonodromyWorkerState, x::AbstractVector{ComplexF64},
    )::Nothing
    (isempty(ws.chart) || !isempty(ws.intrinsic)) && return nothing
    on_chart!(x, ws.chart)
    return nothing
end

with_solution(r::PathResult, sol::Vector{ComplexF64})::PathResult =
    with_fields(r, (solution = sol,))

function finalize_result(ws::MonodromyWorkerState, r::PathResult)::PathResult
    tracker_output!(ws, r.solution)
    normalize_solution!(ws, ws.x_buffer)
    return with_solution(r, copy(ws.x_buffer))
end

function track_middle_segment!(
        ws::MonodromyWorkerState, ω::Float64, μ::Float64, extended_precision::Bool,
    )::Bool
    tr = ws.tracker.tracker
    u = tracker_input!(ws)
    code = resume_track!(tr, u, complex(1.0), complex(0.0), ω, μ, extended_precision)
    code == TrackerCode.SUCCESS || return false
    tracker_output!(ws, tr.state.x)
    return true
end

# Monodromy tracks to regular roots at the base parameters (`endgame_start == 0`), so
# `Tracker` runs the segment directly and `tracking_stopped!` refines, verifies and
# classifies the endpoint without running the singular jump-to-zero probe on every loop.
function finish_monodromy_endpoint!(eg::EndgameTracker)::EndgameCode.T
    reset_state!(eg.state)
    eg.state.target = complex(0.0)
    init!(eg.val)
    tracking_stopped!(eg)
    return eg.state.code
end

function track_start!(
        ws::MonodromyWorkerState, x::AbstractVector{ComplexF64},
    )::PathResult
    retarget!(ws, ws.base, ws.base)
    copyto!(ws.x_buffer, x)
    u = tracker_input!(ws)
    resume_track!(
        ws.tracker.tracker, u, complex(1.0), complex(0.0), NaN, NaN, false,
    )
    finish_monodromy_endpoint!(ws.tracker)
    return finalize_result(ws, PathResult(ws.tracker))
end

struct LoopWork{B} <: PathWork{MonodromyJobResult}
    builder::B
end

# Only the admitting task writes it.
mutable struct MonodromySolver{
        P, B, UP <: UniquePoints, MO <: MonodromySettings,
        CS <: DuplicateCheckStore,
    }
    const work::LoopWork{B}
    const pool::WorkerPool{MonodromyWorkerState{P}}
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
    P, B, UP, MO, NoCertifiedSolutions,
} where {P, B, UP <: UniquePoints, MO <: MonodromySettings}
const CertifiedMonodromySolver = MonodromySolver{
    P, B, UP, MO, CS,
} where {
    P, B, UP <: UniquePoints, MO <: MonodromySettings,
    CS <: AbstractCertifiedSolutions,
}

# `has_actions` is a constant of the options type, so only one branch compiles.
function with_chart_actions(
        f::Fn, options::MonodromySettings, chart::Vector{ComplexF64}, use_chart::Bool,
    ) where {Fn}
    actions = options.group_actions
    (has_actions(actions) && options.equivalence_classes) ||
        return f(no_group_actions(), ComplexF64[])
    return f(actions, use_chart ? chart : ComplexF64[])
end

function with_monodromy_solver_from_builder(
        f::Fn, worker::MonodromyWorkerState{P}, builder::B, n::Int,
        options::MO, chart::Vector{ComplexF64}, use_chart::Bool,
        # Required, so a new route cannot silently downgrade to the heuristic check.
        certified_solutions::CS,
    ) where {
        Fn, P, B, MO <: MonodromySettings, CS <: DuplicateCheckStore,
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
        worker::MonodromyWorkerState{P}, builder::B, n::Int, options::MO,
        group_actions::GA, orbit_chart::Vector{ComplexF64}, certified_solutions::CS,
    ) where {
        P, B, GA <: GroupActions, MO <: MonodromySettings, CS <: DuplicateCheckStore,
    }
    unique_points = UniquePoints(n, options.distance, group_actions, orbit_chart)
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
    chart::Vector{ComplexF64}
    nvariables::Int
    tracker_options::TrackerOptions
    gamma::ComplexF64
    coords::SubspaceCoords.T
end

(builder::MonodromyBuilder)() =
    monodromy_worker(system_evaluator(builder.system), builder)

function monodromy_worker(
        sys_eval::SystemEvaluator, b::MonodromyBuilder{S, Vector{ComplexF64}},
    )::MonodromyWorkerState{Vector{ComplexF64}} where {S}
    H = ParameterHomotopy(sys_eval, b.base => b.base)
    parameter = ParameterHomotopy[H]
    intrinsic = IntrinsicSubspaceHomotopy[]
    extrinsic = ExtrinsicSubspaceHomotopy[]
    isempty(b.chart) &&
        return monodromy_worker_state(H, b, parameter, intrinsic, extrinsic)
    return monodromy_worker_state(
        AffineChartHomotopy(H, b.chart), b, parameter, intrinsic, extrinsic,
    )
end

function monodromy_worker(
        sys_eval::SystemEvaluator, b::MonodromyBuilder{S, AffineSubspace{ComplexF64}},
    )::MonodromyWorkerState{AffineSubspace{ComplexF64}} where {S}
    L = b.base
    parameter = ParameterHomotopy[]
    if b.coords == SubspaceCoords.INTRINSIC
        base_eval = isempty(b.chart) ? sys_eval :
            SystemEvaluator(AffineChartSystem(sys_eval, b.chart))
        Hi = IntrinsicSubspaceHomotopy(base_eval, L => L; gamma = b.gamma)
        return monodromy_worker_state(
            Hi, b, parameter, IntrinsicSubspaceHomotopy[Hi], ExtrinsicSubspaceHomotopy[],
        )
    end
    He = ExtrinsicSubspaceHomotopy(sys_eval, L => L; gamma = b.gamma)
    intrinsic = IntrinsicSubspaceHomotopy[]
    extrinsic = ExtrinsicSubspaceHomotopy[He]
    isempty(b.chart) &&
        return monodromy_worker_state(He, b, parameter, intrinsic, extrinsic)
    return monodromy_worker_state(
        AffineChartHomotopy(He, b.chart), b, parameter, intrinsic, extrinsic,
    )
end

function monodromy_worker_state(
        H::AbstractHomotopy, b::MonodromyBuilder{S, P},
        parameter::Vector{ParameterHomotopy},
        intrinsic::Vector{IntrinsicSubspaceHomotopy},
        extrinsic::Vector{ExtrinsicSubspaceHomotopy},
    )::MonodromyWorkerState{P} where {S, P}
    eg = endgame_tracker(H, b.tracker_options, MONODROMY_ENDGAME)
    m, n_u = size(H)
    return MonodromyWorkerState{P}(
        eg, copy(b.base), zeros(ComplexF64, b.nvariables), zeros(ComplexF64, n_u),
        b.chart, parameter, intrinsic, extrinsic, (m, n_u),
    )
end

function chart_alignment(
        v::Vector{ComplexF64}, S::AbstractVector{<:AbstractVector},
    )::Float64
    q = Inf
    nv = LA.norm(v)
    for x in S
        length(x) == length(v) || continue
        nx = LA.norm(x)
        iszero(nx) && continue
        λ = zero(ComplexF64)
        for i in eachindex(v)
            λ += v[i] * x[i]
        end
        q = min(q, abs(λ) / (nv * nx))
    end
    return q
end

# `on_chart!` divides by v'x, so a chart normal near-orthogonal to a start
# solution costs the tracker the digits the trace test needs.
function conditioned_chart(
        rng::Random.AbstractRNG, n::Int, S::AbstractVector{<:AbstractVector},
    )::Vector{ComplexF64}
    chart = randn(rng, ComplexF64, n)
    q = chart_alignment(chart, S)
    for _ in 2:16
        q >= 0.2 && break
        v = randn(rng, ComplexF64, n)
        qv = chart_alignment(v, S)
        if qv > q
            chart, q = v, qv
        end
    end
    return chart
end

@noinline certification_needs_equations(F) = throw(
    ArgumentError(
        "`duplicate_check = CertifiedDuplicates()` certifies the equations of a " *
            "`System`, which a $(typeof(F)) does not carry.",
    ),
)

with_certified_system(fn::F, G::System, chart::Vector{ComplexF64}) where {F} =
    isempty(chart) ? fn(G) :
    fn(rebuild_sliced(G, full_subspace(nvariables(G)), chart))
with_certified_system(
    fn::F, G::System, L::AffineSubspace{ComplexF64}, chart::Vector{ComplexF64},
) where {F} = fn(rebuild_sliced(G, L, chart))
with_certified_system(::F, G::SystemLike, ::Vector{ComplexF64}) where {F} =
    certification_needs_equations(G)
with_certified_system(
    ::F, G::SystemLike, ::AffineSubspace{ComplexF64}, ::Vector{ComplexF64},
) where {F} = certification_needs_equations(G)

with_certified_accumulator(
    f::Fn, ::SystemLike, ::HeuristicDuplicates, base, ::Vector{ComplexF64},
) where {Fn} = f(NoCertifiedSolutions())

function with_certified_accumulator(
        f::Fn, F::SystemLike, check::CertifiedDuplicates, p::Vector{ComplexF64},
        chart::Vector{ComplexF64},
    ) where {Fn}
    return with_certified_system(F, chart) do G
        f(monodromy_certified_solutions(G, p, check))
    end
end

function with_certified_accumulator(
        f::Fn, F::SystemLike, check::CertifiedDuplicates,
        L::AffineSubspace{ComplexF64}, chart::Vector{ComplexF64},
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
    projective = is_homogeneous(F)
    chart = projective ? conditioned_chart(rng, n, start_solutions) : ComplexF64[]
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
    projective = is_linear(L) && is_homogeneous(F)
    # Drawn even affinely, to keep the random stream in step.
    drawn = projective ? conditioned_chart(rng, n, start_solutions) :
        randn(rng, ComplexF64, n)
    chart = projective ? drawn : ComplexF64[]
    gamma = random_gamma(rng)
    builder = MonodromyBuilder(
        F, copy(L), chart, n, tracker_options, gamma,
        resolved_coords(coords, L),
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
uniqueness_rtol(res::Union{PathResult, MonodromyJobResult})::Float64 =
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

function track_loop!(
        ws::MonodromyWorkerState{P}, job::MonodromyJob{P},
    )::MonodromyJobResult where {P}
    tr = ws.tracker.tracker
    x = ws.x_buffer
    loop = job.loop
    copyto!(x, job.x)
    trace = EMPTY_TRACE_COLUMNS

    if P === AffineSubspace{ComplexF64} && job.collect_trace
        cols = Matrix{ComplexF64}(undef, length(x), 3)
        copyto!(view(cols, :, 1), x)
        set_loop_segment!(ws, loop, 1)
        track_middle_segment!(ws, job.ω, job.μ, job.extended_precision) ||
            return failed_job_result(job, trace)
        copyto!(view(cols, :, 2), x)
        set_loop_segment!(ws, loop, 2)
        track_middle_segment!(ws, tr.state.ω, tr.state.μ, tr.state.extended_prec) ||
            return failed_job_result(job, trace)
        copyto!(view(cols, :, 3), x)
        trace = cols
    else
        retarget!(ws, loop.p, loop.p₁)
        track_middle_segment!(ws, job.ω, job.μ, job.extended_precision) ||
            return failed_job_result(job, trace)
    end

    retarget!(ws, loop.p₁, loop.p₂)
    track_middle_segment!(ws, tr.state.ω, tr.state.μ, tr.state.extended_prec) ||
        return failed_job_result(job, trace)

    retarget!(ws, loop.p₂, loop.p)
    u = tracker_input!(ws)
    eg = ws.tracker
    eg_code = if iszero(eg.options.endgame_start)
        tr_code = resume_track!(
            tr, u, complex(1.0), complex(0.0), tr.state.ω, tr.state.μ,
            tr.state.extended_prec,
        )
        tr_code == TrackerCode.SUCCESS || return failed_job_result(job, trace)
        finish_monodromy_endpoint!(eg)
    else
        resume_track!(
            eg, u, complex(1.0), complex(0.0), tr.state.ω, tr.state.μ,
            tr.state.extended_prec,
        )
    end
    eg_code == EndgameCode.SUCCESS || return failed_job_result(job, trace)
    state = eg.state
    ts = tr.state
    acc = isnan(state.accuracy) ? ts.accuracy : state.accuracy
    state.singular && return MonodromyJobResult(
        job.id, job.loop_id, true, true, ComplexF64[], acc,
        ts.ω, ts.μ, ts.accepted_steps, ts.rejected_steps, state.steps_eg,
        ts.used_extended_prec, trace,
    )
    tracker_output!(ws, state.solution)
    normalize_solution!(ws, x)
    return MonodromyJobResult(
        job.id, job.loop_id, true, false, copy(x), acc, ts.ω, ts.μ,
        ts.accepted_steps, ts.rejected_steps, state.steps_eg,
        ts.used_extended_prec, trace,
    )
end
