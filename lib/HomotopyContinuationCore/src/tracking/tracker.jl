"""
    TrackerCode.T

How [`track!`](@ref) on a [`Tracker`](@ref) stopped: `SUCCESS` when the
path reached `t₀`, `TRACKING` while it is under way, and a `TERMINATED_*` value
naming the reason of a failure.
"""
@enumx TrackerCode::Int8 begin
    TRACKING
    SUCCESS
    TERMINATED_MAX_STEPS
    TERMINATED_ACCURACY_LIMIT
    TERMINATED_INVALID_STARTVALUE
    TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
    TERMINATED_STEP_SIZE_TOO_SMALL
end

"""
    TrackerOptions(; options...)

Settings of the adaptive predictor-corrector path tracker, accepted by every
algorithm as `tracker_options`.

## Options

Step lengths are measured in the homotopy parameter `t`.

* `max_steps = 10_000`: steps, accepted and rejected, a single path may take
  before it is declared failed. At least `1`.
* `max_step_size = Inf`: cap on the step length. Positive.
* `max_initial_step_size = Inf`: cap on the length of the first step of a path.
  Positive.
* `min_step_size = 1e-48`: a step shorter than this declares the path failed.
  Non-negative.
* `extended_precision = true`: refine in double-double precision when double
  precision no longer resolves the path.
* `a = 0.125`: target accuracy of the Newton corrector, in `(0, 1)`; a smaller
  value corrects harder per step.
* `β_a = 1.0`, `β_ω = 3.0`, `β_τ = 0.4`: dimensionless safety factors trimming the
  step length proposed by, respectively, the corrector accuracy, the Newton
  contraction estimate `ω`, and the distance-to-singularity estimate `τ`. Smaller
  means shorter, safer steps. Positive.
* `strict_β_τ = 0.3`: the `β_τ` used near the target. Positive and at most
  `β_τ`.

An invalid value throws an `ArgumentError`. See [`FAST_TRACKER_OPTIONS`](@ref) and
[`CONSERVATIVE_TRACKER_OPTIONS`](@ref) for ready-made sets.
"""
struct TrackerOptions
    max_steps::Int
    max_step_size::Float64
    max_initial_step_size::Float64
    extended_precision::Bool
    min_step_size::Float64
    a::Float64
    β_a::Float64
    β_ω::Float64
    β_τ::Float64
    strict_β_τ::Float64
end

function TrackerOptions(;
        max_steps::Int = 10_000,
        max_step_size::Real = Inf,
        max_initial_step_size::Real = Inf,
        extended_precision::Bool = true,
        min_step_size::Real = 1.0e-48,
        a::Real = 0.125,
        β_a::Real = 1.0,
        β_ω::Real = 3.0,
        β_τ::Real = 0.4,
        strict_β_τ::Real = 0.3,
    )::TrackerOptions
    check_option(max_steps >= 1, :max_steps, max_steps, "at least 1")
    check_option(max_step_size > 0, :max_step_size, max_step_size, "positive")
    check_option(
        max_initial_step_size > 0, :max_initial_step_size, max_initial_step_size,
        "positive",
    )
    check_option(min_step_size >= 0, :min_step_size, min_step_size, "non-negative")
    check_option(0 < a < 1, :a, a, "in (0, 1)")
    check_option(β_a > 0, :β_a, β_a, "positive")
    check_option(β_ω > 0, :β_ω, β_ω, "positive")
    check_option(β_τ > 0, :β_τ, β_τ, "positive")
    check_option(0 < strict_β_τ <= β_τ, :strict_β_τ, strict_β_τ, "in (0, β_τ]")
    return TrackerOptions(
        max_steps, max_step_size, max_initial_step_size, extended_precision,
        min_step_size, a, β_a, β_ω, β_τ, strict_β_τ,
    )
end

Base.show(io::IO, o::TrackerOptions) = show_call(io, o, TrackerOptions())

# The presets keep strict_β_τ = min(0.75 β_τ, 0.4).

"""
    FAST_TRACKER_OPTIONS

[`TrackerOptions`](@ref) that take longer steps, `β_ω = 2`, `β_τ = 0.75` and
`strict_β_τ = 0.4`: faster, at a higher chance of path jumping.
"""
const FAST_TRACKER_OPTIONS = TrackerOptions(; β_ω = 2.0, β_τ = 0.75, strict_β_τ = 0.4)

"""
    CONSERVATIVE_TRACKER_OPTIONS

[`TrackerOptions`](@ref) that take shorter steps, `β_ω = 4`, `β_τ = 0.25` and
`strict_β_τ = 0.1875`: more robust against path jumping, at some speed.
"""
const CONSERVATIVE_TRACKER_OPTIONS =
    TrackerOptions(; β_ω = 4.0, β_τ = 0.25, strict_β_τ = 0.1875)

struct TrackerConstants
    tol_acc::Float64
    h_a_step::Float64
end

function TrackerConstants(opts::TrackerOptions)
    a = opts.a
    h_step = newton_convergence_h(opts.β_a * a)
    return TrackerConstants(a^3 * newton_convergence_h(a), sqrt(1 + 2 * h_step) - 1)
end

mutable struct TrackerState
    const x::FSVec{ComplexF64}
    const x̂::FSVec{ComplexF64}
    const x̄::FSVec{ComplexF64}
    segment::SegmentStepper
    Δs_prev::Float64
    accuracy::Float64
    ω::Float64
    ω_prev::Float64
    μ::Float64
    τ::Float64
    norm_Δx₀::Float64
    extended_prec::Bool
    used_extended_prec::Bool
    keep_extended_prec::Bool
    const norm::WeightedNorm
    const jacobian::Jacobian
    cond_J_ẋ::Float64
    code::TrackerCode.T
    accepted_steps::Int
    rejected_steps::Int
    ext_accepted_steps::Int
    ext_rejected_steps::Int
    last_steps_failed::Int
end

function TrackerState(m::Int, n::Int, segment::SegmentStepper)
    return TrackerState(
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        segment,
        0.0, eps(), 1.0, 1.0, eps(), Inf, NaN,
        false, false, false,
        WeightedNorm(n),
        Jacobian(MatrixWorkspace(m, n)),
        NaN,
        TrackerCode.TRACKING,
        0, 0, 0, 0, 0,
    )
end

"""
    Tracker(H; options = TrackerOptions())

Adaptive predictor-corrector tracker for the paths of the homotopy `H`, an
[`AbstractHomotopy`](@ref) or a parameter-free [`Homotopy`](@ref). It tracks
from `t₁` to `t₀` without an endgame, so it suits a path that stays regular up
to `t₀`; [`EndgameTracker`](@ref) adds the endgame for paths ending at `t = 0`.
`options` are the [`TrackerOptions`](@ref).

Track a path with [`track`](@ref) or [`track!`](@ref). A tracker owns mutable
buffers, so concurrent tasks each need their own.
"""
struct Tracker
    homotopy::HomotopyEvaluator
    predictor::Predictor
    corrector::NewtonCorrector
    state::TrackerState
    options::TrackerOptions
    constants::TrackerConstants
end

Tracker(H::HomotopyLike; options::TrackerOptions = TrackerOptions())::Tracker =
    Tracker(HomotopyEvaluator(as_homotopy(H)); options = options)

function Tracker(
        H::HomotopyEvaluator; options::TrackerOptions = TrackerOptions(),
    )::Tracker
    m, n = size(H)
    segment = SegmentStepper(complex(1.0), complex(0.0))
    return Tracker(
        H,
        Predictor(m, n),
        NewtonCorrector(options.a, n, m),
        TrackerState(m, n, segment),
        options,
        TrackerConstants(options),
    )
end

function update!(
        pred::Predictor,
        H::HomotopyEvaluator,
        x::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
    )::Nothing
    u = pred.u
    xtemp = pred.xtemp
    n = length(x)
    m_u = length(u)
    (
        length(xtemp) == n &&
            size(pred.tx3.data, 2) == n &&
            size(pred.tv2.data, 2) == n &&
            size(pred.prev_tx1.data, 2) == n
    ) || throw_linalg_dim_mismatch()

    x_mem = x.mem
    xtemp_mem = xtemp.mem
    u_mem = u.mem
    tx3_mem = pred.tx3.data.mem
    tv2_mem = pred.tv2.data.mem
    prev_mem = pred.prev_tx1.data.mem

    m = pred.winding_number

    if !isnan(pred.t)
        @inbounds for i in 1:n
            p_base = 2 * (i - 1)
            t_base = 4 * (i - 1)
            prev_mem[p_base + 1] = tx3_mem[t_base + 1]
            prev_mem[p_base + 2] = tx3_mem[t_base + 2]
        end
        pred.prev_t = pred.t
    end
    pred.t = t

    @inbounds for i in 1:n
        tx3_mem[4 * i - 3] = x_mem[i]
    end
    n0 = norm(x)

    taylor!(u, Val(1), H, x, t)
    @inbounds @simd for i in 1:m_u
        u_mem[i] = -u_mem[i]
    end
    LA.ldiv!(xtemp, J, u)
    δ, n1 = refinement_step_with_norm!(xtemp, J.workspace, u, norm)
    pred.cond_H_x = δ / eps()
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, InfNorm(), 1.0e-10, 5)
        n1 = norm(xtemp)
    end
    @inbounds for i in 1:n
        tx3_mem[4 * i - 2] = xtemp_mem[i]
    end

    if m > 1
        pred.tx_norm = (n0, n1, 0.0, 0.0)
        pred.method = PredictionMethod.HERMITE
        τ = n0 / max(n1, 1.0e-30)
        pred.trust_region = isfinite(τ) && τ > 0 ? τ : 1.0
        if isnan(pred.local_error)
            # Hermite-mode bootstrap: seed the initial local-error estimate from
            # the first-derivative scale rather than the Padé trust-region formula.
            pred.local_error = (n1 / max(n0, 1.0e-30))^3
        end
        return nothing
    end

    pred.method = PredictionMethod.PADE21

    @inbounds for i in 1:n
        v_base = 3 * (i - 1)
        t_base = 4 * (i - 1)
        tv2_mem[v_base + 1] = tx3_mem[t_base + 1]
        tv2_mem[v_base + 2] = tx3_mem[t_base + 2]
        tv2_mem[v_base + 3] = zero(ComplexF64)
    end
    taylor!(u, Val(2), H, pred.tv2, t)
    @inbounds @simd for i in 1:m_u
        u_mem[i] = -u_mem[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-10, 4)
    end
    # tx3 already has [x0, x1, ?, ?]; store x2 in row 3 and zero row 4 for Val(3).
    @inbounds for i in 1:n
        t_base = 4 * (i - 1)
        tx3_mem[t_base + 3] = xtemp_mem[i]
        tx3_mem[t_base + 4] = zero(ComplexF64)
    end
    n2 = norm(xtemp)

    taylor!(u, Val(3), H, pred.tx3, t)
    @inbounds @simd for i in 1:m_u
        u_mem[i] = -u_mem[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-4
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-4, 3)
    end
    @inbounds for i in 1:n
        tx3_mem[4 * i] = xtemp_mem[i]
    end
    n3 = norm(xtemp)

    pred.tx_norm = (n0, n1, n2, n3)

    compute_trust_region!(pred)
    return nothing
end

function use_extended_precision!(tracker::Tracker)::Float64
    state = tracker.state
    opts = tracker.options
    opts.extended_precision || return state.μ
    state.extended_prec && return state.μ

    state.extended_prec = true
    state.used_extended_prec = true

    μ = state.μ
    for _ in 1:2
        μ̄ = extended_prec_refinement_step!(
            state.x̄, tracker.corrector, tracker.homotopy, state.x,
            state.segment.t, state.jacobian, state.norm, false,
        )
        if isfinite(μ̄) && isfinite(InfNorm()(state.x̄))
            copyto!(state.x, state.x̄)
            μ = μ̄
        else
            break
        end
    end
    state.μ = max(μ, eps())
    return state.μ
end

function update_precision!(tracker::Tracker, μ_low::Float64)::Bool
    state = tracker.state
    opts = tracker.options
    opts.extended_precision || return false

    a = opts.a
    if state.extended_prec && !state.keep_extended_prec && isfinite(μ_low) && μ_low > state.μ
        if μ_low * state.ω < a^7 * newton_convergence_h(a)
            state.extended_prec = false
            state.μ = μ_low
        end
    elseif state.μ * state.ω > a^5 * newton_convergence_h(a)
        use_extended_precision!(tracker)
    end

    return state.extended_prec
end

# Newton at `t` on `x`, which `μ` bounds the error of, keeping each step that lowers
# that bound; returns the bound.
function refine!(
        tracker::Tracker, x::FSVec{ComplexF64}, t::ComplexF64, μ::Float64,
        min_tol::Float64, nsteps::Int,
    )::Float64
    state = tracker.state
    tracker.options.extended_precision || return μ
    state.used_extended_prec = true

    μ̄ = extended_prec_refinement_step!(
        state.x̄, tracker.corrector, tracker.homotopy, x, t, state.jacobian, state.norm,
        false,
    )
    if μ̄ < μ && isfinite(InfNorm()(state.x̄))
        copyto!(x, state.x̄)
        μ = μ̄
    end

    k = 1
    while μ > min_tol && k <= nsteps
        μ̄ = extended_prec_refinement_step!(
            state.x̄, tracker.corrector, tracker.homotopy, x, t, state.jacobian,
            state.norm, true,
        )
        (μ̄ < μ && isfinite(InfNorm()(state.x̄))) || break
        copyto!(x, state.x̄)
        μ = μ̄
        k += 1
    end

    return μ
end

"""
    step!(tracker::Tracker, skip_done_predictor::Bool = false) -> Bool
    step!(eg::EndgameTracker)

Advance `tracker` (or `eg`) by a single adaptive predictor-corrector step along the
active path segment.
"""
function step!(tracker::Tracker, skip_done_predictor::Bool = false)::Bool
    state = tracker.state
    pred = tracker.predictor
    H = tracker.homotopy
    opts = tracker.options
    consts = tracker.constants

    predict!(state.x̂, pred, state.segment.Δt)
    update!(state.norm, state.x̂)

    result = newton!(
        state.x̄, tracker.corrector, H, state.x̂, state.segment.t′,
        state.jacobian, state.norm,
        state.ω, state.μ, state.accepted_steps == 0, state.extended_prec,
    )

    accepted = result.return_code == CorrectorCode.NEWT_CONVERGED

    if accepted
        state.Δs_prev = abs(state.segment.Δs)
        step_success!(state.segment)

        copyto!(state.x, state.x̄)
        state.accuracy = result.accuracy
        state.μ = max(result.accuracy, eps())
        state.ω_prev = state.ω
        state.ω = max(result.ω, 0.5 * state.ω, 0.1)
        update_precision!(tracker, result.μ_low)
        state.cond_J_ẋ = pred.cond_H_x

        if is_done(state.segment) && opts.extended_precision && state.accuracy > 1.0e-14
            state.accuracy = refine!(
                tracker, state.x, state.segment.t, state.accuracy, 1.0e-14, 3,
            )
            state.μ = max(state.accuracy, eps())
        end

        if !(skip_done_predictor && is_done(state.segment))
            compute_local_error!(pred, state.x̂, state.x, state.norm, state.Δs_prev)

            update!(pred, H, state.x, state.segment.t, state.jacobian, state.norm)
            state.τ = pred.trust_region
        end

        state.accepted_steps += 1
        state.ext_accepted_steps += Int(state.extended_prec)
        state.last_steps_failed = 0
    else
        state.rejected_steps += 1
        state.ext_rejected_steps += Int(state.extended_prec)
        state.last_steps_failed += 1
        # `iters > 1`: the correction stopped contracting, so it is precision-limited and a
        # smaller step will not help.
        if state.last_steps_failed >= 3 && !state.extended_prec &&
                result.return_code == CorrectorCode.NEWT_TERMINATED && result.iters > 1
            use_extended_precision!(tracker)
        end
    end

    state.norm_Δx₀ = result.norm_Δx₀
    update_stepsize!(state, result, pred, opts, consts)
    check_terminated!(state, opts, consts)

    return accepted
end

function start_jacobian_corank(A::FSMat{ComplexF64})::Int
    M = Matrix{ComplexF64}(A)
    all(isfinite, M) || return 0
    return size(M, 2) - LA.rank(M; rtol = 1.0e-14)
end

function init!(
        tracker::Tracker,
        x₀::AbstractVector{<:Number},
        t₁::ComplexF64 = complex(1.0),
        t₀::ComplexF64 = complex(0.0),
        ω::Float64 = NaN,
        μ::Float64 = NaN,
        extended_precision::Bool = false,
        max_initial_step_size::Float64 = Inf,
        keep_steps::Bool = false,
    )::TrackerCode.T
    state = tracker.state
    pred = tracker.predictor
    opts = tracker.options

    reinit!(state.segment, t₁, t₀)
    copyto!(state.x, x₀)
    state.Δs_prev = 0.0
    state.accuracy = NaN
    state.ω = 1.0
    state.ω_prev = 1.0
    state.μ = eps()
    state.τ = Inf
    state.norm_Δx₀ = NaN
    state.extended_prec = extended_precision
    state.used_extended_prec = extended_precision
    state.keep_extended_prec = false
    state.cond_J_ẋ = NaN
    state.code = TrackerCode.TRACKING
    if !keep_steps
        state.accepted_steps = 0
        state.rejected_steps = 0
        state.ext_accepted_steps = 0
        state.ext_rejected_steps = 0
    end
    state.last_steps_failed = 0

    reset_history!(pred)

    init!(state.norm, state.x)
    init!(state.jacobian)

    # Either value alone may be given, so that a caller preserves a toric-phase μ while
    # ω is still derived at the handoff.
    if isnan(ω) || isnan(μ)
        valid, ω_init, μ_init = start_newton!(tracker, t₁)

        if !valid
            evaluate_and_jacobian!(
                tracker.corrector.r, state.jacobian.workspace.A,
                tracker.homotopy, state.x, t₁,
            )
            corank = start_jacobian_corank(state.jacobian.workspace.A)
            state.code = if corank > 0
                TrackerCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
            else
                TrackerCode.TERMINATED_INVALID_STARTVALUE
            end
            return state.code
        end

        copyto!(state.x, state.x̄)
        state.ω = isnan(ω) ? ω_init : ω
        state.ω_prev = state.ω
        state.μ = max(isnan(μ) ? μ_init : μ, eps())
        state.accuracy = state.μ
    else
        state.ω = ω
        state.ω_prev = ω
        state.μ = max(μ, eps())
        state.accuracy = max(μ, eps())
    end

    return start_segment!(tracker, t₁, max_initial_step_size)
end

# Newton's contraction ω and accuracy μ at the tracker's point at `t₁`, in extended
# precision if double precision cannot start there.
function start_newton!(tracker::Tracker, t₁::ComplexF64)::Tuple{Bool, Float64, Float64}
    state = tracker.state
    use_ext = state.extended_prec && tracker.options.extended_precision
    valid, ω, μ = init_newton!(
        state.x̄, tracker.corrector, tracker.homotopy, state.x, t₁,
        state.jacobian, state.norm, use_ext,
    )
    if !valid && !use_ext && tracker.options.extended_precision
        valid, ω, μ = init_newton!(
            state.x̄, tracker.corrector, tracker.homotopy, state.x, t₁,
            state.jacobian, state.norm, true,
        )
        state.extended_prec = valid
        state.used_extended_prec |= valid
    end
    return (valid, ω, μ)
end

# Expands the predictor at the tracker's point at `t₁` and proposes the first step.
function start_segment!(
        tracker::Tracker, t₁::ComplexF64, max_initial_step_size::Float64,
    )::TrackerCode.T
    state = tracker.state
    pred = tracker.predictor
    linearize!(tracker.corrector, tracker.homotopy, state.x, t₁, state.jacobian, false)
    update!(pred, tracker.homotopy, state.x, t₁, state.jacobian, state.norm)
    state.τ = pred.trust_region
    state.cond_J_ẋ = pred.cond_H_x

    Δs = compute_initial_stepsize(state, pred, tracker.options, tracker.constants)
    Δs = min(Δs, max_initial_step_size)
    propose_step!(state.segment, Δs)

    return state.code
end

# Starts the tracker again at `x`, a point it accepted at `t₁`, as `init!` starts a path
# but keeping its step counts and precision, with a first step of at most
# `max_initial_step_size`. The step-size and predictor history describe the steps after
# `x`, so they are estimated afresh. Where Newton cannot start from `x`, the path is at
# the limit of the precision.
function restart!(
        tracker::Tracker, x::FSVec{ComplexF64}, t₁::ComplexF64, t₀::ComplexF64,
        max_initial_step_size::Float64,
    )::TrackerCode.T
    state = tracker.state
    reinit!(state.segment, t₁, t₀)
    copyto!(state.x, x)
    state.Δs_prev = 0.0
    state.norm_Δx₀ = NaN
    state.code = TrackerCode.TRACKING
    state.last_steps_failed = 0
    reset_history!(tracker.predictor)
    init!(state.norm, state.x)
    valid, ω, μ = start_newton!(tracker, t₁)
    if !valid
        state.accuracy = NaN
        state.ω = 1.0
        state.ω_prev = 1.0
        state.μ = eps()
        state.τ = Inf
        state.cond_J_ẋ = NaN
        state.code = TrackerCode.TERMINATED_ACCURACY_LIMIT
        return state.code
    end
    copyto!(state.x, state.x̄)
    state.ω = ω
    state.ω_prev = ω
    state.μ = max(μ, eps())
    state.accuracy = state.μ
    return start_segment!(tracker, t₁, max_initial_step_size)
end

"""
    track!(tracker::Tracker, x₀, t₁ => t₀ = 1.0 => 0.0) -> TrackerCode.T
    track!(tracker::EndgameTracker, x₀, t₁ => t₀ = 1.0 => 0.0) -> EndgameCode.T

Track the path of the tracker's homotopy that starts at `x₀` for `t = t₁` until
`t₀` or until it fails, leaving the endpoint and its diagnostics in `tracker`,
and return how it stopped. `TrackerCode.SUCCESS` or
`EndgameCode.SUCCESS` means the path reached its target. [`track`](@ref) reads
the outcome into a [`PathResult`](@ref).
"""
track!(
    tracker::Tracker, x₀::AbstractVector{<:Number},
    interval::Pair{<:Number, <:Number} = 1.0 => 0.0,
)::TrackerCode.T = resume_track!(
    tracker, x₀, ComplexF64(first(interval)), ComplexF64(last(interval)), NaN, NaN, false,
)

# Starts from the step-size state `ω`, `μ`, `extended_precision` of a previous
# path, as the monodromy loop does across its segments; `NaN` estimates it anew.
"""
    resume_track!(tracker::Tracker, x₀, t₁, t₀, ω, μ, extended_precision) -> TrackerCode.T

Track from `x₀` along `t₁ => t₀` seeded with step-size state `(ω, μ, extended_precision)`
from a prior segment (`NaN` estimates `ω` or `μ` anew).
"""
function resume_track!(
        tracker::Tracker,
        x₀::AbstractVector{<:Number},
        t₁::ComplexF64,
        t₀::ComplexF64,
        ω::Float64,
        μ::Float64,
        extended_precision::Bool,
    )::TrackerCode.T
    code = init!(tracker, x₀, t₁, t₀, ω, μ, extended_precision)
    if code != TrackerCode.TRACKING
        return code
    end

    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker, true)
    end

    return tracker.state.code
end
