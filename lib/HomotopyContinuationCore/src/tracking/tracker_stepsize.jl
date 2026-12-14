@inline function newton_convergence_h(a::Float64)::Float64
    return 2a * (sqrt(4a^2 + 1) - 2a)
end

function compute_initial_stepsize(
        state::TrackerState, pred::Predictor, opts::TrackerOptions,
        consts::TrackerConstants,
    )::Float64
    p = pred.order
    ω = state.ω
    e = pred.local_error
    τ = pred.trust_region

    # Fallback for infinite/NaN local error: use a conservative estimate
    if !isfinite(e) || e <= 0
        e = 1.0e5
    end
    Δs₁ = isfinite(ω) ? nthroot(consts.h_a_step / (ω * e), p) / opts.β_ω : Inf
    Δs₂ = opts.β_τ * τ

    Δs = nanmin(Δs₁, Δs₂)
    Δs = min(Δs, opts.max_step_size, opts.max_initial_step_size)
    return max(Δs, opts.min_step_size)
end

function trust_region_step(state::TrackerState, opts::TrackerOptions)::Float64
    τ = state.τ
    β_τ = dist_to_target(state.segment) < opts.β_τ * τ ? opts.strict_β_τ : opts.β_τ
    return nanmin(β_τ * τ, opts.max_step_size)
end

function update_stepsize!(
        state::TrackerState,
        result::NewtonCorrectorResult,
        pred::Predictor,
        opts::TrackerOptions,
        consts::TrackerConstants,
    )::Nothing
    p = pred.order

    if result.return_code == CorrectorCode.NEWT_CONVERGED
        ω = clamp(state.ω + 2 * (state.ω - state.ω_prev), state.ω, 8 * state.ω)
        e = pred.local_error

        if isfinite(e) && e > 0 && isfinite(ω)
            Δs₁ = nthroot(consts.h_a_step / (ω * e), p) / opts.β_ω
        else
            Δs₁ = Inf
        end

        Δs = nanmin(Δs₁, trust_region_step(state, opts))

        if state.Δs_prev > 0
            Δs = min(Δs, 10 * state.Δs_prev)
        end

        if state.last_steps_failed > 0
            Δs = min(Δs, state.Δs_prev)
        end
    else
        j = result.iters - 2
        Θ_j = j > 0 ? nthroot(result.θ, 1 << j) : result.θ
        h_Θ_j = newton_convergence_h(Θ_j)
        h_half_a = newton_convergence_h(0.5 * opts.β_a * opts.a)

        if !isfinite(h_Θ_j) ||
                result.return_code == CorrectorCode.NEWT_SINGULARITY ||
                isnan(result.accuracy) ||
                result.iters <= 1 ||
                h_Θ_j < h_half_a
            Δs = 0.25 * abs(state.segment.Δs)
        else
            Δs = nthroot(
                (sqrt(1 + 2 * h_half_a) - 1) / (sqrt(1 + 2 * h_Θ_j) - 1), p,
            ) * abs(state.segment.Δs)
        end
    end

    propose_step!(state.segment, Δs)
    return nothing
end

# Detect a path stuck in extended precision near a numerically singular point, where
# steps are accepted but so small that relative progress toward the target stalls.
function update_stall!(state::TrackerState, opts::TrackerOptions)::Bool
    m = opts.extended_precision_stall_steps
    if m == 0 || !state.extended_prec
        state.stall_steps = 0
        return false
    end
    state.last_steps_failed > 0 && return false
    dist = dist_to_target(state.segment)
    if state.stall_steps == 0
        # Capture the distance before this accepted step so progress is measured over
        # `m` full steps (including `m == 1`).
        state.stall_dist = dist + state.Δs_prev
    end
    state.stall_steps += 1
    if state.stall_steps < m
        return false
    end
    state.stall_steps = 0
    state.stall_dist > 0.0 || return false
    progress = (state.stall_dist - dist) / state.stall_dist
    return !(progress >= opts.extended_precision_stall_progress)
end

function check_terminated!(
        state::TrackerState, opts::TrackerOptions, consts::TrackerConstants,
    )::Nothing
    stalled = update_stall!(state, opts)
    if is_done(state.segment)
        state.code = TrackerCode.SUCCESS
    elseif state.accepted_steps + state.rejected_steps >= opts.max_steps
        state.code = TrackerCode.TERMINATED_MAX_STEPS
    else
        # Only terminate on accuracy if in extended precision or extended precision disabled.
        tol_acc = if state.extended_prec || !opts.extended_precision
            consts.tol_acc
        else
            Inf  # Can still switch to extended precision
        end
        if state.ω * state.μ > tol_acc
            state.code = TrackerCode.TERMINATED_ACCURACY_LIMIT
        elseif !(abs(state.segment.Δs) >= opts.min_step_size) ||
                fast_abs(state.segment.t′ - state.segment.t) <=
                2eps(fast_abs(state.segment.t)) ||
                stalled
            state.code = TrackerCode.TERMINATED_STEP_SIZE_TOO_SMALL
        end
    end
    return nothing
end

ext_steps(state::TrackerState)::Int = state.ext_accepted_steps + state.ext_rejected_steps

# Keeps x, accuracy, ω, norm, Jacobian and step counters so that the endgame can
# continue tracking.
function resume_from!(tracker::Tracker, t₁::ComplexF64, t₀::ComplexF64)::TrackerCode.T
    state = tracker.state
    reinit!(state.segment, t₁, t₀)
    state.code = TrackerCode.TRACKING
    state.Δs_prev = 0.0
    state.stall_steps = 0
    state.stall_dist = Inf

    Δs = compute_initial_stepsize(state, tracker.predictor, tracker.options, tracker.constants)
    propose_step!(state.segment, Δs)

    return state.code
end

resume_from!(tracker::Tracker, t₀::ComplexF64)::TrackerCode.T =
    resume_from!(tracker, tracker.state.segment.t, t₀)
