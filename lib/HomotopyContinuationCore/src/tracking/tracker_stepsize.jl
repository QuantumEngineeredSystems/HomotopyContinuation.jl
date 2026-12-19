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

trust_region_step(state::TrackerState, opts::TrackerOptions)::Float64 =
    trust_region_step(
    state.τ, dist_to_target(state.segment), opts.β_τ, opts.strict_β_τ, opts.max_step_size,
)

function update_stepsize!(
        state::TrackerState,
        result::NewtonCorrectorResult,
        pred::Predictor,
        opts::TrackerOptions,
        consts::TrackerConstants,
    )::Nothing
    Δs = if result.return_code == CorrectorCode.NEWT_CONVERGED
        accepted_step_size(
            state.ω, state.ω_prev, pred.local_error, pred.order,
            trust_region_step(state, opts), state.Δs_prev, state.last_steps_failed > 0,
            consts.h_a_step, opts.β_ω,
        )
    else
        singular = result.return_code == CorrectorCode.NEWT_SINGULARITY ||
            isnan(result.accuracy)
        rejected_step_size(
            abs(state.segment.Δs), result.θ, result.iters, singular, pred.order,
            opts.a, opts.β_a,
        )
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
        state::TrackerState,
        opts::TrackerOptions,
        consts::TrackerConstants,
        stalled::Bool = false,
    )::Nothing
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
