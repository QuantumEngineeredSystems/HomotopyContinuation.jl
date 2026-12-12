function endgame_budget_failure(eg::EndgameTracker)::EndgameCode.T
    state = eg.state
    opts = eg.options
    state.in_endgame || return EndgameCode.TRACKING
    if state.steps_eg >= opts.max_endgame_steps
        return EndgameCode.TERMINATED_MAX_STEPS
    end
    eg_ext_steps = ext_steps(eg.tracker.state) - state.ext_steps_eg_start
    if eg_ext_steps >= opts.max_endgame_extended_steps
        return EndgameCode.TERMINATED_MAX_EXTENDED_STEPS
    end
    return EndgameCode.TRACKING
end

function step!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker
    opts = eg.options

    budget_code = endgame_budget_failure(eg)
    if budget_code != EndgameCode.TRACKING
        give_up!(eg, budget_code)
        return nothing
    end

    if state.in_singular_endgame
        singular_endgame_step!(eg)
        return nothing
    end

    # On a backward segment to t = 0, s′ = 0.0 targets the endpoint.
    seg = tracker.state.segment
    is_jump_to_zero = !seg.forward && seg.s′ == 0.0 && iszero(seg.target) &&
        real(seg.t) > 0.0 && iszero(imag(seg.t)) && seg.s > 0.0
    t_prev = seg.t
    is_jump_to_zero && copyto!(eg.alpha.previous, tracker.state.x)

    accepted = step!(tracker)

    if is_jump_to_zero && tracker.state.code == TrackerCode.SUCCESS &&
            !landed_on_path(eg, abs(t_prev))
        # The full step left the path, so the next one covers at most half the distance.
        code = restart!(
            tracker, eg.alpha.previous, t_prev, seg.target, 0.5 * abs(t_prev),
        )
        state.jump_to_zero_attempted = (state.jump_to_zero_attempted[2], true)
        code == TrackerCode.TRACKING || give_up!(eg, tracker_code_to_endgame_code(code))
        return nothing
    end

    if tracker.state.code != TrackerCode.TRACKING
        tracking_stopped!(eg)
        return nothing
    end

    seg_now = tracker.state.segment
    # The Cauchy/Puiseux valuation and singular endgame apply only on a positive real
    # ray targeting `t = 0`.
    iszero(seg_now.target) && iszero(imag(seg_now.t)) || return nothing
    t = real(seg_now.t)

    state.jump_to_zero_attempted = (state.jump_to_zero_attempted[2], is_jump_to_zero)

    if !(0.0 < t <= opts.endgame_start)
        return nothing
    end

    if !state.in_endgame
        state.in_endgame = true
        state.ext_steps_eg_start = ext_steps(tracker.state)
    end
    state.steps_eg += 1

    # Rejected steps keep the same predictor data and t-value, so the valuation is not updated.
    if !accepted
        # A valuation already certifying a singular endpoint switches to the singular
        # endgame rather than burning rejected steps near t = 0.
        if !opts.only_nonsingular && eg.val.samples >= 3 && check_finite!(eg)
            return nothing
        end
        return nothing
    end

    update!(eg.val, tracker.predictor, t)

    if !opts.only_nonsingular && eg.val.samples >= 2
        if check_finite!(eg)
            return nothing
        end
    end

    if opts.at_infinity_check && eg.val.samples >= 2
        if check_at_infinity!(eg)
            return nothing
        end
    end

    return nothing
end

track!(
    eg::EndgameTracker, x₀::AbstractVector{<:Number},
    interval::Pair{<:Number, <:Number} = 1.0 => 0.0,
)::EndgameCode.T = resume_track!(
    eg, x₀, ComplexF64(first(interval)), ComplexF64(last(interval)), NaN, NaN, false,
)

function resume_track!(
        eg::EndgameTracker,
        x₀::AbstractVector{<:Number},
        t₁::ComplexF64,
        t₀::ComplexF64,
        ω::Float64,
        μ::Float64,
        extended_precision::Bool,
    )::EndgameCode.T
    code = init!(eg, x₀, t₁, t₀, ω, μ, extended_precision)
    if code != EndgameCode.TRACKING
        return code
    end

    while eg.state.code == EndgameCode.TRACKING
        step!(eg)
    end

    return eg.state.code
end
