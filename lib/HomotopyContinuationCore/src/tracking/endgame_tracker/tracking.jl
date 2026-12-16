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
    ts = tracker.state
    seg = ts.segment
    is_jump_to_zero = !seg.forward && seg.s′ == 0.0 && iszero(seg.target) &&
        real(seg.t) > 0.0 && iszero(imag(seg.t)) && seg.s > 0.0
    if is_jump_to_zero && seg.s > state.max_jump_to_zero_t
        target_step = seg.s - state.max_jump_to_zero_t
        Δs_trim = target_step >= 0.1 * seg.s ? min(0.5 * seg.s, target_step) : 0.5 * seg.s
        propose_step!(seg, Δs_trim)
        is_jump_to_zero = false
    end
    t_prev = seg.t
    seg_target = seg.target
    prev_acc = ts.accuracy
    prev_ω = ts.ω
    prev_ω_prev = ts.ω_prev
    prev_μ = ts.μ
    prev_τ = ts.τ
    prev_ext = ts.extended_prec
    prev_used_ext = ts.used_extended_prec
    prev_full_ext = tracker.corrector.full_extended_precision
    prev_cond = ts.cond_J_ẋ
    is_jump_to_zero && copyto!(eg.alpha.previous, ts.x)

    accepted = step!(tracker, true)

    if is_jump_to_zero && ts.code == TrackerCode.SUCCESS
        landed, cluster_reject = landed_on_path(eg, abs(t_prev))
        if !landed
            # The full step left the path, so rewind to the already-expanded accepted point
            # at `t_prev` (`step!(tracker, true)` left `tracker.predictor` at `t_prev` intact)
            # and cover at most half the distance. If the predictor was still in Hermite mode
            # from a singular-endgame exit, `restart!` re-expands Padé at `t_prev`.
            pred = tracker.predictor
            if pred.method == PredictionMethod.HERMITE
                code = restart!(
                    tracker, eg.alpha.previous, t_prev, seg_target, 0.5 * abs(t_prev),
                )
                if !cluster_reject
                    state.jump_to_zero_attempted = (state.jump_to_zero_attempted[2], true)
                end
                code == TrackerCode.TRACKING || give_up!(eg, tracker_code_to_endgame_code(code))
                return nothing
            end
            reinit!(ts.segment, t_prev, seg_target)
            copyto!(ts.x, eg.alpha.previous)
            ts.Δs_prev = 0.0
            ts.accuracy = prev_acc
            ts.ω = prev_ω
            ts.ω_prev = prev_ω_prev
            ts.μ = prev_μ
            ts.τ = prev_τ
            ts.norm_Δx₀ = NaN
            ts.extended_prec = prev_ext
            ts.used_extended_prec = prev_used_ext
            tracker.corrector.full_extended_precision = prev_full_ext
            ts.cond_J_ẋ = prev_cond
            ts.code = TrackerCode.TRACKING
            ts.last_steps_failed = 0
            ts.stall_steps = 0
            ts.stall_dist = Inf
            ts.endpoint_refined_steps = 0
            ts.endpoint_refined_stalled = false
            pred.prev_t = complex(NaN)
            init!(ts.norm, ts.x)
            Δs = min(
                compute_initial_stepsize(ts, pred, tracker.options, tracker.constants),
                0.5 * abs(t_prev),
            )
            propose_step!(ts.segment, Δs)
            check_terminated!(ts, tracker.options, tracker.constants)
            if !cluster_reject
                state.jump_to_zero_attempted = (state.jump_to_zero_attempted[2], true)
            end
            ts.code == TrackerCode.TRACKING || give_up!(eg, tracker_code_to_endgame_code(ts.code))
            return nothing
        end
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
        if !opts.only_nonsingular && eg.val.samples >= 3 && check_finite!(eg, false)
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

track_seed(
    eg::EndgameTracker;
    ω::Real = eg.tracker.state.ω,
    μ::Real = eg.tracker.state.μ,
    extended_precision::Bool = eg.tracker.state.extended_prec,
    max_initial_step_size::Real = Inf,
    keep_steps::Bool = false,
)::TrackSeed = TrackSeed(
    Float64(ω), Float64(μ), extended_precision, Float64(max_initial_step_size), keep_steps,
)

solution(eg::EndgameTracker)::FSVec{ComplexF64} =
    eg.state.code == EndgameCode.SUCCESS ? eg.state.solution : eg.tracker.state.x
accuracy(eg::EndgameTracker)::Float64 =
    isnan(eg.state.accuracy) ? eg.tracker.state.accuracy : eg.state.accuracy
is_singular(eg::EndgameTracker)::Bool =
    eg.state.code == EndgameCode.SUCCESS && eg.state.singular
accepted_steps(eg::EndgameTracker)::Int = accepted_steps(eg.tracker)
rejected_steps(eg::EndgameTracker)::Int = rejected_steps(eg.tracker)
LA.cond(eg::EndgameTracker)::Float64 = eg.state.cond

function residual(eg::EndgameTracker)::Float64
    tr = eg.tracker
    return eg.state.code == EndgameCode.SUCCESS ?
        homotopy_residual!(tr.corrector.r, tr.homotopy, eg.state.solution, complex(0.0)) :
        homotopy_residual!(tr.corrector.r, tr.homotopy, tr.state.x, tr.state.segment.t)
end

"""
    endgame_steps(eg::EndgameTracker) -> Int

Number of steps `eg` took inside its endgame during the last tracked path.
"""
endgame_steps(eg::EndgameTracker)::Int = eg.state.steps_eg

"""
    used_extended_precision(eg::EndgameTracker) -> Bool

Return `true` when `eg` used double-double precision during the last tracked path.
"""
used_extended_precision(eg::EndgameTracker)::Bool = eg.tracker.state.used_extended_prec

track!(
    eg::EndgameTracker, x₀::AbstractVector{<:Number},
    interval::Pair{<:Number, <:Number} = 1.0 => 0.0,
)::EndgameCode.T = track!(eg, x₀, interval, TrackSeed())

function track!(
        eg::EndgameTracker,
        x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number},
        seed::TrackSeed,
    )::EndgameCode.T
    t₁ = ComplexF64(first(interval))
    t₀ = ComplexF64(last(interval))
    if iszero(eg.options.endgame_start)
        track!(eg.tracker, x₀, t₁ => t₀, seed)
        return finish_regular_endpoint!(eg, t₀)
    end
    code = init!(
        eg, x₀, t₁, t₀, seed.ω, seed.μ, seed.extended_precision,
        seed.max_initial_step_size, seed.keep_steps,
    )
    if code != EndgameCode.TRACKING
        return code
    end

    while eg.state.code == EndgameCode.TRACKING
        step!(eg)
    end

    return eg.state.code
end
