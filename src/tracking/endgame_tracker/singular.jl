function add_sample!(eg::EndgameTracker, idx::Int)::Nothing
    state = eg.state
    tracker = eg.tracker
    m = state.winding_number
    t = real(tracker.state.segment.t)
    s = nthroot(t, m)
    μ_s = m > 1 ? m * s^(m - 1) : 1.0
    n = length(state.solution)

    if idx >= 3
        state.samples[1], state.samples[2], state.samples[3] =
            state.samples[2], state.samples[3], state.samples[1]
        state.sample_times[1] = state.sample_times[2]
        state.sample_times[2] = state.sample_times[3]
        state.sample_conds[1] = state.sample_conds[2]
        state.sample_conds[2] = state.sample_conds[3]
    end
    slot = min(idx + 1, 3)

    @inbounds for i in 1:n
        state.samples[slot].data[1, i] = tracker.state.x[i]
        state.samples[slot].data[2, i] = μ_s * tracker.predictor.tx3.data[2, i]
    end
    state.sample_times[slot] = s
    state.sample_conds[slot] = scaled_cond(tracker.state.jacobian.workspace, state.col_scaling)
    return nothing
end

function predict_endpoint!(eg::EndgameTracker)::Float64
    state = eg.state
    state.singular_steps >= 2 || return Inf

    if state.singular_steps == 2
        cubic_hermite!(
            state.prediction,
            state.samples[1], state.sample_times[1], 1.0,
            state.samples[2], state.sample_times[2], 1.0,
            0.0,
        )
    end

    copyto!(state.prev_prediction, state.prediction)

    cubic_hermite!(
        state.prediction,
        state.samples[2], state.sample_times[2], 1.0,
        state.samples[3], state.sample_times[3], 1.0,
        0.0,
    )

    # Accuracy estimate (MSW92 eq. 7)
    p = state.sample_times[3] / state.sample_times[2]
    diff = InfNorm()(state.prediction, state.prev_prediction)
    norm_pred = InfNorm()(state.prediction)
    acc = diff / abs(p^4 - 1.0)
    if norm_pred > 1.0e-8
        acc /= norm_pred
    end
    return acc
end

function clamp_singular_solution!(eg::EndgameTracker)::Float64
    state = eg.state
    val = eg.val
    m = state.winding_number
    n = length(state.solution)
    zero_cond = 1.0 / (m + 1)
    clamped = 0.0
    @inbounds for i in 1:n
        if val.val_x[i] >= zero_cond
            clamped = max(clamped, fast_abs(state.solution[i]))
            state.solution[i] = zero(ComplexF64)
        end
    end
    # Error of the clamped vector, bounded by the prediction error plus the
    # displacement clamping introduced. Relative, as `state.accuracy` is.
    norm_sol = InfNorm()(state.solution)
    return state.accuracy + (norm_sol > 1.0e-8 ? clamped / norm_sol : clamped)
end

function accept_singular_from_workspace!(eg::EndgameTracker, strict::Bool)::Bool
    state = eg.state
    opts = eg.options
    ws = eg.tracker.state.jacobian.workspace
    m = state.winding_number
    n = length(state.solution)

    state.accuracy < opts.singular_max_accuracy || return false

    κ_0 = scaled_cond(ws, state.col_scaling)
    J0_norm = inf_norm_matrix(ws.A, unit_weight)
    κ_end = max(κ_0, inv(J0_norm))
    isnan(κ_end) && return false

    if strict
        κ_sample = state.sample_conds[min(state.singular_steps + 1, 3)]
        ok = (m > 1 && κ_sample > opts.min_cond && κ_end > κ_sample) ||
            (m == 1 && κ_0 > 1.0e12) ||
            (n == 1 && inv(J0_norm) < opts.min_cond)
        ok || return false
    end

    state.cond = κ_end
    state.code = EndgameCode.SUCCESS
    # A prediction accepted when the endgame gave up is unverified.
    if m > 1 || !strict
        state.singular = true
    else
        refine_prediction!(eg)
        evaluate_and_jacobian!(
            eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
            state.solution, complex(0.0),
        )
        updated!(ws)
        state.cond = max(
            scaled_cond(ws, state.col_scaling), inv(inf_norm_matrix(ws.A, unit_weight)),
        )
        classify_endpoint!(eg, ws)
    end
    return true
end

function try_accept_singular!(eg::EndgameTracker, strict::Bool)::Bool
    state = eg.state
    opts = eg.options
    state.accuracy < opts.singular_max_accuracy || return false
    res = verify_endpoint_residual!(eg)
    (isfinite(res) && res <= opts.max_residual) || return false
    return accept_singular_from_workspace!(eg, strict)
end

function predict_and_finalize!(eg::EndgameTracker)::Nothing
    state = eg.state
    opts = eg.options

    acc_clamped = clamp_singular_solution!(eg)
    if state.accuracy < opts.singular_max_accuracy
        res = verify_endpoint_residual!(eg)
        if isfinite(res) && res <= opts.max_residual
            accept_singular_from_workspace!(eg, true) && return nothing
            latch_best_singular!(state, opts, acc_clamped)
        end
    end
    switch_to_regular!(eg)
    return nothing
end

function give_up!(eg::EndgameTracker, failure_code::EndgameCode.T)::Nothing
    state = eg.state
    opts = eg.options
    ts = eg.tracker.state
    ws_clobbered = false

    if state.in_singular_endgame && state.singular_steps >= 2
        clamp_singular_solution!(eg)
        if state.accuracy < opts.singular_max_accuracy
            try_accept_singular!(eg, false) && return nothing
            ws_clobbered = true
        end
    end

    if state.best_singular_accuracy < opts.singular_max_accuracy
        prev_winding = state.winding_number
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        try_accept_singular!(eg, false) && return nothing
        state.winding_number = prev_winding
        ws_clobbered = true
    end

    # A standing at-infinity candidate is what stopped a path out of steps; without this the
    # same divergent path is at-infinity on one seed and out-of-steps on another.
    if opts.at_infinity_check && eg.val.samples >= 2
        if ws_clobbered
            ws = ts.jacobian.workspace
            evaluate_and_jacobian!(
                eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
                ts.x, ts.segment.t,
            )
            updated!(ws)
        end
        check_at_infinity!(eg, true) && return nothing
    end

    copyto!(state.solution, ts.x)
    state.accuracy = ts.accuracy
    state.cond = ts.cond_J_ẋ
    state.singular = false
    state.code = failure_code
    return nothing
end

function singular_endgame_step!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker
    opts = eg.options
    λ = opts.λ
    t_current = real(tracker.state.segment.t)
    t_new = λ * t_current

    resume_from!(tracker, complex(t_current), complex(t_new))

    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker)
        state.steps_eg += 1
        budget_code = endgame_budget_failure(eg)
        if budget_code != EndgameCode.TRACKING
            give_up!(eg, budget_code)
            return nothing
        end
    end

    if tracker.state.code != TrackerCode.SUCCESS
        give_up!(eg, tracker_code_to_endgame_code(tracker.state.code))
        return nothing
    end

    update!(eg.val, tracker.predictor, t_new)

    n = length(state.solution)
    m̂, m̂_err = estimate_winding_number(eg.val, n, opts.max_winding_number)
    if m̂_err > 0.1 || m̂ != state.winding_number
        if state.singular_steps >= 2 &&
                state.accuracy < min(opts.singular_max_accuracy, state.best_singular_accuracy)
            res = verify_endpoint_residual!(eg)
            if isfinite(res) && res <= opts.max_residual
                latch_best_singular!(state, opts, state.accuracy)
            end
        end
        switch_to_regular!(eg)
        return nothing
    end

    # Offset by 1: slot 1 holds the initial sample from switch_to_singular!
    add_sample!(eg, state.singular_steps + 1)
    state.singular_steps += 1

    if state.singular_steps < 2
        return nothing
    end

    acc = predict_endpoint!(eg)

    if state.singular_steps == 2
        # Convergence acceptance happens in predict_and_finalize!, not here.
        state.accuracy = acc
        copyto!(state.solution, state.prediction)
        return nothing
    end

    if isfinite(acc) && !(state.accuracy <= acc)
        state.accuracy = acc
        copyto!(state.solution, state.prediction)
        if state.accuracy <= 1.0e-12
            predict_and_finalize!(eg)
        end
    else
        predict_and_finalize!(eg)
    end

    return nothing
end
