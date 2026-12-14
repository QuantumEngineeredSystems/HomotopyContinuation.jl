function reset_state!(state::EndgameState)::Nothing
    state.code = EndgameCode.TRACKING
    state.target = zero(ComplexF64)
    state.in_endgame = false
    state.in_singular_endgame = false
    state.winding_number = 0
    fill!(state.solution, zero(ComplexF64))
    state.accuracy = NaN
    state.cond = 1.0
    state.singular = false
    state.cluster = false
    state.steps_eg = 0
    state.ext_steps_eg_start = typemax(Int)
    state.jump_to_zero_attempted = (false, false)
    fill!(state.at_inf_starts, NaN)
    fill!(state.at_inf_abs_coords, NaN)
    fill!(state.at_inf_conds, NaN)
    fill!(state.at_inf_finite_scale, 0.0)
    fill!(state.at_inf_active, false)
    for s in state.samples
        fill!(s.data, zero(ComplexF64))
    end
    fill!(state.sample_times, 0.0)
    fill!(state.sample_conds, 0.0)
    state.singular_steps = 0
    fill!(state.prediction, zero(ComplexF64))
    fill!(state.best_singular, zero(ComplexF64))
    state.best_singular_accuracy = Inf
    state.best_singular_winding = 0
    fill!(state.col_scaling, 0.0)
    return nothing
end

function tracker_code_to_endgame_code(code::TrackerCode.T)::EndgameCode.T
    if code == TrackerCode.SUCCESS
        return EndgameCode.SUCCESS
    elseif code == TrackerCode.TERMINATED_MAX_STEPS
        return EndgameCode.TERMINATED_MAX_STEPS
    elseif code == TrackerCode.TERMINATED_ACCURACY_LIMIT
        return EndgameCode.TERMINATED_ACCURACY_LIMIT
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE
        return EndgameCode.TERMINATED_INVALID_STARTVALUE
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
        return EndgameCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
    elseif code == TrackerCode.TERMINATED_STEP_SIZE_TOO_SMALL
        return EndgameCode.TERMINATED_STEP_SIZE_TOO_SMALL
    else
        return EndgameCode.TERMINATED_MAX_STEPS
    end
end

function init!(
        eg::EndgameTracker,
        x₀::AbstractVector{<:Number},
        t₁::ComplexF64 = complex(1.0),
        t₀::ComplexF64 = complex(0.0),
        ω::Float64 = NaN,
        μ::Float64 = NaN,
        extended_precision::Bool = false,
        max_initial_step_size::Float64 = Inf,
        keep_steps::Bool = false,
    )::EndgameCode.T
    reset_state!(eg.state)
    eg.state.target = t₀
    init!(eg.val)

    tracker_code = init!(
        eg.tracker, x₀, t₁, t₀, ω, μ, extended_precision, max_initial_step_size,
        keep_steps,
    )
    if tracker_code != TrackerCode.TRACKING
        copyto!(eg.state.solution, eg.tracker.state.x)
        eg.state.accuracy = eg.tracker.state.accuracy
        eg.state.cond = eg.tracker.state.cond_J_ẋ
        eg.state.code = tracker_code_to_endgame_code(tracker_code)
        return eg.state.code
    end

    return eg.state.code
end

# The tracker's Jacobian is at its last t > 0; classification needs it at t = 0.
function verify_endpoint!(eg::EndgameTracker)::EndgameCode.T
    state = eg.state
    opts = eg.options
    res = verify_endpoint_residual!(eg)
    (isfinite(state.accuracy) && isfinite(res)) || return EndgameCode.TERMINATED_ACCURACY_LIMIT
    if res > opts.max_residual
        return opts.at_infinity_check ? EndgameCode.AT_INFINITY :
            EndgameCode.TERMINATED_ACCURACY_LIMIT
    end
    state.cond = scaled_cond(eg.tracker.state.jacobian.workspace, state.col_scaling)
    isnan(state.cond) && return EndgameCode.TERMINATED_ACCURACY_LIMIT
    return EndgameCode.SUCCESS
end

function tracking_stopped!(eg::EndgameTracker)::Nothing
    state = eg.state
    ts = eg.tracker.state
    opts = eg.options

    if ts.code != TrackerCode.SUCCESS
        give_up!(eg, tracker_code_to_endgame_code(ts.code))
        return nothing
    end

    regular_accuracy = ts.accuracy
    if regular_accuracy > 1.0e-14
        regular_accuracy = refine!(
            eg.tracker, ts.x, ts.segment.t, regular_accuracy, 1.0e-14, opts.refine_steps,
        )
    end
    state.accuracy = regular_accuracy
    copyto!(state.solution, ts.x)
    @inbounds for i in eachindex(state.col_scaling)
        state.col_scaling[i] = ts.norm.weights[i]
    end

    # The singular endgame hands a path back before its acceptance test fires, so a
    # better singular prediction beats the tracker's endpoint, provided it passes the
    # endpoint checks; otherwise the tracker's endpoint is checked on its own. A
    # winding-number-one prediction is better only once Newton has refined it, and
    # never better than an endpoint the tracker refined to `singular_accuracy`, since
    # Newton from the prediction may have converged to a neighbouring root.
    if !state.cluster && state.best_singular_accuracy < regular_accuracy &&
            (state.best_singular_winding > 1 || !(regular_accuracy <= opts.singular_accuracy))
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        state.singular = state.best_singular_winding > 1
        state.singular || refine_prediction!(eg)
        if state.singular || state.accuracy < regular_accuracy
            if verify_endpoint!(eg) == EndgameCode.SUCCESS
                state.singular || classify_endpoint!(eg, ts.jacobian.workspace)
                conclude_endpoint!(eg) && return nothing
            end
        end
        copyto!(state.solution, ts.x)
        state.accuracy = regular_accuracy
        state.winding_number = 0
        state.singular = false
    end
    code = verify_endpoint!(eg)
    if code != EndgameCode.SUCCESS
        state.winding_number = 0
        state.code = code
        return nothing
    end

    classify_endpoint!(eg, ts.jacobian.workspace)
    if !conclude_endpoint!(eg)
        state.winding_number = 0
        state.code = EndgameCode.TERMINATED_ACCURACY_LIMIT
    end
    return nothing
end

# A prediction's accuracy estimates its extrapolation error, which Newton at `t = 0`
# replaces with the size of its last update. The prediction can start outside the
# region where Newton converges quadratically, where an update need not shrink, so
# every step is taken.
# The budget is the smallest that refines every regular root of the close pair in
# `((x-1)^2 - ε)(x+2)(x-3im)` down to ε = 1e-16 over 30 seeds; 20 steps walk some
# predictions onto the neighbouring root at ε = 1e-20.
const PREDICTION_REFINE_STEPS = 12

function refine_prediction!(eg::EndgameTracker)::Nothing
    μ = Inf
    t_target = eg.state.target
    for _ in 1:PREDICTION_REFINE_STEPS
        μ = refine!(eg.tracker, eg.state.solution, t_target, Inf, 1.0e-14, 0)
        isfinite(μ) && μ > 1.0e-14 || break
    end
    eg.state.accuracy = μ
    return nothing
end

# Decides whether an endpoint not shown singular by its winding number is singular,
# with `state.cond` its double-precision condition number at `ws`.
function classify_endpoint!(eg::EndgameTracker, ws::MatrixWorkspace)::Nothing
    state = eg.state
    opts = eg.options
    H = eg.tracker.homotopy
    use_dd = residual_in_double_double(H) && eg.tracker.options.extended_precision
    if state.cond > HIGH_PRECISION_COND && use_dd
        factorize!(ws)
        classify_in_double_double!(
            state, eg.precision, H, ws, eg.tracker.state.norm,
        )
    end
    state.singular = !(state.cond <= opts.singular_cond) ||
        !(state.accuracy <= opts.singular_accuracy)
    if !use_dd && state.cond > HIGH_PRECISION_COND && isfinite(state.cond)
        # Without double-double residual evaluation, rounding noise limits the attainable
        # relative accuracy to at least κ·eps(); applied after classification so that
        # `singular_cond` still governs singularity.
        state.accuracy = max(state.accuracy, state.cond * eps())
    end
    return nothing
end
