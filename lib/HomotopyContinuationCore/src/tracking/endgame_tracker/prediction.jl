function check_finite!(eg::EndgameTracker, accepted::Bool = true)::Bool
    state = eg.state
    val = eg.val
    opts = eg.options
    n = length(state.solution)

    # Without this gate at-infinity paths (val_x ≈ −1) enter the singular endgame before
    # check_at_infinity! runs.
    is_finite(
        val;
        finite_tol = opts.val_finite_tol,
        zero_is_finite = !opts.zero_is_at_infinity,
        max_winding_number = opts.max_winding_number,
    ) || return false

    m, m_err = estimate_winding_number(val, n, opts.max_winding_number)

    if m_err < opts.val_finite_tol
        # Regular paths with noisy winding estimates enter only after a jump to t = 0, or
        # once the trust region rules that jump out and the Jacobian is ill-conditioned:
        # near a singular endpoint τ estimates the distance t to it, so the step never
        # reaches t = 0 while κ grows past `min_cond`.
        tracker = eg.tracker
        jump_ruled_out = trust_region_step(tracker.state, tracker.options) < dist_to_target(tracker.state.segment)
        if m == 1 && !state.jump_to_zero_attempted[1]
            jump_ruled_out || return false
            if accepted && !tracker.state.extended_prec && n > 1
                κ = scaled_cond(tracker.state.jacobian.workspace, tracker.state.norm.weights)
                isfinite(κ) && κ <= opts.min_cond && return false
            end
        end
    else
        return false
    end

    if m > opts.max_winding_number
        state.code = EndgameCode.TERMINATED_MAX_WINDING_NUMBER
        return true
    end

    t = real(eg.tracker.state.segment.t)
    t_next = opts.λ * t
    (t_next > 0.0 && t_next < t) || return false

    state.winding_number = m
    switch_to_singular!(eg, t)
    return true
end

function switch_to_singular!(eg::EndgameTracker, t::Float64)::Nothing
    state = eg.state
    tracker = eg.tracker

    state.in_singular_endgame = true
    state.singular_steps = 0
    state.accuracy = NaN
    fill!(state.sample_times, 0.0)
    fill!(state.sample_conds, 0.0)
    fill!(state.prediction, zero(ComplexF64))
    for s in state.samples
        fill!(s.data, zero(ComplexF64))
    end

    ensure_endgame_scaling!(state, tracker)

    add_sample!(eg, 0)
    tracker.predictor.winding_number = state.winding_number
    state.at_inf_conds[1] = state.sample_conds[1]
    tracker.state.keep_extended_prec = true
    return nothing
end

# `state.accuracy` describes the zero-clamped `state.solution`, not the Hermite
# prediction, since `tracking_stopped!` compares it against a regular endpoint's accuracy.
function latch_best_singular!(state::EndgameState, opts::EndgameOptions)::Nothing
    state.cluster && return nothing
    if state.accuracy < min(opts.singular_max_accuracy, state.best_singular_accuracy)
        copyto!(state.best_singular, state.solution)
        state.best_singular_accuracy = state.accuracy
        state.best_singular_winding = state.winding_number
    end
    return nothing
end

function switch_to_regular!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker

    state.in_singular_endgame = false
    state.winding_number = 0
    state.singular_steps = 0
    state.accuracy = NaN
    tracker.predictor.winding_number = 1
    resume_from!(tracker, complex(0.0))
    return nothing
end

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

# Below `sqrt(floatmin(Float64))`, squared moduli enter subnormals and `val_dval` loses
# precision or treats the coordinate as zero, so no finite cluster can be resolved there.
const UNDERFLOW_ZERO_TOL = sqrt(floatmin(Float64))

function predict_endpoint!(eg::EndgameTracker)::Float64
    state = eg.state
    state.singular_steps >= 2 || return Inf

    # Per coordinate, a root of multiplicity m perturbed into a cluster of radius r shows
    # in the samples as a relative perturbation (r/U)^m of the newest sample's distance U
    # from the limit; one of size e/U is what the error e cannot exclude, so a cluster
    # radius b = U (e/U)^(1/m) is unresolved. A coordinate is zero when its valuation is
    # positive and its limit, with every power k ≤ m of it, lies within `SIGNIFICANCE`
    # times its error; clamped to zero it may be off by its limit plus the unresolved
    # radius, measured against the norm of the prediction. It is resolved when its limit
    # lies beyond b, and its error is measured against that limit. Otherwise the cluster
    # may straddle zero, and the accuracy is Inf.
    m = state.winding_number
    zero_cond = 1.0 / (m + 1)
    acc = 0.0
    zero_err = 0.0
    @inbounds for i in eachindex(state.prediction, state.limit_is_zero)
        c, e = extrapolated_power(state, i, 1)
        state.prediction[i] = c
        abs_c = abs(c)
        U = abs(state.samples[3].data[1, i] - c)
        b = U^(1 - 1 / m) * e^(1 / m)
        underflowed_zero = abs_c <= UNDERFLOW_ZERO_TOL &&
            e <= UNDERFLOW_ZERO_TOL && U <= UNDERFLOW_ZERO_TOL
        state.limit_is_zero[i] = underflowed_zero || (
            eg.val.val_x[i] >= zero_cond && all(1:m) do k
                cᵏ, eᵏ = extrapolated_power(state, i, k)
                abs(cᵏ) <= SIGNIFICANCE * eᵏ
            end
        )
        if state.limit_is_zero[i]
            zero_err = max(zero_err, abs_c + max(e, b))
        elseif abs_c > b
            acc = max(acc, e / abs_c)
        else
            acc = Inf
        end
    end
    norm_pred = InfNorm()(state.prediction)
    return max(acc, zero_err / (norm_pred > 1.0e-8 ? norm_pred : 1.0))
end

# The limit of xᵢ^k at s = 0, by cubic Hermite interpolation of the two newest samples,
# and its error, from the extrapolation of the two before (MSW92 eq. 7).
function extrapolated_power(state::EndgameState, i::Int, k::Int)::Tuple{ComplexF64, Float64}
    s = state.sample_times
    y₁, y₂, y₃ = ntuple(j -> taylor_op_pow_int(state.samples[j][i], k), Val(3))
    older = cubic_hermite(y₁[0], y₁[1], s[1], y₂[0], y₂[1], s[2], 0.0)
    newer = cubic_hermite(y₂[0], y₂[1], s[2], y₃[0], y₃[1], s[3], 0.0)
    p = s[3] / s[2]
    return (newer, abs(newer - older) / abs(p^4 - 1.0))
end

function adopt_prediction!(state::EndgameState, acc::Float64)::Nothing
    state.accuracy = acc
    @inbounds for i in eachindex(state.solution)
        state.solution[i] = state.limit_is_zero[i] ? zero(ComplexF64) : state.prediction[i]
    end
    return nothing
end
