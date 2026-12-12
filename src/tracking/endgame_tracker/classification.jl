function check_finite!(eg::EndgameTracker)::Bool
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
        # once the trust region rules that jump out: near a singular endpoint τ estimates
        # the distance t to it, so the step never reaches t = 0.
        tracker = eg.tracker
        jump_ruled_out = trust_region_step(tracker.state, tracker.options) < dist_to_target(tracker.state.segment)
        if m == 1 && !state.jump_to_zero_attempted[1] && !jump_ruled_out
            return false
        end
    else
        return false
    end

    if m > opts.max_winding_number
        state.code = EndgameCode.TERMINATED_MAX_WINDING_NUMBER
        return true
    end

    state.winding_number = m
    t = real(eg.tracker.state.segment.t)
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

const AT_INF_FINITE_MAX_CYCLE = 2
const AT_INF_FINITE_SIGNIFICANCE = 16.0
const AT_INF_PROBE_MAX_STEPS = 200

function track_probe_segment!(
        eg::EndgameTracker, t_from::ComplexF64, t_to::ComplexF64, steps_left::Int,
    )::Int
    tracker = eg.tracker
    state = eg.state
    resume_from!(tracker, t_from, t_to)
    while tracker.state.code == TrackerCode.TRACKING
        if steps_left <= 0 || endgame_budget_failure(eg) != EndgameCode.TRACKING
            return -1
        end
        step!(tracker)
        state.steps_eg += 1
        steps_left -= 1
    end
    return tracker.state.code == TrackerCode.SUCCESS ? steps_left : -1
end

# Cycle-averaged reciprocal power `g(r) = (1/m) ∑ x_k(r)^(-m)` and its t-derivative at
# radius `r`. Averaging over the `m` sheets of a putative `m`-cycle cancels fractional
# powers `t^(j/m)`, so cubic Hermite in `t` has error `O(t⁴)` instead of `O(t^(4/m))`.
function sample_reciprocal_cycle!(
        eg::EndgameTracker, coord::Int, m::Int, r::Float64, steps_left::Int,
    )::Tuple{Int, ComplexF64, ComplexF64}
    tracker = eg.tracker
    xᵢ = tracker.state.x[coord]
    ẋᵢ = tracker.predictor.tx3.data[2, coord]
    (isfinite(xᵢ) && isfinite(ẋᵢ) && !iszero(xᵢ)) ||
        return (-1, zero(ComplexF64), zero(ComplexF64))
    u = inv(xᵢ)
    uᵐ = u^m
    g = uᵐ
    g′ = (-m * (ẋᵢ * u)) * uᵐ

    for _ in 1:(m - 1)
        steps_left = track_probe_segment!(eg, complex(r, 0.0), complex(0.0, r), steps_left)
        steps_left >= 0 || return (-1, zero(ComplexF64), zero(ComplexF64))
        steps_left = track_probe_segment!(eg, complex(0.0, r), complex(-r, 0.0), steps_left)
        steps_left >= 0 || return (-1, zero(ComplexF64), zero(ComplexF64))
        steps_left = track_probe_segment!(eg, complex(-r, 0.0), complex(0.0, -r), steps_left)
        steps_left >= 0 || return (-1, zero(ComplexF64), zero(ComplexF64))
        steps_left = track_probe_segment!(eg, complex(0.0, -r), complex(r, 0.0), steps_left)
        steps_left >= 0 || return (-1, zero(ComplexF64), zero(ComplexF64))

        xᵢ = tracker.state.x[coord]
        ẋᵢ = tracker.predictor.tx3.data[2, coord]
        (isfinite(xᵢ) && isfinite(ẋᵢ) && !iszero(xᵢ)) ||
            return (-1, zero(ComplexF64), zero(ComplexF64))
        u = inv(xᵢ)
        uᵐ = u^m
        g += uᵐ
        g′ += (-m * (ẋᵢ * u)) * uᵐ
    end

    return (steps_left, g / m, g′ / m)
end

# Tests whether a coordinate about to be declared at infinity actually approaches a large
# finite limit. Returns the predicted finite scale `|H₂₃|^(-1/m)` when `g(0)` is
# statistically nonzero, and `NaN` otherwise.
function probe_finite_scale!(eg::EndgameTracker, coord::Int, v::Float64)::Float64
    t_c = eg.tracker.state.segment.t
    t = real(t_c)
    (iszero(imag(t_c)) && t > 0.0 && isfinite(t)) || return NaN

    m = 0
    for k in 1:AT_INF_FINITE_MAX_CYCLE
        kv = -k * v
        p = round(kv)
        if p >= 1.0 && abs(p - kv) < eg.options.val_finite_tol
            m = k
            break
        end
    end
    m == 0 && return NaN

    steps_left = AT_INF_PROBE_MAX_STEPS
    r₁ = t
    r₂ = 0.5 * t
    r₃ = 0.25 * t
    r₃ > 0.0 || return NaN

    steps_left, g₁, g₁′ = sample_reciprocal_cycle!(eg, coord, m, r₁, steps_left)
    steps_left >= 0 || return NaN

    steps_left = track_probe_segment!(eg, complex(r₁, 0.0), complex(r₂, 0.0), steps_left)
    steps_left >= 0 || return NaN
    steps_left, g₂, g₂′ = sample_reciprocal_cycle!(eg, coord, m, r₂, steps_left)
    steps_left >= 0 || return NaN

    steps_left = track_probe_segment!(eg, complex(r₂, 0.0), complex(r₃, 0.0), steps_left)
    steps_left >= 0 || return NaN
    steps_left, g₃, g₃′ = sample_reciprocal_cycle!(eg, coord, m, r₃, steps_left)
    steps_left >= 0 || return NaN

    H₁₂ = cubic_hermite(g₁, g₁′, r₁, g₂, g₂′, r₂, 0.0)
    H₂₃ = cubic_hermite(g₂, g₂′, r₂, g₃, g₃′, r₃, 0.0)
    err = abs(H₂₃ - H₁₂) / (15.0 / 16.0)
    h = abs(H₂₃)

    if isfinite(h) && isfinite(err) && h > 0.0 &&
            h > AT_INF_FINITE_SIGNIFICANCE * err &&
            h > 16.0 * eps() * max(abs(g₂), abs(g₃))
        R = nthroot(inv(h), m)
        return isfinite(R) ? R : NaN
    end
    return NaN
end

function check_at_infinity!(eg::EndgameTracker, relaxed::Bool = false)::Bool
    state = eg.state
    val = eg.val
    opts = eg.options
    tracker = eg.tracker
    n = length(state.solution)
    t = real(tracker.state.segment.t)
    κ = NaN

    @inbounds for i in 1:n
        vx = val.val_x[i]
        vtx = val.val_tẋ[i]
        dvx = val.Δval_x[i]
        dvtx = val.Δval_tẋ[i]
        ε∞ = at_infinity_tol_gated(vx, vtx, dvx, dvtx, opts.val_finite_tol, opts.zero_is_at_infinity)

        if !state.at_inf_active[i]
            if ε∞ < opts.val_at_infinity_tol
                x_now = fast_abs(tracker.state.x[i])
                if vx < 0.0 && x_now <= state.at_inf_finite_scale[i]
                    continue
                end
                if all(!, state.at_inf_active)
                    ensure_endgame_scaling!(state, tracker)
                end
                if isnan(κ)
                    κ = scaled_cond(tracker.state.jacobian.workspace, state.col_scaling)
                end
                state.at_inf_active[i] = true
                state.at_inf_starts[i] = t
                state.at_inf_abs_coords[i] = x_now
                state.at_inf_conds[i] = κ
            end
        else
            if !(ε∞ < opts.val_at_infinity_tol)
                clear_at_infinity_candidate!(state, i)
                continue
            end

            ensure_endgame_scaling!(state, tracker)
            if isnan(κ)
                κ = scaled_cond(tracker.state.jacobian.workspace, state.col_scaling)
            end

            v = vx
            x_now = fast_abs(tracker.state.x[i])

            coord_growth = if v < 0.0
                x_now / state.at_inf_abs_coords[i]
            else
                state.at_inf_abs_coords[i] / x_now
            end

            # A valuation-v coordinate grows by 256^(-v) as t shrinks 256-fold; diverging
            # ones must show that, at least 20, and `max_coord_growth` caps the demand.
            cond_growth = κ / state.at_inf_conds[i]
            min_growth = relaxed ? 1.0 :
                min(max(0.25^(4.0 * v), 20.0), opts.max_coord_growth)

            if coord_growth > min_growth &&
                    (cond_growth > opts.min_cond_growth || κ > max(1.0e8, opts.min_cond))
                if !relaxed && v < 0.0
                    copyto!(eg.alpha.previous, tracker.state.x)
                    t_save = tracker.state.segment.t
                    acc_save = tracker.state.accuracy
                    R = probe_finite_scale!(eg, i, v)
                    if isfinite(R)
                        state.at_inf_finite_scale[i] = max(state.at_inf_finite_scale[i], R)
                        clear_at_infinity_candidate!(state, i)
                        code = restart!(
                            tracker, eg.alpha.previous, t_save, complex(0.0), Inf,
                        )
                        if code != TrackerCode.TRACKING
                            copyto!(tracker.state.x, eg.alpha.previous)
                            reinit!(tracker.state.segment, t_save, complex(0.0))
                            tracker.state.accuracy = acc_save
                            ws = tracker.state.jacobian.workspace
                            evaluate_and_jacobian!(
                                tracker.corrector.r, ws.A, tracker.homotopy,
                                tracker.state.x, t_save,
                            )
                            updated!(ws)
                            give_up!(eg, tracker_code_to_endgame_code(code))
                            return true
                        end
                        return false
                    end
                    copyto!(tracker.state.x, eg.alpha.previous)
                    reinit!(tracker.state.segment, t_save, complex(0.0))
                    tracker.state.accuracy = acc_save
                    copyto!(state.solution, eg.alpha.previous)
                    state.accuracy = acc_save
                else
                    copyto!(state.solution, tracker.state.x)
                    state.accuracy = tracker.state.accuracy
                end
                state.cond = κ
                if v > 0.0 && !opts.zero_is_at_infinity
                    state.code = EndgameCode.AT_ZERO
                else
                    state.code = EndgameCode.AT_INFINITY
                end
                return true
            elseif coord_growth < 1.0
                clear_at_infinity_candidate!(state, i)
            end
        end
    end

    return false
end
