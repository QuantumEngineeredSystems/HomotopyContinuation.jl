@inline function max_relative_residual(
        r::FSVec{ComplexF64},
        A::FSMat{ComplexF64},
        col_scaling::FSVec{Float64},
    )::Float64
    m, n = size(A)
    (length(r) == m && length(col_scaling) == n) || throw_linalg_dim_mismatch()
    rmem = r.mem
    Amem = A.mem
    cmem = col_scaling.mem
    worst = 0.0
    @inbounds for i in 1:m
        scale = 0.0
        for j in 1:n
            scale += fast_abs(Amem[(j - 1) * m + i]) * cmem[j]
        end
        rᵢ = fast_abs(rmem[i])
        row_res = isfinite(scale) ? rᵢ / max(scale, 1.0) : NaN
        worst = max(worst, row_res)
    end
    return worst
end

@inline function scaled_inf_norm_square!(
        A::FSMat{ComplexF64},
        col_scaling::FSVec{Float64},
        row_sums::Memory{Float64},
    )::Float64
    n = size(A, 1)
    (size(A, 2) == n && length(col_scaling) == n && length(row_sums) == n) ||
        throw_linalg_dim_mismatch()
    n == 0 && return -Inf
    Amem = A.mem
    cmem = col_scaling.mem
    @inbounds begin
        c1 = cmem[1]
        @simd ivdep for i in 1:n
            row_sums[i] = fast_abs(Amem[i]) * c1
        end
        for j in 2:n
            cj = cmem[j]
            col = (j - 1) * n
            @simd ivdep for i in 1:n
                row_sums[i] += fast_abs(Amem[col + i]) * cj
            end
        end
        norm_val = -Inf
        for i in 1:n
            norm_val = max(norm_val, row_sums[i])
        end
        return norm_val
    end
end

function scaled_cond(ws::MatrixWorkspace, col_scaling::FSVec{Float64})::Float64
    m, n = size(ws)
    if m == n == 1
        return inv(fast_abs(ws.A[1, 1]) * col_scaling[1])
    elseif m > n
        ws.factorized || factorize!(ws)
        rmax = -Inf
        rmin = Inf
        @inbounds for i in 1:n
            ri = fast_abs(ws.qr.factors[i, i]) * col_scaling[i]
            rmax = max(rmax, ri)
            rmin = min(rmin, ri)
        end
        (isnan(rmax) || isnan(rmin)) && return NaN
        return iszero(rmin) ? Inf : rmax / rmin
    else
        norm_A = scaled_inf_norm_square!(ws.A, col_scaling, ws.inf_norm_est_rwork.mem)
        isnan(norm_A) && return NaN
        iszero(norm_A) && return Inf
        return norm_A * scaled_inverse_inf_norm_est!(ws, col_scaling)
    end
end

@inline function at_infinity_tol(
        val_x::Float64,
        val_tẋ::Float64,
        Δval_x::Float64,
        Δval_tẋ::Float64,
    )::Float64
    if abs(val_x) < 1.0e-30 || abs(val_tẋ) < 1.0e-30
        return Inf
    end
    ε∞ = max(
        abs(1.0 - val_tẋ / val_x),
        abs(Δval_x / val_x),
        abs(Δval_tẋ / val_tẋ),
    )
    return isfinite(ε∞) ? ε∞ : Inf
end

# Finite only when the valuation indicates divergence (val_x < 0) or convergence to
# zero (val_x > 0); otherwise regular coordinates with small ε∞ get marked.
@inline function at_infinity_tol_gated(
        val_x::Float64,
        val_tẋ::Float64,
        Δval_x::Float64,
        Δval_tẋ::Float64,
        finite_tol::Float64,
        zero_is_at_infinity::Bool,
    )::Float64
    ε∞ = at_infinity_tol(val_x, val_tẋ, Δval_x, Δval_tẋ)
    if !isfinite(ε∞)
        return Inf
    end
    if val_x + ε∞ < -finite_tol
        return ε∞
    elseif zero_is_at_infinity && val_x - ε∞ > finite_tol
        return ε∞
    else
        return Inf
    end
end

@inline function clear_at_infinity_candidate!(state::EndgameState, i::Int)::Nothing
    state.at_inf_active[i] = false
    state.at_inf_starts[i] = NaN
    state.at_inf_abs_coords[i] = NaN
    state.at_inf_conds[i] = NaN
    return nothing
end

function ensure_endgame_scaling!(state::EndgameState, tracker::Tracker)::Nothing
    if all(iszero, state.col_scaling)
        @inbounds for i in eachindex(state.col_scaling)
            state.col_scaling[i] = tracker.state.norm.weights[i]
        end
    end
    return nothing
end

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
    state.max_jump_to_zero_t = Inf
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
    state.endpoint_linearized = false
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

# An extrapolated quantity counts as nonzero only beyond this multiple of its error
# estimate.
const SIGNIFICANCE = 4.0
