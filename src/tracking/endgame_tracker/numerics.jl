@inline function max_relative_residual(
        r::FSVec{ComplexF64},
        A::FSMat{ComplexF64},
        col_scaling::FSVec{Float64},
    )::Float64
    m, n = size(A)
    worst = 0.0
    @inbounds for i in 1:m
        scale = 0.0
        for j in 1:n
            scale += fast_abs(A[i, j]) * col_scaling[j]
        end
        rᵢ = fast_abs(r[i])
        row_res = isfinite(scale) ? rᵢ / max(scale, 1.0) : NaN
        worst = max(worst, row_res)
    end
    return worst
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
        norm_A = inf_norm_matrix(ws.A, j -> @inbounds(col_scaling[j]))
        isnan(norm_A) && return NaN
        iszero(norm_A) && return Inf
        ws.factorized || factorize!(ws)
        return norm_A * scaled_inverse_inf_norm_est(
            ws.lu, col_scaling, ws.row_scaling, ws.scaled,
            ws.inf_norm_est_work, ws.inf_norm_est_rwork,
        )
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

function verify_endpoint_residual!(eg::EndgameTracker)::Float64
    state = eg.state
    tracker = eg.tracker
    isfinite(InfNorm()(state.solution)) || return NaN
    ensure_endgame_scaling!(state, tracker)
    ws = tracker.state.jacobian.workspace
    evaluate_and_jacobian!(
        tracker.corrector.r, ws.A, tracker.homotopy,
        state.solution, complex(0.0),
    )
    updated!(ws)
    return max_relative_residual(tracker.corrector.r, ws.A, state.col_scaling)
end

# An extrapolated quantity counts as nonzero only beyond this multiple of its error
# estimate.
const SIGNIFICANCE = 4.0
