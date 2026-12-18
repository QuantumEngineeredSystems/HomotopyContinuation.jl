# A Jacobian that is exactly singular at the endpoint still has a double-precision
# condition number near 1/eps, because the endpoint is rounded; a regular root keeps
# its condition number whatever the precision. Above this bound the endgame refines
# the endpoint in double-double precision and measures the condition number there.
const HIGH_PRECISION_COND = 1.0e8

# Refinement has converged when it cut the residual by `RESIDUAL_REDUCTION`, from
# double-precision rounding to the double-double level, or when the residual relative
# to the size of the terms reached `REFINED_RESIDUAL`.
const RESIDUAL_REDUCTION = 1.0e-12
const REFINED_RESIDUAL = 1.0e-28

# Newton on `H(x, 0)` with the residual in double-double and the factorization `ws` at
# the double-precision endpoint. A step that does not halve the residual ends it.
function refine_in_double_double!(
        B::PrecisionBuffers, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        ws::MatrixWorkspace, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Bool
    @inbounds for i in eachindex(x)
        B.x[i] = ComplexDF64(x[i])
    end
    evaluate!(B.r, H, B.x, t)
    initial = maximum(abs, B.r)
    previous = initial
    for _ in 1:10
        LA.ldiv!(B.δ, ws, B.r)
        all(isfinite, B.δ) || return false
        @inbounds for i in eachindex(B.x)
            B.x[i] -= B.δ[i]
        end
        evaluate!(B.r, H, B.x, t)
        current = maximum(abs, B.r)
        current <= RESIDUAL_REDUCTION * initial && return true
        max_relative_residual(B.r, ws.A, col_scaling) <= REFINED_RESIDUAL && return true
        current < previous / 2 || return false
        previous = current
    end
    return false
end

# Column `j` of the Jacobian at `B.x`, times `scale`, from the fourth-order central
# difference of the double-double residual.
function jacobian_column!(
        B::PrecisionBuffers, H::HomotopyEvaluator, j::Int, scale::Float64, t::ComplexF64,
    )::Nothing
    xj = B.x[j]
    h = 1.0e-8 * max(1.0, abs(ComplexF64(xj)))
    @inbounds for (step, weight) in ((h, 8.0), (-h, -8.0), (2h, -1.0), (-2h, 1.0))
        B.y[j] = xj + step
        evaluate!(B.u, H, B.y, t)
        for i in eachindex(B.u)
            B.J[i, j] += weight * B.u[i]
        end
    end
    B.y[j] = xj
    c = scale / (12h)
    @inbounds for i in axes(B.J, 1)
        B.J[i, j] *= c
    end
    return nothing
end

# A multiple root can be conditioned like a regular one, in double-double as in double
# precision: where the whole Jacobian vanishes, every coordinate approaches the root
# alike. Newton converges quadratically to a regular root, so from the refined endpoint
# its second step is far below its first. To a multiple root it converges linearly,
# and the second step is at least about half the first. Double-double locates a root
# with condition number `κ` only to about `κ * eps()^2` relative, so a first step
# below that is rounding, at which the steps no longer shrink.
const QUADRATIC_CONVERGENCE = 1.0e-3

# Refines the endpoint in double-double and measures there the condition number
# `scaled_cond` measures. An endpoint whose Jacobian is singular in double-double,
# that refinement does not converge to, or to which Newton does not converge
# quadratically, is not a regular root; only a confirmed regular root replaces the
# endpoint and its accuracy with the double-double iterate.
function classify_in_double_double!(
        state::EndgameState, B::PrecisionBuffers, H::HomotopyEvaluator,
        ws::MatrixWorkspace, norm::WeightedNorm,
    )::Nothing
    t = state.target
    if !refine_in_double_double!(B, H, state.solution, ws, state.col_scaling, t)
        state.cond = Inf
        return nothing
    end
    κ = jacobian_cond!(B, H, state.col_scaling, t)
    if !(isfinite(κ) && κ * eps()^2 < QUADRATIC_CONVERGENCE)
        state.cond = Inf
        return nothing
    end
    quadratic = converges_quadratically!(B, H, state.col_scaling, norm, κ, t)
    δ = norm(B.δ)
    if quadratic && isfinite(δ) && all(isfinite, B.x)
        @inbounds for i in eachindex(state.solution)
            state.solution[i] = ComplexF64(B.x[i])
        end
        state.accuracy = δ
        state.cond = κ
    else
        state.cond = Inf
    end
    return nothing
end

# Evaluate `B.J` at `(B.x, t)` with columns scaled by `col_scaling`, using the exact
# double-double Jacobian when supported and fourth-order central differences otherwise.
function evaluate_scaled_jacobian!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Nothing
    J = B.J
    m, n = size(J)
    if extended_jacobian_supported(H)
        evaluate_and_jacobian!(B.u, J, H, B.x, t)
        @inbounds for j in 1:n
            cj = col_scaling[j]
            for i in 1:m
                J[i, j] *= cj
            end
        end
    else
        @inbounds for j in 1:n
            B.y[j] = B.x[j]
        end
        fill!(J, zero(ComplexDF64))
        for j in 1:n
            jacobian_column!(B, H, j, col_scaling[j], t)
        end
    end
    return nothing
end

function factor_scaled_jacobian!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Bool
    evaluate_scaled_jacobian!(B, H, col_scaling, t)
    all(isfinite, B.J) || return false
    m, n = size(B.J)
    if m == n
        dd_lu_factor!(B.J, B.piv) || return false
        all(isfinite, B.J) || return false
        @inbounds for k in 1:n
            r = dd_abs(B.J[k, k])
            (isfinite(r) && isfinite(inv(r))) || return false
        end
        return true
    else
        dd_qr_factor!(B.J, B.rdiag, B.β) || return false
        @inbounds for k in 1:n
            r = dd_abs(B.rdiag[k])
            (isfinite(r) && isfinite(inv(r))) || return false
        end
        return true
    end
end

# Two Newton steps from `B.x`, the first with the factorization `jacobian_cond!` left
# in `B` at condition number `κ`. A Jacobian it cannot factorize is not a regular
# root's.
function converges_quadratically!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64},
        norm::WeightedNorm, κ::Float64, t::ComplexF64,
    )::Bool
    newton_step!(B, H, col_scaling, t)
    δ₁ = norm(B.δ)
    isfinite(δ₁) || return false
    factor_scaled_jacobian!(B, H, col_scaling, t) || return false
    newton_step!(B, H, col_scaling, t)
    δ₂ = norm(B.δ)
    isfinite(δ₂) || return false
    return (δ₁ <= κ * eps()^2 && δ₂ <= max(10 * κ * eps()^2, eps()^2)) ||
        δ₂ <= QUADRATIC_CONVERGENCE * δ₁
end

# The condition number `scaled_cond` measures, of the Jacobian at `B.x` with columns
# scaled by `col_scaling`. Its factorization stays in `B` for `newton_step!`.
function jacobian_cond!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Float64
    J = B.J
    m, n = size(J)
    evaluate_scaled_jacobian!(B, H, col_scaling, t)
    κ = if m == n
        @inbounds for i in 1:n
            B.row_sums[i] = 0.0
        end
        @inbounds for j in 1:n
            for i in 1:n
                B.row_sums[i] += dd_abs(J[i, j])
            end
        end
        norm_J = 0.0
        @inbounds for i in 1:n
            norm_J = max(norm_J, B.row_sums[i])
        end
        # Match `MatrixWorkspace` and `dd_qr_factor!`: a Jacobian whose entries underflow
        # `abs2` is treated as numerically zero/singular.
        iszero(norm_J * norm_J) && return Inf
        dd_lu_factor!(J, B.piv) || return Inf
        n == 1 ? inv(dd_abs(J[1, 1])) : norm_J * dd_inverse_inf_norm!(J, B.piv, B.col, B.row_sums)
    else
        dd_qr_factor!(J, B.rdiag, B.β) || return Inf
        rmax, rmin = 0.0, Inf
        @inbounds for k in 1:n
            r = dd_abs(B.rdiag[k])
            rmax = max(rmax, r)
            rmin = min(rmin, r)
        end
        rmax / rmin
    end
    return isnan(κ) ? Inf : κ
end

# Newton step in double-double with the factorization `jacobian_cond!` left in `B`.
function newton_step!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Nothing
    evaluate!(B.u, H, B.x, t)
    m, n = size(B.J)
    @inbounds for i in 1:m
        B.col[i] = B.u[i]
    end
    m == n ? dd_lu_solve!(B.col, B.J, B.piv) : dd_qr_solve!(B.col, B.J, B.rdiag, B.β)
    @inbounds for j in 1:n
        δ = col_scaling[j] * B.col[j]
        B.x[j] -= δ
        B.δ[j] = ComplexF64(δ)
    end
    return nothing
end
