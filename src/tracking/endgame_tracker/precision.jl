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
# `scaled_cond` measures. The endpoint takes the point after two more Newton steps
# and, as its accuracy, the size of the last. An endpoint that refinement does not
# converge to, or to which Newton does not converge quadratically, is not a regular
# root.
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
    quadratic = isfinite(κ) && converges_quadratically!(B, H, state.col_scaling, norm, κ, t)
    @inbounds for i in eachindex(state.solution)
        state.solution[i] = ComplexF64(B.x[i])
    end
    state.accuracy = norm(B.δ)
    state.cond = quadratic ? κ : Inf
    return nothing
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
    isfinite(jacobian_cond!(B, H, col_scaling, t)) || return false
    newton_step!(B, H, col_scaling, t)
    return δ₁ <= κ * eps()^2 || norm(B.δ) <= QUADRATIC_CONVERGENCE * δ₁
end

dd_abs(z::ComplexDF64)::Float64 = abs(ComplexF64(z))

# The condition number `scaled_cond` measures, of the Jacobian at `B.x` with columns
# scaled by `col_scaling`. Its factorization stays in `B` for `newton_step!`.
function jacobian_cond!(
        B::PrecisionBuffers, H::HomotopyEvaluator, col_scaling::FSVec{Float64}, t::ComplexF64,
    )::Float64
    J = B.J
    m, n = size(J)
    @inbounds for j in 1:n
        B.y[j] = B.x[j]
    end
    fill!(J, zero(ComplexDF64))
    for j in 1:n
        jacobian_column!(B, H, j, col_scaling[j], t)
    end
    κ = if m == n
        norm_J = 0.0
        @inbounds for i in 1:n
            s = 0.0
            for j in 1:n
                s += dd_abs(J[i, j])
            end
            norm_J = max(norm_J, s)
        end
        lu_factor!(B) || return Inf
        n == 1 ? inv(dd_abs(J[1, 1])) : norm_J * inverse_inf_norm!(B)
    else
        qr_factor!(B) || return Inf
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
    m == n ? lu_solve!(B) : qr_solve!(B)
    @inbounds for j in 1:n
        δ = col_scaling[j] * B.col[j]
        B.x[j] -= δ
        B.δ[j] = ComplexF64(δ)
    end
    return nothing
end

# LU with partial pivoting of `B.J` in place, `false` on an exactly zero pivot.
function lu_factor!(B::PrecisionBuffers)::Bool
    J, n = B.J, size(B.J, 1)
    @inbounds for k in 1:n
        p = k
        for i in (k + 1):n
            dd_abs(J[i, k]) > dd_abs(J[p, k]) && (p = i)
        end
        B.piv[k] = p
        if p != k
            for j in 1:n
                J[k, j], J[p, j] = J[p, j], J[k, j]
            end
        end
        iszero(J[k, k]) && return false
        d = inv(J[k, k])
        for i in (k + 1):n
            J[i, k] *= d
            for j in (k + 1):n
                J[i, j] -= J[i, k] * J[k, j]
            end
        end
    end
    return true
end

# Solves with the LU of `lu_factor!` in place on `B.col`.
function lu_solve!(B::PrecisionBuffers)::Nothing
    J, n = B.J, size(B.J, 1)
    @inbounds begin
        for i in 1:n
            p = B.piv[i]
            B.col[i], B.col[p] = B.col[p], B.col[i]
        end
        for i in 1:n, j in 1:(i - 1)
            B.col[i] -= J[i, j] * B.col[j]
        end
        for i in n:-1:1
            for j in (i + 1):n
                B.col[i] -= J[i, j] * B.col[j]
            end
            B.col[i] /= J[i, i]
        end
    end
    return nothing
end

# ‖J⁻¹‖∞ with the inverse formed column by column from the LU of `lu_factor!`.
function inverse_inf_norm!(B::PrecisionBuffers)::Float64
    n = size(B.J, 1)
    fill!(B.row_sums, 0.0)
    @inbounds for k in 1:n
        fill!(B.col, zero(ComplexDF64))
        B.col[k] = one(ComplexDF64)
        lu_solve!(B)
        for i in 1:n
            B.row_sums[i] += dd_abs(B.col[i])
        end
    end
    norm_inv = 0.0
    @inbounds for i in 1:n
        norm_inv = max(norm_inv, B.row_sums[i])
    end
    return norm_inv
end

# Householder QR of `B.J` in place: the reflectors below and on the diagonal, the
# diagonal of R in `B.rdiag`, `false` on an exactly zero column.
function qr_factor!(B::PrecisionBuffers)::Bool
    J = B.J
    m, n = size(J)
    @inbounds for k in 1:n
        α = zero(DoubleF64)
        for i in k:m
            α += abs2(J[i, k])
        end
        α = sqrt(α)
        iszero(α) && return false
        phase = iszero(J[k, k]) ? one(ComplexDF64) : J[k, k] / sqrt(abs2(J[k, k]))
        J[k, k] += phase * α
        B.rdiag[k] = -phase * α
        vnorm2 = zero(DoubleF64)
        for i in k:m
            vnorm2 += abs2(J[i, k])
        end
        B.β[k] = 2 / vnorm2
        for j in (k + 1):n
            s = zero(ComplexDF64)
            for i in k:m
                s += conj(J[i, k]) * J[i, j]
            end
            s *= B.β[k]
            for i in k:m
                J[i, j] -= s * J[i, k]
            end
        end
    end
    return true
end

# Least-squares solve with the QR of `qr_factor!`, from `B.col[1:m]` into `B.col[1:n]`.
function qr_solve!(B::PrecisionBuffers)::Nothing
    J = B.J
    m, n = size(J)
    @inbounds begin
        for k in 1:n
            s = zero(ComplexDF64)
            for i in k:m
                s += conj(J[i, k]) * B.col[i]
            end
            s *= B.β[k]
            for i in k:m
                B.col[i] -= s * J[i, k]
            end
        end
        for i in n:-1:1
            for j in (i + 1):n
                B.col[i] -= J[i, j] * B.col[j]
            end
            B.col[i] /= B.rdiag[i]
        end
    end
    return nothing
end
