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
