dd_abs(z::ComplexDF64)::Float64 = abs(ComplexF64(z))

function dd_lu_factor!(J::FSMat{ComplexDF64}, piv::Vector{Int})::Bool
    n = size(J, 1)
    (size(J, 2) == n && length(piv) >= n) || throw_linalg_dim_mismatch()
    @inbounds for k in 1:n
        p = k
        amax = dd_abs(J[k, k])
        for i in (k + 1):n
            a = dd_abs(J[i, k])
            if a > amax
                amax = a
                p = i
            end
        end
        piv[k] = p
        if p != k
            for j in 1:n
                J[k, j], J[p, j] = J[p, j], J[k, j]
            end
        end
        iszero(J[k, k]) && return false
        d = inv(J[k, k])
        for i in (k + 1):n
            J[i, k] *= d
        end
        for j in (k + 1):n
            u_kj = J[k, j]
            for i in (k + 1):n
                J[i, j] -= J[i, k] * u_kj
            end
        end
    end
    return true
end

function dd_lu_solve!(
        b::FSVec{ComplexDF64}, J::FSMat{ComplexDF64}, piv::Vector{Int},
    )::Nothing
    n = size(J, 1)
    (size(J, 2) == n && length(b) >= n && length(piv) >= n) || throw_linalg_dim_mismatch()
    @inbounds begin
        for k in 1:n
            p = piv[k]
            b[k], b[p] = b[p], b[k]
        end
        for k in 1:n
            bk = b[k]
            for i in (k + 1):n
                b[i] -= J[i, k] * bk
            end
        end
        for k in n:-1:1
            bk = b[k] / J[k, k]
            b[k] = bk
            for i in 1:(k - 1)
                b[i] -= J[i, k] * bk
            end
        end
    end
    return nothing
end

# ‖J⁻¹‖∞ with the inverse formed column by column from the LU of `dd_lu_factor!`.
function dd_inverse_inf_norm!(
        J::FSMat{ComplexDF64},
        piv::Vector{Int},
        col::FSVec{ComplexDF64},
        row_sums::FSVec{Float64},
    )::Float64
    n = size(J, 1)
    (size(J, 2) == n && length(piv) >= n && length(col) >= n && length(row_sums) >= n) ||
        throw_linalg_dim_mismatch()
    fill!(row_sums, 0.0)
    @inbounds for k in 1:n
        fill!(col, zero(ComplexDF64))
        col[k] = one(ComplexDF64)
        dd_lu_solve!(col, J, piv)
        for i in 1:n
            row_sums[i] += dd_abs(col[i])
        end
    end
    norm_inv = 0.0
    @inbounds for i in 1:n
        norm_inv = max(norm_inv, row_sums[i])
    end
    return norm_inv
end

# Householder QR of `J` in place: the reflectors below and on the diagonal, the
# diagonal of R in `rdiag`, `false` on an exactly zero column.
function dd_qr_factor!(
        J::FSMat{ComplexDF64},
        rdiag::FSVec{ComplexDF64},
        β::FSVec{DoubleF64},
    )::Bool
    m, n = size(J)
    (m >= n && length(rdiag) >= n && length(β) >= n) || throw_linalg_dim_mismatch()
    @inbounds for k in 1:n
        α = zero(DoubleF64)
        for i in k:m
            α += abs2(J[i, k])
        end
        α = sqrt(α)
        iszero(α) && return false
        phase = iszero(J[k, k]) ? one(ComplexDF64) : J[k, k] / sqrt(abs2(J[k, k]))
        J[k, k] += phase * α
        rdiag[k] = -phase * α
        vnorm2 = zero(DoubleF64)
        for i in k:m
            vnorm2 += abs2(J[i, k])
        end
        β[k] = 2 / vnorm2
        for j in (k + 1):n
            s = zero(ComplexDF64)
            for i in k:m
                s += conj(J[i, k]) * J[i, j]
            end
            s *= β[k]
            for i in k:m
                J[i, j] -= s * J[i, k]
            end
        end
    end
    return true
end

# Least-squares solve with the QR of `dd_qr_factor!`, from `col[1:m]` into `col[1:n]`.
function dd_qr_solve!(
        col::FSVec{ComplexDF64},
        J::FSMat{ComplexDF64},
        rdiag::FSVec{ComplexDF64},
        β::FSVec{DoubleF64},
    )::Nothing
    m, n = size(J)
    (m >= n && length(col) >= m && length(rdiag) >= n && length(β) >= n) ||
        throw_linalg_dim_mismatch()
    @inbounds begin
        for k in 1:n
            s = zero(ComplexDF64)
            for i in k:m
                s += conj(J[i, k]) * col[i]
            end
            s *= β[k]
            for i in k:m
                col[i] -= s * J[i, k]
            end
        end
        for i in n:-1:1
            for j in (i + 1):n
                col[i] -= J[i, j] * col[j]
            end
            col[i] /= rdiag[i]
        end
    end
    return nothing
end

struct ExtendedLinearWorkspace
    A::FSMat{ComplexDF64}
    factors::FSMat{ComplexDF64}
    residual::FSVec{ComplexDF64}
    correction::FSVec{ComplexDF64}
    pivots::Vector{Int}
end

function ExtendedLinearWorkspace(n::Int)::ExtendedLinearWorkspace
    return ExtendedLinearWorkspace(
        FSMat{ComplexDF64}(zeros(ComplexDF64, n, n)),
        FSMat{ComplexDF64}(zeros(ComplexDF64, n, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        zeros(Int, n),
    )
end

function extended_factorize!(W::ExtendedLinearWorkspace)::Bool
    copyto!(W.factors, W.A)
    return dd_lu_factor!(W.factors, W.pivots)
end

function extended_ldiv!(W::ExtendedLinearWorkspace)::Bool
    n = length(W.correction)
    copyto!(W.correction, W.residual)
    dd_lu_solve!(W.correction, W.factors, W.pivots)
    all(isfinite, W.correction) || return false
    tol = 1.0e-25
    @inbounds for i in 1:n
        res = -W.residual[i]
        scale = dd_abs(W.residual[i])
        for j in 1:n
            term = W.A[i, j] * W.correction[j]
            res += term
            scale += dd_abs(term)
        end
        dd_abs(res) <= tol * scale || return false
    end
    return true
end
