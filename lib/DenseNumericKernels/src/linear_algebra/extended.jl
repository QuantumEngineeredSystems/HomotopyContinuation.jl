"""
    dd_abs(z::ComplexDF64) -> Float64

Fast `Float64` modulus of a `ComplexDF64` value, used for pivot selection and
scaling estimates.
"""
dd_abs(z::ComplexDF64)::Float64 = abs(ComplexF64(z))

"""
    dd_lu_factor!(J::FSMat{ComplexDF64}, piv::Vector{Int}) -> Bool

Compute an in-place partial-pivoting LU factorization of the square
`ComplexDF64` matrix `J`, recording row swaps in `piv`. Returns `false` on an
exact zero pivot.
"""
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

"""
    dd_lu_solve!(b::FSVec{ComplexDF64}, J::FSMat{ComplexDF64}, piv::Vector{Int}) -> Nothing

Solve a linear system in place on `b` using the LU factors `J` and pivot vector
`piv` produced by [`dd_lu_factor!`](@ref).
"""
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

"""
    ExtendedLinearWorkspace(n::Int)

Dense `ComplexDF64` storage for one `n × n` linear solve `A * c = r`. `A` is
kept intact for the termwise backward-error check in [`extended_ldiv!`](@ref).
"""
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

"""
    extended_factorize!(W::ExtendedLinearWorkspace) -> Bool

Copy `W.A` into `W.factors` and compute an in-place partial-pivoting LU
factorization in `ComplexDF64` precision. Returns `false` on an exact zero pivot.
"""
function extended_factorize!(W::ExtendedLinearWorkspace)::Bool
    copyto!(W.factors, W.A)
    return dd_lu_factor!(W.factors, W.pivots)
end

"""
    extended_ldiv!(W::ExtendedLinearWorkspace) -> Bool

Solve `W.A * c = W.residual` into `W.correction` using the factors from
[`extended_factorize!`](@ref). Returns `false` if the solution is non-finite or
fails the termwise backward-error check `|A * c - r|_i <= 1e-25 * (|r|_i + sum_j |A_ij c_j|)`.
"""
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
