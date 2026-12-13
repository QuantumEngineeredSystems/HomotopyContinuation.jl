const LA = LinearAlgebra

const QRFact = LA.QR{ComplexF64, Matrix{ComplexF64}, Vector{ComplexF64}}

"""
    MatrixWorkspace(m::Integer, n::Integer)

Workspace for repeatedly solving a square (`m == n`) or overdetermined (`m > n`)
complex linear system `Ax = b`. Set the entries with `WS[i, j] = aᵢⱼ` or
`copyto!(WS, A)`, call [`updated!`](@ref) after changing them, and solve with
`LinearAlgebra.ldiv!(x, WS, b)`, which factorizes on first use: LU for square
systems and least squares by QR otherwise. `LinearAlgebra.cond(WS)` estimates
the condition number in the infinity norm.

The LU pivoting and triangular solves form squared magnitudes of pivots without
rescaling, so matrix entries should lie roughly between `1e-150` and `1e150` in
magnitude (well inside `sqrt(floatmin(Float64))` to `sqrt(floatmax(Float64))`).
Outside that band, rescale the system or apply [`skeel_row_scaling!`](@ref) and
[`apply_row_scaling!`](@ref) before factorizing.
"""
mutable struct MatrixWorkspace <: AbstractMatrix{ComplexF64}
    const A::FSMat{ComplexF64}
    factorized::Bool
    lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}
    const inv_diag::FSVec{ComplexF64}
    qr::QRFact
    const qr_x::FSVec{ComplexF64}
    const row_scaling::FSVec{Float64}
    scaled::Bool
    const x̄::FSVec{ComplexDF64}
    const r::FSVec{ComplexF64}
    const r̄::FSVec{ComplexDF64}
    const δx::FSVec{ComplexF64}
    const inf_norm_est_work::FSVec{ComplexF64}
    const inf_norm_est_rwork::FSVec{Float64}
end

function MatrixWorkspace(m::Integer, n::Integer)::MatrixWorkspace
    A = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    return make_matrix_workspace(A, m, n)
end

function make_matrix_workspace(
        A::FSMat{ComplexF64}, m::Int, n::Int,
    )::MatrixWorkspace
    m >= n || throw(ArgumentError("Expected m >= n, got m=$m, n=$n"))

    row_scaling = FSVec{Float64}(ones(m))

    ipiv = zeros(Int64, m)
    lu = LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}(copy(A), ipiv, 0)
    inv_diag = FSVec{ComplexF64}(zeros(ComplexF64, m == n ? n : 0))

    # A plain Matrix, since `qr!` on an FSMat returns a QRCompactWY.
    qr_factors = m == n ? Matrix{ComplexF64}(undef, 0, 0) :
        copyto!(Matrix{ComplexF64}(undef, m, n), A)
    qr = LA.QR(qr_factors, Vector{ComplexF64}(undef, size(qr_factors, 2)))
    qr_x = FSVec{ComplexF64}(Vector{ComplexF64}(undef, m == n ? 0 : n))

    r = FSVec{ComplexF64}(zeros(ComplexF64, m))
    r̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, m))
    x̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, n))
    δx = FSVec{ComplexF64}(zeros(ComplexF64, n))
    inf_norm_est_work = FSVec{ComplexF64}(Vector{ComplexF64}(undef, n))
    inf_norm_est_rwork = FSVec{Float64}(Vector{Float64}(undef, n))

    return MatrixWorkspace(
        A, false, lu, inv_diag, qr, qr_x, row_scaling, false,
        x̄, r, r̄, δx, inf_norm_est_work, inf_norm_est_rwork,
    )
end

Base.size(MW::MatrixWorkspace) = size(MW.A)

Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer) =
    getindex(MW.A, i)
Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer, j::Integer) =
    getindex(MW.A, i, j)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer) =
    setindex!(MW.A, x, i)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer, j::Integer) =
    setindex!(MW.A, x, i, j)
# `copyto!` is not overloaded for MatrixWorkspace to avoid SparseArrays ambiguities.

"""
    updated!(WS::MatrixWorkspace) -> WS

Mark the entries of `WS` as changed, so the next solve refactorizes.
"""
function updated!(MW::MatrixWorkspace)
    MW.factorized = false
    MW.scaled = false
    return MW
end

"""
    factorize!(WS::MatrixWorkspace) -> WS

Factorize `WS` in place: LU if it is square, QR if it is overdetermined. Does
nothing if `WS` is already factorized and unchanged since.
"""
function factorize!(WS::MatrixWorkspace)
    WS.factorized && return WS
    m, n = size(WS)
    if m == n
        Amem = WS.A.mem
        Lmem = WS.lu.factors.mem
        if WS.scaled
            d = WS.row_scaling.mem
            @inbounds for j in 1:n
                col = (j - 1) * m
                @simd for i in 1:m
                    Lmem[col + i] = Amem[col + i] * d[i]
                end
            end
        else
            @inbounds copyto!(Lmem, Amem)
        end
        lu_mem!(Lmem, m, n, WS.lu.ipiv, WS.inv_diag.mem)
    else
        # Explicit element copy to avoid unaliascopy in Matrix←FSMat copyto!
        @inbounds for j in 1:n, i in 1:m
            WS.qr.factors[i, j] = WS.A[i, j]
        end
        qr!(WS.qr)
    end
    WS.factorized = true
    return WS
end

# Pivots on `abs2` and scales column entries by `op_inv(Akk)`,
# which uses the windowed reciprocal inside `[2^-996, 2^996)` and `Base.inv` outside it.
function lu_mem!(
        A::Memory{ComplexF64},
        m::Int,
        n::Int,
        ipiv::Vector{Int64},
        inv_diag::Memory{ComplexF64},
    )
    minmn = min(m, n)
    @inbounds for k in 1:minmn
        col_k = (k - 1) * m
        kp = k
        amax = abs2(A[col_k + k])
        for i in (k + 1):m
            absi = abs2(A[col_k + i])
            if absi > amax
                kp = i
                amax = absi
            end
        end
        ipiv[k] = kp

        if !iszero(amax)
            if k != kp
                col = 0
                for _ in 1:n
                    tmp = A[col + k]
                    A[col + k] = A[col + kp]
                    A[col + kp] = tmp
                    col += m
                end
            end
            inv_Akk = op_inv(A[col_k + k])
            inv_diag[k] = inv_Akk
            @simd for i in (k + 1):m
                A[col_k + i] *= inv_Akk
            end
            for j in (k + 1):n
                col_j = (j - 1) * m
                A_kj = A[col_j + k]
                @simd for i in (k + 1):m
                    A[col_j + i] -= A[col_k + i] * A_kj
                end
            end
        else
            inv_diag[k] = op_inv(A[col_k + k])
        end
    end
    return A
end

function lu!(
        A::FSMat{ComplexF64},
        ipiv::Vector{Int64},
        inv_diag::FSVec{ComplexF64},
    )
    m, n = size(A)
    lu_mem!(A.mem, m, n, ipiv, inv_diag.mem)
    return A
end

function lu!(
        A::AbstractMatrix{ComplexF64},
        ipiv::Vector{Int64},
        inv_diag::FSVec{ComplexF64},
    )
    m, n = size(A)
    minmn = min(m, n)
    @inbounds begin
        for k in 1:minmn
            kp = k
            amax = abs2(A[k, k])
            for i in (k + 1):m
                absi = abs2(A[i, k])
                kp, amax = ifelse(absi > amax, (i, absi), (kp, amax))
            end
            ipiv[k] = kp

            if !iszero(amax)
                if k != kp
                    for i in 1:n
                        tmp = A[k, i]
                        A[k, i] = A[kp, i]
                        A[kp, i] = tmp
                    end
                end
                inv_Akk = op_inv(A[k, k])
                inv_diag[k] = inv_Akk
                for i in (k + 1):m
                    A[i, k] *= inv_Akk
                end
            else
                inv_diag[k] = op_inv(A[k, k])
            end
            for j in (k + 1):n
                A_kj = A[k, j]
                for i in (k + 1):m
                    A[i, j] -= A[i, k] * A_kj
                end
            end
        end
    end
    return A
end

# `@fastmath` division by ξ1 forms |ξ1|², valid for 1e-150 < ‖x‖ < 1e150 since
# |ξ1| ∈ [‖x‖, 2‖x‖]; other columns scale by one reciprocal of ξ1 / ‖x‖, as zlarfg.

@inline function reflector!(x::AbstractVector{ComplexF64})
    n = length(x)
    @inbounds begin
        ξ1 = x[1]
        normu = EuclideanNorm()(x)
        if iszero(normu)
            return zero(ComplexF64)
        end
        ν = copysign(normu, real(ξ1))
        ξ1 += ν
        x[1] = -ν
        if 1.0e-150 < normu < 1.0e150
            for i in 2:n
                @fastmath x[i] = x[i] / ξ1
            end
        else
            w = ξ1 / normu
            ξ1⁻¹ = conj(w) / (abs2(w) * normu)
            for i in 2:n
                x[i] *= ξ1⁻¹
            end
        end
    end
    return ξ1 / ν
end

@inline function reflectorApply!(
        x::AbstractVector{ComplexF64}, τ::ComplexF64, A::StridedMatrix{ComplexF64},
    )
    m, n = size(A)
    @inbounds begin
        for j in 1:n
            vAj = A[1, j]
            for i in 2:m
                vAj += x[i]' * A[i, j]
            end

            vAj = conj(τ) * vAj

            A[1, j] -= vAj
            for i in 2:m
                A[i, j] -= x[i] * vAj
            end
        end
    end
    return A
end

@noinline function qr!(qr::LA.QR{ComplexF64})
    A = qr.factors
    τ = qr.τ
    m, n = size(A)
    for k in 1:min(m, n)
        x = view(A, k:m, k)
        τk = reflector!(x)
        τ[k] = τk
        reflectorApply!(x, τk, view(A, k:m, (k + 1):n))
    end
    return qr
end

@inline function forward_ipiv!(LU::LA.LU, b::AbstractVector)
    ipiv = LU.ipiv
    @inbounds for i in 1:length(ipiv)
        p = ipiv[i]
        if i != p
            b[i], b[p] = b[p], b[i]
        end
    end
    return b
end

@inline function inverse_ipiv!(LU::LA.LU, b::AbstractVector)
    ipiv = LU.ipiv
    i = length(ipiv)
    @inbounds while i >= 1
        p = ipiv[i]
        if i != p
            b[i], b[p] = b[p], b[i]
        end
        i -= 1
    end
    return b
end

@inline function ldiv_upper!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    j = length(x)
    @inbounds while j >= 1
        xj = x[j] = b[j] * op_inv(A[j, j])
        for i in 1:(j - 1)
            b[i] -= A[i, j] * xj
        end
        j -= 1
    end
    return b
end

@inline function ldiv_upper_inv_diag!(
        A::AbstractMatrix{ComplexF64},
        inv_diag::FSVec{ComplexF64},
        b::AbstractVector{ComplexF64},
    )
    j = length(b)
    @inbounds while j >= 1
        xj = b[j] = b[j] * inv_diag[j]
        for i in 1:(j - 1)
            b[i] -= A[i, j] * xj
        end
        j -= 1
    end
    return b
end

@inline function ldiv_unit_lower!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = length(x)
    @inbounds for j in 1:n
        xj = x[j] = b[j]
        for i in (j + 1):n
            b[i] -= A[i, j] * xj
        end
    end
    return x
end

@inline function lu_ldiv_mem!(
        x::Memory{ComplexF64},
        L::Memory{ComplexF64},
        ipiv::Vector{Int64},
        inv_diag::Memory{ComplexF64},
        b::Memory{ComplexF64},
        n::Int,
    )
    x === b || @inbounds copyto!(x, 1, b, 1, n)
    @inbounds for i in 1:n
        p = ipiv[i]
        if i != p
            x[i], x[p] = x[p], x[i]
        end
    end
    @inbounds for j in 1:n
        xj = x[j]
        col_j = (j - 1) * n
        @simd for i in (j + 1):n
            x[i] -= L[col_j + i] * xj
        end
    end
    j = n
    @inbounds while j >= 1
        col_j = (j - 1) * n
        xj = x[j] = x[j] * inv_diag[j]
        @simd for i in 1:(j - 1)
            x[i] -= L[col_j + i] * xj
        end
        j -= 1
    end
    return x
end

function lu_ldiv!(
        x::AbstractVector{ComplexF64}, LU::LA.LU, b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    forward_ipiv!(LU, x)
    ldiv_unit_lower!(LU.factors, x)
    ldiv_upper!(LU.factors, x)
    return x
end

function lu_ldiv!(
        x::AbstractVector{ComplexF64},
        LU::LA.LU,
        inv_diag::FSVec{ComplexF64},
        b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    forward_ipiv!(LU, x)
    ldiv_unit_lower!(LU.factors, x)
    ldiv_upper_inv_diag!(LU.factors, inv_diag, x)
    return x
end

function lmul_Q_adj!(A::LA.QR{ComplexF64}, b::AbstractVector{ComplexF64})
    mA, nA = size(A.factors)
    mB = length(b)
    Afactors = A.factors
    @inbounds begin
        for k in 1:min(mA, nA)
            vBj = b[k]
            for i in (k + 1):mB
                vBj += conj(Afactors[i, k]) * b[i]
            end
            vBj = conj(A.τ[k]) * vBj
            b[k] -= vBj
            for i in (k + 1):mB
                b[i] -= Afactors[i, k] * vBj
            end
        end
    end
    return b
end

@noinline function qr_ldiv!(
        x::AbstractVector{ComplexF64}, QR::LA.QR{ComplexF64}, b::AbstractVector{ComplexF64},
    )
    # overwrites b; assumes QR is a tall matrix
    lmul_Q_adj!(QR, b)
    @inbounds for i in 1:length(x)
        x[i] = b[i]
    end
    ldiv_upper!(QR.factors, x)
    return x
end

@noinline throw_linalg_dim_mismatch() =
    throw(DimensionMismatch("workspace and vector dimensions do not match"))

function LA.ldiv!(
        x::FSVec{ComplexF64}, WS::MatrixWorkspace, b::FSVec{ComplexF64},
    )
    m, n = size(WS)
    (length(x) == n && length(b) == m) || throw_linalg_dim_mismatch()
    if (m, n) == (1, 1)
        @inbounds x.mem[1] = b.mem[1] / WS.A.mem[1]
        return x
    end
    WS.factorized || factorize!(WS)
    if m == n
        xmem = x.mem
        bmem = b.mem
        if WS.scaled
            d = WS.row_scaling.mem
            @inbounds @simd for i in 1:n
                xmem[i] = d[i] * bmem[i]
            end
            lu_ldiv_mem!(xmem, WS.lu.factors.mem, WS.lu.ipiv, WS.inv_diag.mem, xmem, n)
        else
            lu_ldiv_mem!(xmem, WS.lu.factors.mem, WS.lu.ipiv, WS.inv_diag.mem, bmem, n)
        end
    else
        copyto!(WS.r, b)
        qr_ldiv!(WS.qr_x, WS.qr, WS.r)
        @inbounds copyto!(x.mem, 1, WS.qr_x.mem, 1, n)
    end
    return x
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, WS::MatrixWorkspace, b::AbstractVector{ComplexF64},
    )
    m, n = size(WS)
    if (m, n) == (1, 1)
        @inbounds x[1] = b[1] / WS[1, 1]
        return x
    end
    WS.factorized || factorize!(WS)
    if m == n
        if WS.scaled
            @inbounds for i in eachindex(x, b)
                x[i] = WS.row_scaling[i] * b[i]
            end
            lu_ldiv!(x, WS.lu, WS.inv_diag, x)
        else
            lu_ldiv!(x, WS.lu, WS.inv_diag, b)
        end
    else
        copyto!(WS.r, b)
        qr_ldiv!(WS.qr_x, WS.qr, WS.r)
        @inbounds for i in eachindex(x, WS.qr_x)
            x[i] = WS.qr_x[i]
        end
    end
    return x
end

@inline function ldiv_adj_unit_lower!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = length(x)
    @inbounds for j in n:-1:1
        z = b[j]
        for i in n:-1:(j + 1)
            z -= conj(A[i, j]) * x[i]
        end
        x[j] = z
    end
    return x
end

@inline function ldiv_adj_upper!(
        A::AbstractMatrix{ComplexF64}, b::AbstractVector{ComplexF64},
        x::AbstractVector{ComplexF64} = b,
    )
    n = length(x)
    @inbounds for j in 1:n
        z = b[j]
        for i in 1:(j - 1)
            z -= conj(A[i, j]) * x[i]
        end
        x[j] = z * op_inv(conj(A[j, j]))
    end
    return x
end

function lu_ldiv_adj!(
        x::AbstractVector{ComplexF64}, LU::LA.LU, b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    ldiv_adj_upper!(LU.factors, x)
    ldiv_adj_unit_lower!(LU.factors, x)
    inverse_ipiv!(LU, x)
    return x
end

@inline function fast_frexp_exp(x::Float64)::Int
    iszero(x) && return 0
    bits = reinterpret(UInt64, x)
    e = Int((bits >> 52) & 0x07ff)
    e > 0 && return e - 1022
    return -1021 - (leading_zeros(bits & 0x000f_ffff_ffff_ffff) - 11)
end

@inline function fast_exp2_int(e::Int)::Float64
    -1022 <= e <= 1023 && return reinterpret(Float64, UInt64(e + 1023) << 52)
    -1074 <= e < -1022 && return reinterpret(Float64, UInt64(1) << (e + 1074))
    return e > 1023 ? Inf : 0.0
end

"""
    skeel_row_scaling!(d, A, c, scaling_threshold = -30.0)

Compute optimal scaling factors `d` for the matrix `A` following Skeel (1979)
if `c` is approximately of the order of the solution of the linear system
of interest. The scaling factors are rounded to powers of 2.
A row whose weighted sum is more than `-scaling_threshold` binary orders below
the largest one is scaled by that bound rather than by its own sum, so a
near-zero row is never amplified. The result depends only on the ratios between
the row sums, not on the overall magnitude of `A`.
"""
function skeel_row_scaling!(
        d::FSVec{Float64},
        A::FSMat{ComplexF64},
        c::FSVec{Float64},
        scaling_threshold::Float64 = -30.0,
    )
    n = length(c)
    (length(d) == n && size(A) == (n, n)) || throw_linalg_dim_mismatch()
    dmem = d.mem
    Amem = A.mem
    cmem = c.mem
    @inbounds for i in 1:n
        dmem[i] = 0.0
    end
    @inbounds for j in 1:n
        cj = cmem[j]
        col_j = (j - 1) * n
        @simd for i in 1:n
            dmem[i] += fast_abs(Amem[col_j + i]) * cj
        end
    end

    dmax = n > 0 ? @inbounds(dmem[1]) : 0.0
    @inbounds for i in 2:n
        dmax = max(dmax, dmem[i])
    end
    if isfinite(dmax) && isinteger(scaling_threshold) &&
            typemin(Int) ÷ 2 < scaling_threshold < typemax(Int) ÷ 2
        s_int = Int(scaling_threshold) + fast_frexp_exp(dmax)
        @inbounds for i in 1:n
            di = dmem[i]
            dmem[i] = isfinite(di) ? fast_exp2_int(-max(fast_frexp_exp(di), s_int)) : exp2(-max(Float64(last(frexp(di))), Float64(s_int)))
        end
    else
        s = scaling_threshold + last(frexp(dmax))
        @inbounds for i in 1:n
            dmem[i] = exp2(-max(Float64(last(frexp(dmem[i]))), s))
        end
    end
    return d
end

function skeel_row_scaling!(
        d::AbstractVector{Float64},
        A::AbstractMatrix{ComplexF64},
        c::AbstractVector{Float64},
        scaling_threshold::Float64 = -30.0,
    )
    n = length(c)
    @inbounds fill!(d, zero(Float64))
    @inbounds for j in 1:n
        cj = c[j]
        for i in 1:n
            d[i] += fast_abs(A[i, j]) * cj
        end
    end

    # Exponents on both sides: `dmax` is a row sum, not a binary order.
    dmax = n > 0 ? @inbounds(d[1]) : 0.0
    @inbounds for i in 2:n
        dmax = max(dmax, d[i])
    end
    if isfinite(dmax) && isinteger(scaling_threshold) &&
            typemin(Int) ÷ 2 < scaling_threshold < typemax(Int) ÷ 2
        s_int = Int(scaling_threshold) + fast_frexp_exp(dmax)
        @inbounds for i in 1:n
            di = d[i]
            d[i] = isfinite(di) ? fast_exp2_int(-max(fast_frexp_exp(di), s_int)) : exp2(-max(Float64(last(frexp(di))), Float64(s_int)))
        end
    else
        s = scaling_threshold + last(frexp(dmax))
        @inbounds for i in 1:n
            d[i] = exp2(-max(Float64(last(frexp(d[i]))), s))
        end
    end

    return d
end

"""
    skeel_row_scaling!(W::MatrixWorkspace, c)

Convenience wrapper: compute Skeel row scaling for `W.A` and store in `W.row_scaling`.
"""
function skeel_row_scaling!(W::MatrixWorkspace, c::AbstractVector{Float64})
    skeel_row_scaling!(W.row_scaling, W.A, c)
    return W
end

"""
    apply_row_scaling!(W::MatrixWorkspace)

Enable the computed row scaling on `W` so the next factorization and solve use
the scaled rows.
"""
function apply_row_scaling!(W::MatrixWorkspace)
    W.scaled = true
    W.factorized = false
    return W
end

# `A * x` is summed from its first column before `b` is subtracted so cancelling
# columns of `A * x` do not absorb the low bits of `b` during iterative refinement.
function residual!(
        r::FSVec{ComplexF64},
        A::FSMat{ComplexF64},
        x::FSVec{ComplexF64},
        b::FSVec{ComplexF64},
    )
    m, n = size(A)
    (length(r) == m && length(b) == m && length(x) == n) || throw_linalg_dim_mismatch()
    rmem = r.mem
    Amem = A.mem
    xmem = x.mem
    bmem = b.mem
    if n == 0
        @inbounds @simd for i in 1:m
            rmem[i] = -bmem[i]
        end
        return r
    end
    @inbounds begin
        x1 = xmem[1]
        @simd for i in 1:m
            rmem[i] = Amem[i] * x1
        end
        for j in 2:n
            xj = xmem[j]
            col_j = (j - 1) * m
            @simd for i in 1:m
                rmem[i] += Amem[col_j + i] * xj
            end
        end
        @simd for i in 1:m
            rmem[i] -= bmem[i]
        end
    end
    return r
end

# `A` and `b` are converted entrywise, so the residual has the precision of `r`.
function residual!(
        r::AbstractVector{R},
        A::AbstractMatrix{S},
        x::AbstractVector{R},
        b::AbstractVector{S},
    ) where {R, S}
    m, n = size(A)
    (length(r) == m && length(b) == m && length(x) == n) || throw_linalg_dim_mismatch()
    if n == 0
        @inbounds for i in 1:m
            r[i] = -convert(R, b[i])
        end
        return r
    end
    @inbounds begin
        x1 = x[1]
        for i in 1:m
            r[i] = convert(R, A[i, 1]) * x1
        end
        for j in 2:n
            xj = x[j]
            for i in 1:m
                r[i] += convert(R, A[i, j]) * xj
            end
        end
        for i in 1:m
            r[i] -= convert(R, b[i])
        end
    end
    return r
end

@inline function copy_df64!(
        dst::AbstractVector{ComplexDF64},
        src::AbstractVector{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(dst, src)
        dst[i] = ComplexDF64(src[i])
    end
    return nothing
end

function refinement_step!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
        extended::Bool,
    )::Float64
    if extended
        copy_df64!(M.x̄, x)
        residual!(M.r̄, M.A, M.x̄, b)
        @inbounds for i in eachindex(M.r, M.r̄)
            M.r[i] = M.r̄[i]
        end
    else
        residual!(M.r, M.A, x, b)
    end
    LA.ldiv!(M.δx, M, M.r)
    @inbounds for i in eachindex(x)
        x[i] -= M.δx[i]
    end
    return relative_correction(M.δx, x, norm)
end

@inline function relative_correction(
        δx::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
    )::Float64
    norm_x = norm(x)
    return iszero(norm_x) ? norm(δx) : norm(δx) / norm_x
end

function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
        tol::Float64,
        max_iters::Int,
    )
    δ = refinement_step!(x, M, b, norm, true)
    isfinite(δ) || return (accuracy = δ, diverged = true)
    δ < tol && return (accuracy = δ, diverged = false)
    for _ in 2:max_iters
        δ′ = refinement_step!(x, M, b, norm, true)
        if δ′ < tol
            return (accuracy = δ′, diverged = false)
        elseif !(δ′ <= 0.5 * δ)
            return (accuracy = δ′, diverged = true)
        end
        δ = δ′
    end
    return (accuracy = δ, diverged = false)
end

function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::WeightedNorm;
        tol::Float64 = sqrt(eps()),
        max_iters::Int = 3,
    )
    return iterative_refinement!(x, M, b, norm, tol, max_iters)
end

"""
    iterative_refinement!(x, WS::MatrixWorkspace, b; tol = sqrt(eps()), max_iters = 3)

Improve an approximate solution `x` of `WS * x = b` in place by mixed-precision
iterative refinement, with residuals computed in double-double precision. Stops
once the relative correction in the infinity norm is below `tol`, when it stops
decreasing, or after `max_iters` rounds, and returns `(accuracy, diverged)`: the
last relative correction and whether the refinement stopped because it grew or
became non-finite.
"""
function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64};
        tol::Float64 = sqrt(eps()),
        max_iters::Int = 3,
    )
    return iterative_refinement!(x, M, b, InfNorm(), tol, max_iters)
end

@inline function norm_inf_real(x::AbstractVector{Float64})::Float64
    isempty(x) && return 0.0
    @inbounds m = abs(x[1])
    @inbounds for i in 2:length(x)
        xi = abs(x[i])
        xi > m && (m = xi)
    end
    return m
end

function inverse_inf_norm_est(WS::MatrixWorkspace)::Float64
    m, n = size(WS)
    m == n || return Inf
    WS.factorized || factorize!(WS)
    work = WS.inf_norm_est_work
    rwork = WS.inf_norm_est_rwork
    return if WS.scaled
        d = WS.row_scaling
        row_unscale = (v, i) -> v * @inbounds(d[i])
        higham_inverse_inf_norm_est(WS.lu, work, rwork, row_unscale, row_unscale, unscaled)
    else
        higham_inverse_inf_norm_est(WS.lu, work, rwork, unscaled, unscaled, unscaled)
    end
end

@inline unscaled(v, ::Int) = v
@inline unit_weight(::Int) = 1.0

# Higham (1988) lower-bound estimate of the infinity norm of a scaled inverse of `lu`.
function higham_inverse_inf_norm_est(
        lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}},
        work::FSVec{ComplexF64},
        rwork::FSVec{Float64},
        adj_scale::FA,
        fwd_scale::FF,
        col_unscale::FC,
    )::Float64 where {FA, FF, FC}
    n = size(lu.factors, 1)
    has_zero = false
    @inbounds for i in 1:n
        d = lu.factors[i, i]
        isnan(d) && return NaN
        iszero(d) && (has_zero = true)
    end
    has_zero && return Inf
    y = work
    z = work
    ξ = work
    x = rwork

    @inbounds for i in 1:n
        x[i] = col_unscale(inv(n), i)
    end

    @inbounds for i in 1:n
        y[i] = x[i]
    end
    lu_ldiv_adj!(y, lu, y)

    @inbounds for i in 1:n
        y[i] = adj_scale(y[i], i)
    end

    γ = sum(fast_abs, y)

    @inbounds for i in 1:n
        ay = fast_abs(y[i])
        ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] / ay
    end
    @inbounds for i in 1:n
        ξ[i] = fwd_scale(ξ[i], i)
    end

    lu_ldiv!(z, lu, ξ)

    @inbounds for i in 1:n
        x[i] = col_unscale(real(z[i]), i)
    end

    k = 2
    while true
        j = 1
        @inbounds max_xi = abs(x[1])
        @inbounds for i in 2:n
            abs_xi = abs(x[i])
            if abs_xi > max_xi
                j = i
                max_xi = abs_xi
            end
        end

        @inbounds for i in 1:n
            x[i] = zero(Float64)
        end
        @inbounds x[j] = col_unscale(one(Float64), j)

        @inbounds for i in 1:n
            y[i] = x[i]
        end
        lu_ldiv_adj!(y, lu, y)

        @inbounds for i in 1:n
            y[i] = adj_scale(y[i], i)
        end

        γ̄ = γ
        γ = sum(fast_abs, y)

        if γ ≤ γ̄
            γ = γ̄
            break
        end

        @inbounds for i in 1:n
            ay = fast_abs(y[i])
            ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] / ay
        end
        @inbounds for i in 1:n
            ξ[i] = fwd_scale(ξ[i], i)
        end

        lu_ldiv!(z, lu, ξ)

        @inbounds for i in 1:n
            x[i] = col_unscale(real(z[i]), i)
        end

        k += 1
        if @inbounds(x[j] == norm_inf_real(x)) || k > 2
            break
        end
    end

    return nanmin(γ, Inf)
end

function scaled_inverse_inf_norm_est(
        lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}},
        col_scaling::FSVec{Float64},
        lu_row_scaling::FSVec{Float64},
        factors_scaled::Bool,
        work::FSVec{ComplexF64},
        rwork::FSVec{Float64},
    )::Float64
    row_unscale = (v, i) -> v * (factors_scaled ? @inbounds(lu_row_scaling[i]) : 1.0)
    return higham_inverse_inf_norm_est(
        lu, work, rwork, row_unscale, row_unscale, (v, i) -> v / @inbounds(col_scaling[i]),
    )
end

# A NaN entry gives a NaN norm, since the IEEE `max` propagates it where
# `@fastmath max` may drop it.
function inf_norm_matrix(A::AbstractMatrix{ComplexF64}, col_weight::F)::Float64 where {F}
    m, n = size(A)
    norm_val = -Inf
    @inbounds for i in 1:m
        row_sum = 0.0
        for j in 1:n
            row_sum += fast_abs(A[i, j]) * col_weight(j)
        end
        norm_val = max(norm_val, row_sum)
    end
    return norm_val
end

"""
    LinearAlgebra.cond(WS::MatrixWorkspace)

Estimate the condition number of `WS` in the infinity norm. A NaN entry gives
NaN, as `LinearAlgebra.cond` does.
"""
function LA.cond(WS::MatrixWorkspace)
    m, n = size(WS)
    if m == n == 1
        a = WS.A[1, 1]
        isnan(a) && return NaN
        return iszero(a) ? Inf : 1.0
    end
    norm_A = inf_norm_matrix(WS.A, unit_weight)
    isnan(norm_A) && return NaN
    iszero(norm_A) && return Inf
    return norm_A * inverse_inf_norm_est(WS)
end

struct Jacobian
    workspace::MatrixWorkspace
    factorizations::Base.RefValue{Int}
    ldivs::Base.RefValue{Int}
end

Jacobian(workspace::MatrixWorkspace) = Jacobian(workspace, Ref(0), Ref(0))

function updated!(J::Jacobian)
    updated!(J.workspace)
    return J
end

function init!(J::Jacobian)
    J.factorizations[] = 0
    J.ldivs[] = 0
    return J
end

Base.size(J::Jacobian) = size(J.workspace)

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, J::Jacobian, b::AbstractVector{ComplexF64},
    )
    J.factorizations[] += Int(!J.workspace.factorized)
    LA.ldiv!(x, J.workspace, b)
    J.ldivs[] += 1
    return x
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64},
        J::Jacobian,
        b::AbstractVector{ComplexF64},
        w::WeightedNorm,
    )
    m, n = size(J.workspace)
    if m == n && !J.workspace.factorized
        skeel_row_scaling!(J.workspace, w.weights)
        apply_row_scaling!(J.workspace)
    end
    return LA.ldiv!(x, J, b)
end

LA.cond(J::Jacobian) = LA.cond(J.workspace)
