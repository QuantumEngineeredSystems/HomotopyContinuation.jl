# Outward-rounded interval norms, scalar/Rump BLAS-3 interval matrix multiplication,
# and Rump inverse-norm bounds.

"""
    RUMP_MUL_MIN

Minimum matrix dimension at which [`sqr_mul_rump!`](@ref) switches from scalar `muladd`
loops to BLAS-3 Rump midpoint-radius `gemm!`.
"""
const RUMP_MUL_MIN = 8

"""
    inf_norm_bound(A)

Rigorous upper bound on the operator `∞`-norm of an interval matrix `A` (real `Interval` or
complex `IComplex`). For `IComplex` rectangular intervals, includes the `√2` factor from
Breiding-Rose-Timme (`1.41422`) converting rectangular componentwise magnitudes to complex
moduli.
"""
function inf_norm_bound(A::AbstractMatrix{Interval{T}}) where {T}
    m, n = size(A)
    m == 0 && return zero(T)
    if T <: AbstractFloat
        bound = zero(T)
        @inbounds for i in 1:m
            s = zero(T)
            for j in 1:n
                s = s + mag(A[i, j])
                s = isfinite(s) ? nextfloat(s) : s
            end
            if isnan(s)
                return s
            elseif s > bound
                bound = s
            end
        end
        return bound
    end
    bound = zero(T)
    for i in 1:m
        bᵢ = Interval(zero(T))
        for j in 1:n
            bᵢ += mag(A[i, j])
        end
        bound = max(bound, mag(bᵢ))
    end
    return bound
end

function inf_norm_bound(A::AbstractMatrix{IComplex{T}}) where {T}
    m, n = size(A)
    m == 0 && return zero(T)
    if T <: AbstractFloat
        bound = zero(T)
        @inbounds for i in 1:m
            s = zero(T)
            for j in 1:n
                s = s + mag(A[i, j])
                s = isfinite(s) ? nextfloat(s) : s
            end
            if isnan(s)
                return s
            elseif s > bound
                bound = s
            end
        end
        prod = T(1.41422) * bound
        return isfinite(prod) ? nextfloat(prod) : prod
    end
    bound = zero(T)
    for i in 1:m
        bᵢ = Interval(zero(T))
        for j in 1:n
            bᵢ += mag(A[i, j])
        end
        bound = max(bound, mag(bᵢ))
    end
    return 1.41422 * bound
end

"""
    sqr_mul!(C, A, B)

Outward-rounded interval matrix-matrix or matrix-vector product `C = A * B` via `muladd`.
Works for real `IntervalF64`, complex `IComplexF64`, and mixed point-interval operands.
"""
function sqr_mul!(C::AbstractVecOrMat, A::AbstractMatrix, B::AbstractVecOrMat)
    m, kdim = size(A)
    fill!(C, zero(eltype(C)))
    @inbounds for j in 1:size(B, 2)
        for k in 1:kdim
            bkj = B[k, j]
            for i in 1:m
                C[i, j] = muladd(A[i, k], bkj, C[i, j])
            end
        end
    end
    return C
end

"""
    RumpRealWorkspace(n::Int, ncols::Int=n)

Preallocated `Float64` buffers for thread-safe, zero-allocation real BLAS-3 interval
multiplication `C (n×n) * B (n×ncols)` via [`sqr_mul_rump!`](@ref).
"""
struct RumpRealWorkspace
    C::Matrix{Float64}
    M::Matrix{Float64}
    R::Matrix{Float64}
    P::Matrix{Float64}
end

function RumpRealWorkspace(n::Int, ncols::Int = n)
    rm = n >= RUMP_MUL_MIN ? n : 0
    cm = n >= RUMP_MUL_MIN ? ncols : 0
    return RumpRealWorkspace(
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
    )
end

"""
    RumpComplexWorkspace(n::Int, ncols::Int=n)

Preallocated `Float64` buffers for thread-safe, zero-allocation complex BLAS-3 interval
multiplication `C (n×n) * B (n×ncols)` via [`sqr_mul_rump!`](@ref).
"""
struct RumpComplexWorkspace
    Cr::Matrix{Float64}
    Ci::Matrix{Float64}
    Mr::Matrix{Float64}
    Mi::Matrix{Float64}
    Rr::Matrix{Float64}
    Ri::Matrix{Float64}
    Pr::Matrix{Float64}
    Pi::Matrix{Float64}
end

function RumpComplexWorkspace(n::Int, ncols::Int = n)
    rm = n >= RUMP_MUL_MIN ? n : 0
    cm = n >= RUMP_MUL_MIN ? ncols : 0
    return RumpComplexWorkspace(
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
        Matrix{Float64}(undef, rm, cm),
    )
end

"""
    sqr_mul_rump!(M, C, B, ws)

Rigorous, thread-safe, zero-allocation Rump midpoint-radius BLAS-3 interval matrix multiply
`M = C * B` (without hardware rounding-mode switches). Supports real `Float64 × IntervalF64`
(2 `gemm!` calls via [`RumpRealWorkspace`](@ref)) and complex `ComplexF64 × IComplexF64`
(8 `gemm!` calls via [`RumpComplexWorkspace`](@ref)), including rectangular `B (n×p)`.
Falls back to scalar [`sqr_mul!`](@ref) for `n < RUMP_MUL_MIN` or non-finite entries.
"""
function sqr_mul_rump!(
        out::AbstractMatrix{IntervalF64},
        C::AbstractMatrix{Float64},
        B::AbstractMatrix{IntervalF64},
        ws::RumpRealWorkspace,
    )
    n = size(C, 1)
    p = size(B, 2)
    (n < RUMP_MUL_MIN || size(ws.C, 1) != n || size(ws.M, 2) != p) &&
        return sqr_mul!(out, C, B)

    Cbuf = ws.C
    Mbuf = ws.M
    Rbuf = ws.R
    Pbuf = ws.P

    @inbounds for j in 1:n, i in 1:n
        cij = C[i, j]
        isfinite(cij) || return sqr_mul!(out, C, B)
        Cbuf[i, j] = cij
    end
    @inbounds for j in 1:p, i in 1:n
        bij = B[i, j]
        m = mid(bij)
        r = rad(bij)
        (isfinite(m) && isfinite(r)) || return sqr_mul!(out, C, B)
        Mbuf[i, j] = m
        Rbuf[i, j] = r
    end

    # Midpoint product: P ≈ C * M
    BLAS.gemm!('N', 'N', 1.0, Cbuf, Mbuf, 0.0, Pbuf)

    # Fold midpoint roundoff γ_{n+1} * |M| into radii and take |C|.
    u = 0.5 * eps(Float64)
    np1u = Float64(n + 1) * u
    γ = nextfloat(np1u / (1.0 - np1u))
    @inbounds for j in 1:n, i in 1:n
        Cbuf[i, j] = abs(Cbuf[i, j])
    end
    @inbounds for j in 1:p, i in 1:n
        Rbuf[i, j] = nextfloat(Rbuf[i, j] + nextfloat(γ * abs(Mbuf[i, j])))
    end

    # Radius product: E = |C| * R_adj (stored in Mbuf)
    BLAS.gemm!('N', 'N', 1.0, Cbuf, Rbuf, 0.0, Mbuf)

    ϕ = nextfloat(1.0 + 2.0 * np1u)
    uf = Float64(2 * n + 4) * floatmin(Float64)
    @inbounds for j in 1:p, i in 1:n
        pv = Pbuf[i, j]
        err = nextfloat(ϕ * Mbuf[i, j] + uf)
        lo = prevfloat(pv - err)
        hi = nextfloat(pv + err)
        (isfinite(lo) && isfinite(hi)) || return sqr_mul!(out, C, B)
        out[i, j] = Interval(lo, hi)
    end
    return out
end

function sqr_mul_rump!(
        out::AbstractMatrix{IComplexF64},
        C::AbstractMatrix{ComplexF64},
        B::AbstractMatrix{IComplexF64},
        ws::RumpComplexWorkspace,
    )
    n = size(C, 1)
    p = size(B, 2)
    (n < RUMP_MUL_MIN || size(ws.Cr, 1) != n || size(ws.Mr, 2) != p) &&
        return sqr_mul!(out, C, B)

    Cr = ws.Cr
    Ci = ws.Ci
    Mr = ws.Mr
    Mi = ws.Mi
    Rr = ws.Rr
    Ri = ws.Ri
    Pr = ws.Pr
    Pi = ws.Pi

    @inbounds for j in 1:n, i in 1:n
        cij = C[i, j]
        cr, ci = real(cij), imag(cij)
        (isfinite(cr) && isfinite(ci)) || return sqr_mul!(out, C, B)
        Cr[i, j] = cr
        Ci[i, j] = ci
    end
    @inbounds for j in 1:p, i in 1:n
        bij = B[i, j]
        bre, bim = real(bij), imag(bij)
        mr, rr = mid(bre), rad(bre)
        mi, ri = mid(bim), rad(bim)
        (isfinite(mr) && isfinite(mi) && isfinite(rr) && isfinite(ri)) ||
            return sqr_mul!(out, C, B)
        Mr[i, j] = mr
        Mi[i, j] = mi
        Rr[i, j] = rr
        Ri[i, j] = ri
    end

    # Midpoint products: Pr ≈ Cr*Mr - Ci*Mi, Pi ≈ Cr*Mi + Ci*Mr
    BLAS.gemm!('N', 'N', 1.0, Cr, Mr, 0.0, Pr)
    BLAS.gemm!('N', 'N', -1.0, Ci, Mi, 1.0, Pr)
    BLAS.gemm!('N', 'N', 1.0, Cr, Mi, 0.0, Pi)
    BLAS.gemm!('N', 'N', 1.0, Ci, Mr, 1.0, Pi)

    # Fold midpoint roundoff γ_{2n+2} * |M| into radii (2n+2 covers any BLAS K-panel
    # or sequential beta=1.0 accumulation across both gemm! calls) and reuse Mr/Mi.
    u = 0.5 * eps(Float64)
    twonp2u = Float64(2 * n + 2) * u
    γ = nextfloat(twonp2u / (1.0 - twonp2u))
    @inbounds for j in 1:n, i in 1:n
        Cr[i, j] = abs(Cr[i, j])
        Ci[i, j] = abs(Ci[i, j])
    end
    @inbounds for j in 1:p, i in 1:n
        Rr[i, j] = nextfloat(Rr[i, j] + nextfloat(γ * abs(Mr[i, j])))
        Ri[i, j] = nextfloat(Ri[i, j] + nextfloat(γ * abs(Mi[i, j])))
    end

    # Radius products: Er = |Cr|*Sr + |Ci|*Si (into Mr), Ei = |Cr|*Si + |Ci|*Sr (into Mi)
    BLAS.gemm!('N', 'N', 1.0, Cr, Rr, 0.0, Mr)
    BLAS.gemm!('N', 'N', 1.0, Ci, Ri, 1.0, Mr)
    BLAS.gemm!('N', 'N', 1.0, Cr, Ri, 0.0, Mi)
    BLAS.gemm!('N', 'N', 1.0, Ci, Rr, 1.0, Mi)

    # Inflate by (1 - γ_{2n+2})^{-1} and gradual-underflow slack so round-to-nearest Er/Ei is an upper bound.
    ϕ = nextfloat(1.0 + 2.0 * twonp2u)
    uf = Float64(4 * n + 8) * floatmin(Float64)
    @inbounds for j in 1:p, i in 1:n
        pr = Pr[i, j]
        pi = Pi[i, j]
        er = nextfloat(ϕ * Mr[i, j] + uf)
        ei = nextfloat(ϕ * Mi[i, j] + uf)
        lo_r = prevfloat(pr - er)
        hi_r = nextfloat(pr + er)
        lo_i = prevfloat(pi - ei)
        hi_i = nextfloat(pi + ei)
        if !(isfinite(lo_r) && isfinite(hi_r) && isfinite(lo_i) && isfinite(hi_i))
            return sqr_mul!(out, C, B)
        end
        out[i, j] = IComplexF64(Interval(lo_r, hi_r), Interval(lo_i, hi_i))
    end
    return out
end

"""
    inverse_norm_bound(R::AbstractMatrix{Float64}, M::AbstractMatrix{IntervalF64};
                       work=Matrix{IntervalF64}(undef, size(M)),
                       rump_ws=nothing) -> Float64

Rigorous upper bound on `sup_{A in M} ||A^{-1}||_inf` using Rump's perturbation theorem:
if `q = inf_norm_bound(I - R * M) < 1`, every `A in M` is nonsingular and
`||A^{-1}||_inf <= ||R||_inf / (1 - q)`. Returns `Inf` when `q >= 1` or non-finite.
"""
function _finish_inverse_norm_bound(
        R::AbstractMatrix{Float64},
        work::Matrix{IntervalF64},
    )::Float64
    n = size(R, 1)
    @inbounds for i in 1:n
        work[i, i] = Interval(1.0, 1.0) - work[i, i]
    end
    q = inf_norm_bound(work)
    (isfinite(q) && q < 1.0) || return Inf
    r_norm = 0.0
    @inbounds for i in 1:n
        s = 0.0
        for j in 1:n
            s = nextfloat(s + abs(R[i, j]))
        end
        s > r_norm && (r_norm = s)
    end
    denom = prevfloat(1.0 - q)
    denom > 0.0 || return Inf
    return nextfloat(r_norm / denom)
end

function inverse_norm_bound(
        R::AbstractMatrix{Float64},
        M::AbstractMatrix{IntervalF64},
        work::Matrix{IntervalF64} = Matrix{IntervalF64}(undef, size(M)...),
    )::Float64
    sqr_mul!(work, R, M)
    return _finish_inverse_norm_bound(R, work)
end

function inverse_norm_bound(
        R::AbstractMatrix{Float64},
        M::AbstractMatrix{IntervalF64},
        work::Matrix{IntervalF64},
        rump_ws::RumpRealWorkspace,
    )::Float64
    sqr_mul_rump!(work, R, M, rump_ws)
    return _finish_inverse_norm_bound(R, work)
end
