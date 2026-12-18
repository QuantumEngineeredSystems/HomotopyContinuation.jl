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
    if m == n && 3 <= n <= 8
        n == 3 ? residual_small_mem!(Val(3), rmem, Amem, xmem, bmem) :
            n == 4 ? residual_small_mem!(Val(4), rmem, Amem, xmem, bmem) :
            n == 5 ? residual_small_mem!(Val(5), rmem, Amem, xmem, bmem) :
            n == 6 ? residual_small_mem!(Val(6), rmem, Amem, xmem, bmem) :
            n == 7 ? residual_small_mem!(Val(7), rmem, Amem, xmem, bmem) :
            residual_small_mem!(Val(8), rmem, Amem, xmem, bmem)
        return r
    end
    if m * n >= 1024 && n >= 16 && rmem !== xmem && rmem !== bmem
        LA.BLAS.gemv!('N', one(ComplexF64), A, x, zero(ComplexF64), r)
        @inbounds @simd ivdep for i in 1:m
            rmem[i] -= bmem[i]
        end
        return r
    end
    if n == 0
        @inbounds @simd for i in 1:m
            rmem[i] = -bmem[i]
        end
        return r
    end
    @inbounds begin
        if n == 1
            x1r, x1i = reim(xmem[1])
            @simd ivdep for i in 1:m
                ar, ai = reim(Amem[i])
                br, bi = reim(bmem[i])
                rmem[i] = complex(
                    muladd(ar, x1r, -(ai * x1i)) - br,
                    muladd(ar, x1i, ai * x1r) - bi,
                )
            end
            return r
        end
        x1r, x1i = reim(xmem[1])
        x2r, x2i = reim(xmem[2])
        if n == 2
            @simd ivdep for i in 1:m
                a1r, a1i = reim(Amem[i])
                a2r, a2i = reim(Amem[m + i])
                br, bi = reim(bmem[i])
                s1r = muladd(a1r, x1r, -(a1i * x1i))
                s1i = muladd(a1r, x1i, a1i * x1r)
                sr = muladd(a2r, x2r, muladd(-a2i, x2i, s1r))
                si = muladd(a2r, x2i, muladd(a2i, x2r, s1i))
                rmem[i] = complex(sr - br, si - bi)
            end
            return r
        end
        @simd ivdep for i in 1:m
            a1r, a1i = reim(Amem[i])
            a2r, a2i = reim(Amem[m + i])
            s1r = muladd(a1r, x1r, -(a1i * x1i))
            s1i = muladd(a1r, x1i, a1i * x1r)
            rmem[i] = complex(
                muladd(a2r, x2r, muladd(-a2i, x2i, s1r)),
                muladd(a2r, x2i, muladd(a2i, x2r, s1i)),
            )
        end
        j = 3
        while j < n
            xjr, xji = reim(xmem[j])
            xkr, xki = reim(xmem[j + 1])
            col_j = (j - 1) * m
            col_k = j * m
            @simd ivdep for i in 1:m
                ajr, aji = reim(Amem[col_j + i])
                akr, aki = reim(Amem[col_k + i])
                rr, ri = reim(rmem[i])
                sr = muladd(ajr, xjr, muladd(-aji, xji, rr))
                si = muladd(ajr, xji, muladd(aji, xjr, ri))
                rmem[i] = complex(
                    muladd(akr, xkr, muladd(-aki, xki, sr)),
                    muladd(akr, xki, muladd(aki, xkr, si)),
                )
            end
            j += 2
        end
        if j == n
            xnr, xni = reim(xmem[n])
            col_n = (n - 1) * m
            @simd ivdep for i in 1:m
                anr, ani = reim(Amem[col_n + i])
                rr, ri = reim(rmem[i])
                br, bi = reim(bmem[i])
                sr = muladd(anr, xnr, muladd(-ani, xni, rr))
                si = muladd(anr, xni, muladd(ani, xnr, ri))
                rmem[i] = complex(sr - br, si - bi)
            end
        else
            @simd ivdep for i in 1:m
                rr, ri = reim(rmem[i])
                br, bi = reim(bmem[i])
                rmem[i] = complex(rr - br, ri - bi)
            end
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

@inline function eft_quick_two_sum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    return (s, b - (s - a))
end

@inline function eft_two_sum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    v = s - a
    return (s, (a - (s - v)) + (b - v))
end

@inline function eft_two_prod(a::Float64, b::Float64)::Tuple{Float64, Float64}
    p = a * b
    return (p, fma(a, b, -p))
end

# Accumulate `A * x - b` in double-double precision from `ComplexF64` inputs directly,
# using `fma`-based `two_prod` and split SoA accumulators so inner loops vectorize.
function residual_df64!(
        r::FSVec{ComplexF64},
        A::FSMat{ComplexF64},
        x::AbstractVector{ComplexF64},
        b::AbstractVector{ComplexF64},
        rhi::Memory{Float64},
        rlo::Memory{Float64},
        ihi::Memory{Float64},
        ilo::Memory{Float64},
    )::FSVec{ComplexF64}
    m, n = size(A)
    (length(r) == m && length(b) == m && length(x) == n) || throw_linalg_dim_mismatch()
    rmem = r.mem
    Amem = A.mem
    if n == 0
        @inbounds begin
            i = 0
            for bi in b
                i += 1
                rmem[i] = -bi
            end
        end
        return r
    end
    @inbounds begin
        x_idx = firstindex(x)
        x1 = x[x_idx]
        x1r, x1i = reim(x1)
        @simd ivdep for i in 1:m
            ar, ai = reim(Amem[i])
            p1, e1 = eft_two_prod(ar, x1r)
            p2, e2 = eft_two_prod(-ai, x1i)
            sr, err_r = eft_two_sum(p1, p2)
            rhi[i], rlo[i] = eft_quick_two_sum(sr, (e1 + e2) + err_r)

            q1, f1 = eft_two_prod(ar, x1i)
            q2, f2 = eft_two_prod(ai, x1r)
            si, err_i = eft_two_sum(q1, q2)
            ihi[i], ilo[i] = eft_quick_two_sum(si, (f1 + f2) + err_i)
        end
        for j in 2:n
            x_idx += 1
            xj = x[x_idx]
            xjr, xji = reim(xj)
            col = (j - 1) * m
            @simd ivdep for i in 1:m
                ar, ai = reim(Amem[col + i])
                p1, e1 = eft_two_prod(ar, xjr)
                s1, err1 = eft_two_sum(rhi[i], p1)
                sh1, sl1 = eft_quick_two_sum(s1, (rlo[i] + e1) + err1)
                p2, e2 = eft_two_prod(-ai, xji)
                s2, err2 = eft_two_sum(sh1, p2)
                rhi[i], rlo[i] = eft_quick_two_sum(s2, (sl1 + e2) + err2)

                q1, f1 = eft_two_prod(ar, xji)
                t1, ferr1 = eft_two_sum(ihi[i], q1)
                th1, tl1 = eft_quick_two_sum(t1, (ilo[i] + f1) + ferr1)
                q2, f2 = eft_two_prod(ai, xjr)
                t2, ferr2 = eft_two_sum(th1, q2)
                ihi[i], ilo[i] = eft_quick_two_sum(t2, (tl1 + f2) + ferr2)
            end
        end
        if b isa FSVec{ComplexF64}
            bmem = b.mem
            @simd ivdep for i in 1:m
                br, bi = reim(bmem[i])
                sr, err_r = eft_two_sum(rhi[i], -br)
                si, err_i = eft_two_sum(ihi[i], -bi)
                rmem[i] = complex(sr + (rlo[i] + err_r), si + (ilo[i] + err_i))
            end
        else
            i = 0
            for bk in b
                i += 1
                br, bi = reim(bk)
                sr, err_r = eft_two_sum(rhi[i], -br)
                si, err_i = eft_two_sum(ihi[i], -bi)
                rmem[i] = complex(sr + (rlo[i] + err_r), si + (ilo[i] + err_i))
            end
        end
    end
    return r
end
function refinement_step!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64},
        norm::Union{WeightedNorm, InfNorm},
        extended::Bool,
    )::Float64
    if extended
        residual_df64!(
            M.r, M.A, x, b, M.res_re_hi, M.res_re_lo, M.res_im_hi, M.res_im_lo,
        )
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

@inline function refinement_step_with_norm!(
        x::FSVec{ComplexF64},
        M::MatrixWorkspace,
        b::FSVec{ComplexF64},
        norm::WeightedNorm,
    )::Tuple{Float64, Float64}
    residual!(M.r, M.A, x, b)
    LA.ldiv!(M.δx, M, M.r)
    xmem = x.mem
    δxmem = M.δx.mem
    n = length(x)
    @inbounds @simd for i in 1:n
        xmem[i] -= δxmem[i]
    end
    norm_x = norm(x)
    norm_δx = norm(M.δx)
    δ = iszero(norm_x) ? norm_δx : norm_δx / norm_x
    return (δ, norm_x)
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

function iterative_refinement!(
        x::AbstractVector{ComplexF64},
        M::MatrixWorkspace,
        b::AbstractVector{ComplexF64};
        tol::Float64 = sqrt(eps()),
        max_iters::Int = 3,
    )
    return iterative_refinement!(x, M, b, InfNorm(), tol, max_iters)
end
