# Rank-2 elimination halves trailing-submatrix traffic and wins for both even and
# odd sizes from n = 16 upward; blocked LAPACK `zgetrf!` wins from `LAPACK_LU_MIN`.
const SPLIT_LU_RANK2_MIN = 16

# A cached reciprocal is usable by multiplication only when finite and normal;
# subnormal or non-finite reciprocals mark `inv_re` with NaN to trigger exact division.
@inline valid_split_inv(ir::Float64, ii::Float64)::Bool =
    isfinite(ir) & isfinite(ii) &
    ((abs(ir) >= floatmin(Float64)) | (abs(ii) >= floatmin(Float64)))

@noinline function split_lu_pivot_slow_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        k::Int,
        n::Int,
        kp::Int,
        amax::Float64,
    )::Tuple{Bool, Bool}
    return @inbounds begin
        col_k = (k - 1) * n
        if iszero(amax) || !isfinite(amax)
            kp = k
            amax = hypot(R[col_k + k], I[col_k + k])
            if !isnan(amax)
                for i in (k + 1):n
                    a = hypot(R[col_k + i], I[col_k + i])
                    if a > amax || isnan(a)
                        kp = i
                        amax = a
                        isnan(a) && break
                    end
                end
            end
        end
        ipiv[k] = kp
        if iszero(amax)
            inv_re[k] = NaN
            inv_im[k] = NaN
            return (false, false)
        end
        if kp != k
            col = 0
            for _ in 1:n
                R[col + k], R[col + kp] = R[col + kp], R[col + k]
                I[col + k], I[col + kp] = I[col + kp], I[col + k]
                col += n
            end
        end
        pivot = complex(R[col_k + k], I[col_k + k])
        ir, ii = reim(op_inv(pivot))
        if valid_split_inv(ir, ii)
            inv_re[k] = ir
            inv_im[k] = ii
            @simd ivdep for i in (k + 1):n
                r = R[col_k + i]
                m = I[col_k + i]
                R[col_k + i] = muladd(r, ir, -(m * ii))
                I[col_k + i] = muladd(r, ii, m * ir)
            end
            return (true, true)
        else
            inv_re[k] = NaN
            inv_im[k] = NaN
            for i in (k + 1):n
                R[col_k + i], I[col_k + i] =
                    reim(complex(R[col_k + i], I[col_k + i]) / pivot)
            end
            return (true, false)
        end
    end
end

@inline function split_lu_pivot_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        k::Int,
        n::Int,
    )::Tuple{Bool, Bool}
    @inbounds begin
        col_k = (k - 1) * n
        kp = k
        rk = R[col_k + k]
        ik = I[col_k + k]
        amax = muladd(rk, rk, ik * ik)
        for i in (k + 1):n
            ri = R[col_k + i]
            ii_val = I[col_k + i]
            a = muladd(ri, ri, ii_val * ii_val)
            gt = a > amax
            kp = ifelse(gt, i, kp)
            amax = ifelse(gt, a, amax)
        end
        in_fast_window(amax) ||
            return split_lu_pivot_slow_mem!(R, I, ipiv, inv_re, inv_im, k, n, kp, amax)
        ipiv[k] = kp
        if kp != k
            col = 0
            for _ in 1:n
                R[col + k], R[col + kp] = R[col + kp], R[col + k]
                I[col + k], I[col + kp] = I[col + kp], I[col + k]
                col += n
            end
        end
        inv_d = inv(amax)
        ir = R[col_k + k] * inv_d
        ii = -I[col_k + k] * inv_d
        inv_re[k] = ir
        inv_im[k] = ii
        @simd ivdep for i in (k + 1):n
            r = R[col_k + i]
            m = I[col_k + i]
            R[col_k + i] = muladd(r, ir, -(m * ii))
            I[col_k + i] = muladd(r, ii, m * ir)
        end
        return (true, true)
    end
end

@inline function split_lu_update_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        j::Int,
        k::Int,
        n::Int,
    )
    @inbounds begin
        col_k = (k - 1) * n
        col_j = (j - 1) * n
        br = R[col_j + k]
        bi = I[col_j + k]
        @simd ivdep for i in (k + 1):n
            lr = R[col_k + i]
            li = I[col_k + i]
            R[col_j + i] = muladd(-lr, br, muladd(li, bi, R[col_j + i]))
            I[col_j + i] = muladd(-lr, bi, muladd(-li, br, I[col_j + i]))
        end
    end
    return nothing
end

function split_lu_rank1_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        n::Int,
    )::Bool
    all_valid = true
    @inbounds for k in 1:n
        ok, valid = split_lu_pivot_mem!(R, I, ipiv, inv_re, inv_im, k, n)
        all_valid &= valid
        ok || continue
        for j in (k + 1):n
            split_lu_update_mem!(R, I, j, k, n)
        end
    end
    return all_valid
end

function split_lu_rank2_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        n::Int,
    )::Bool
    all_valid = true
    k = 1
    @inbounds while k <= n
        ok1, v1 = split_lu_pivot_mem!(R, I, ipiv, inv_re, inv_im, k, n)
        all_valid &= v1
        k == n && break
        ok1 && split_lu_update_mem!(R, I, k + 1, k, n)
        ok2, v2 = split_lu_pivot_mem!(R, I, ipiv, inv_re, inv_im, k + 1, n)
        all_valid &= v2
        if ok1 && ok2
            col_k = (k - 1) * n
            col_k1 = k * n
            lr1 = R[col_k + k + 1]
            li1 = I[col_k + k + 1]
            for j in (k + 2):n
                col_j = (j - 1) * n
                br = R[col_j + k]
                bi = I[col_j + k]
                cr = muladd(-lr1, br, muladd(li1, bi, R[col_j + k + 1]))
                ci = muladd(-lr1, bi, muladd(-li1, br, I[col_j + k + 1]))
                R[col_j + k + 1] = cr
                I[col_j + k + 1] = ci
                @simd ivdep for i in (k + 2):n
                    lr = R[col_k + i]
                    li = I[col_k + i]
                    mr = R[col_k1 + i]
                    mi = I[col_k1 + i]
                    sr = muladd(-lr, br, muladd(li, bi, R[col_j + i]))
                    si = muladd(-lr, bi, muladd(-li, br, I[col_j + i]))
                    R[col_j + i] = muladd(-mr, cr, muladd(mi, ci, sr))
                    I[col_j + i] = muladd(-mr, ci, muladd(-mi, cr, si))
                end
            end
        else
            for j in (k + 2):n
                ok1 && split_lu_update_mem!(R, I, j, k, n)
            end
            for j in (k + 2):n
                ok2 && split_lu_update_mem!(R, I, j, k + 1, n)
            end
        end
        k += 2
    end
    return all_valid
end

# Separate real and imaginary arrays keep column updates contiguous for packed
# Float64 FMA vectorization without interleaved ComplexF64 register shuffles.
@generated function split_lu_small_mem!(
        ::Val{N},
        R::Memory{Float64},
        I::Memory{Float64},
        Amem::Memory{ComplexF64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        row_scaling::Memory{Float64},
        scaled::Bool,
    )::Bool where {N}
    r = [Symbol(:r_, i) for i in 1:N]
    m = [Symbol(:m_, i) for i in 1:N]
    d = [Symbol(:d_, i) for i in 1:N]
    p = [Symbol(:p_, k) for k in 1:(N - 1)]

    stmts = Expr[]
    for i in 1:N
        push!(stmts, :($(d[i]) = ifelse(scaled, row_scaling[$i], 1.0)))
    end

    for j in 1:N
        col_j = (j - 1) * N
        for i in 1:N
            z = Symbol(:z_, j, :_, i)
            push!(stmts, :($z = Amem[$(col_j + i)]))
            push!(stmts, :($(r[i]) = ifelse(scaled, real($z) * $(d[i]), real($z))))
            push!(stmts, :($(m[i]) = ifelse(scaled, imag($z) * $(d[i]), imag($z))))
        end

        for k in 1:(j - 1)
            pk = p[k]
            for cand in (k + 1):N
                sw = Symbol(:sw_, j, :_, k, :_, cand)
                rk_old = Symbol(:rko_, j, :_, k, :_, cand)
                rc_old = Symbol(:rco_, j, :_, k, :_, cand)
                mk_old = Symbol(:mko_, j, :_, k, :_, cand)
                mc_old = Symbol(:mco_, j, :_, k, :_, cand)
                push!(stmts, :($sw = $pk == $cand))
                push!(stmts, :($rk_old = $(r[k]); $rc_old = $(r[cand])))
                push!(stmts, :($(r[k]) = ifelse($sw, $rc_old, $rk_old)))
                push!(stmts, :($(r[cand]) = ifelse($sw, $rk_old, $rc_old)))
                push!(stmts, :($mk_old = $(m[k]); $mc_old = $(m[cand])))
                push!(stmts, :($(m[k]) = ifelse($sw, $mc_old, $mk_old)))
                push!(stmts, :($(m[cand]) = ifelse($sw, $mk_old, $mc_old)))
            end
        end

        for k in 1:(j - 1)
            col_k = (k - 1) * N
            rk = r[k]
            mk = m[k]
            for i in (k + 1):N
                lr = Symbol(:lr_, j, :_, k, :_, i)
                li = Symbol(:li_, j, :_, k, :_, i)
                push!(stmts, :($lr = R[$(col_k + i)]))
                push!(stmts, :($li = I[$(col_k + i)]))
                push!(stmts, :($(r[i]) = muladd(-$lr, $rk, muladd($li, $mk, $(r[i])))))
                push!(stmts, :($(m[i]) = muladd(-$lr, $mk, muladd(-$li, $rk, $(m[i])))))
            end
        end

        kp = Symbol(:kp_, j)
        amax = Symbol(:amax_, j)
        push!(stmts, :($kp = $j))
        push!(stmts, :($amax = muladd($(r[j]), $(r[j]), $(m[j]) * $(m[j]))))
        for i in (j + 1):N
            a = Symbol(:a_, j, :_, i)
            gt = Symbol(:gt_, j, :_, i)
            push!(stmts, :($a = muladd($(r[i]), $(r[i]), $(m[i]) * $(m[i]))))
            push!(stmts, :($gt = $a > $amax))
            push!(stmts, :($kp = ifelse($gt, $i, $kp)))
            push!(stmts, :($amax = ifelse($gt, $a, $amax)))
        end
        push!(stmts, :(in_fast_window($amax) || return false))
        push!(stmts, :(ipiv[$j] = $kp))
        if j < N
            push!(stmts, :($(p[j]) = $kp))
            for cand in (j + 1):N
                sw = Symbol(:psw_, j, :_, cand)
                rj_old = Symbol(:rjo_, j, :_, cand)
                rc_old = Symbol(:prco_, j, :_, cand)
                mj_old = Symbol(:mjo_, j, :_, cand)
                mc_old = Symbol(:pmco_, j, :_, cand)
                push!(stmts, :($sw = $kp == $cand))
                push!(stmts, :($rj_old = $(r[j]); $rc_old = $(r[cand])))
                push!(stmts, :($(r[j]) = ifelse($sw, $rc_old, $rj_old)))
                push!(stmts, :($(r[cand]) = ifelse($sw, $rj_old, $rc_old)))
                push!(stmts, :($mj_old = $(m[j]); $mc_old = $(m[cand])))
                push!(stmts, :($(m[j]) = ifelse($sw, $mc_old, $mj_old)))
                push!(stmts, :($(m[cand]) = ifelse($sw, $mj_old, $mc_old)))
            end
            if j > 1
                mem_swaps = Expr[]
                for c in 1:(j - 1)
                    col_c = (c - 1) * N
                    push!(
                        mem_swaps,
                        quote
                            _sr = R[$(col_c + j)]
                            R[$(col_c + j)] = R[$col_c + $kp]
                            R[$col_c + $kp] = _sr
                            _si = I[$(col_c + j)]
                            I[$(col_c + j)] = I[$col_c + $kp]
                            I[$col_c + $kp] = _si
                        end,
                    )
                end
                push!(
                    stmts, :(
                        if $kp != $j
                            $(mem_swaps...)
                        end
                    )
                )
            end
        end

        inv_d = Symbol(:inv_d_, j)
        ir = Symbol(:ir_, j)
        ii = Symbol(:ii_, j)
        push!(stmts, :($inv_d = inv($amax)))
        push!(stmts, :($ir = $(r[j]) * $inv_d))
        push!(stmts, :($ii = -$(m[j]) * $inv_d))
        push!(stmts, :(inv_re[$j] = $ir))
        push!(stmts, :(inv_im[$j] = $ii))
        for i in (j + 1):N
            tr = Symbol(:tr_, j, :_, i)
            ti = Symbol(:ti_, j, :_, i)
            push!(stmts, :($tr = muladd($(r[i]), $ir, -($(m[i]) * $ii))))
            push!(stmts, :($ti = muladd($(r[i]), $ii, $(m[i]) * $ir)))
            push!(stmts, :($(r[i]) = $tr))
            push!(stmts, :($(m[i]) = $ti))
        end
        for i in 1:N
            push!(stmts, :(R[$(col_j + i)] = $(r[i])))
            push!(stmts, :(I[$(col_j + i)] = $(m[i])))
        end
    end

    return quote
        $(Expr(:meta, :noinline))
        @inbounds begin
            $(stmts...)
            return true
        end
    end
end

@inline function try_split_lu_small_mem!(WS::MatrixWorkspace, n::Int)::Bool
    R = WS.lu_re
    I = WS.lu_im
    Amem = WS.A.mem
    ipiv = WS.lu.ipiv
    inv_re = WS.inv_re
    inv_im = WS.inv_im
    d = WS.row_scaling.mem
    sc = WS.scaled
    n == 2 && return split_lu_small_mem!(Val(2), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    n == 3 && return split_lu_small_mem!(Val(3), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    n == 4 && return split_lu_small_mem!(Val(4), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    n == 5 && return split_lu_small_mem!(Val(5), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    n == 6 && return split_lu_small_mem!(Val(6), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    n == 7 && return split_lu_small_mem!(Val(7), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
    return split_lu_small_mem!(Val(8), R, I, Amem, ipiv, inv_re, inv_im, d, sc)
end

function lapack_lu_mem!(WS::MatrixWorkspace, n::Int)
    Amem = WS.A.mem
    Fmem = WS.lu.factors.mem
    if WS.scaled
        d = WS.row_scaling.mem
        @inbounds for j in 1:n
            col = (j - 1) * n
            @simd ivdep for i in 1:n
                Fmem[col + i] = Amem[col + i] * d[i]
            end
        end
    else
        nn = n * n
        @inbounds @simd ivdep for idx in 1:nn
            Fmem[idx] = Amem[idx]
        end
    end
    LA.LAPACK.getrf!(WS.lu.factors, WS.lu.ipiv; check = false)
    WS.all_inv_valid = false
    WS.lu_synced = true
    WS.lapack_lu = true
    return WS
end

function split_lu_mem!(WS::MatrixWorkspace, n::Int)
    if n >= LAPACK_LU_MIN && HAS_INT64_BLASINT
        return lapack_lu_mem!(WS, n)
    end
    WS.lapack_lu = false
    if 2 <= n <= 8 && try_split_lu_small_mem!(WS, n)
        WS.all_inv_valid = true
        WS.lu_synced = false
        return WS
    end
    Amem = WS.A.mem
    R = WS.lu_re
    I = WS.lu_im
    if WS.scaled
        d = WS.row_scaling.mem
        @inbounds for j in 1:n
            col = (j - 1) * n
            @simd ivdep for i in 1:n
                z = Amem[col + i]
                di = d[i]
                R[col + i] = real(z) * di
                I[col + i] = imag(z) * di
            end
        end
    else
        nn = n * n
        @inbounds @simd ivdep for idx in 1:nn
            z = Amem[idx]
            R[idx] = real(z)
            I[idx] = imag(z)
        end
    end
    WS.all_inv_valid = if n >= SPLIT_LU_RANK2_MIN
        split_lu_rank2_mem!(R, I, WS.lu.ipiv, WS.inv_re, WS.inv_im, n)
    else
        split_lu_rank1_mem!(R, I, WS.lu.ipiv, WS.inv_re, WS.inv_im, n)
    end
    WS.lu_synced = false
    return WS
end

function synced_lu!(
        WS::MatrixWorkspace,
    )::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}
    WS.factorized || factorize!(WS)
    if !WS.lu_synced
        F = WS.lu.factors.mem
        R = WS.lu_re
        I = WS.lu_im
        nn = length(R)
        @inbounds @simd ivdep for idx in 1:nn
            F[idx] = complex(R[idx], I[idx])
        end
        WS.lu_synced = true
    end
    return WS.lu
end

@noinline function split_qr_reflector_slow_mem!(
        R::Memory{Float64},
        I::Memory{Float64},
        τr::Memory{Float64},
        τi::Memory{Float64},
        qr_inv::Memory{Float64},
        qr_factors::Matrix{ComplexF64},
        k::Int,
        m::Int,
    )::Tuple{Bool, Bool}
    return @inbounds begin
        col_k = (k - 1) * m
        amax = 0.0
        has_nonfinite = false
        for i in k:m
            ar = abs(R[col_k + i])
            ai = abs(I[col_k + i])
            if !isfinite(ar) || !isfinite(ai)
                has_nonfinite = true
                break
            end
            amax = max(amax, max(ar, ai))
        end
        if has_nonfinite
            R[col_k + k] = NaN
            I[col_k + k] = 0.0
            qr_factors[k, k] = complex(NaN, 0.0)
            τr[k] = NaN
            τi[k] = NaN
            qr_inv[k] = NaN
            return (false, false)
        end
        if iszero(amax)
            R[col_k + k] = 0.0
            I[col_k + k] = 0.0
            qr_factors[k, k] = 0.0 + 0.0im
            τr[k] = 0.0
            τi[k] = 0.0
            qr_inv[k] = NaN
            return (false, false)
        end
        s2 = 0.0
        for i in k:m
            r = R[col_k + i] / amax
            im_v = I[col_k + i] / amax
            s2 = muladd(r, r, muladd(im_v, im_v, s2))
        end
        normu = amax * sqrt(s2)
        if !isfinite(normu)
            R[col_k + k] = NaN
            I[col_k + k] = 0.0
            qr_factors[k, k] = complex(NaN, 0.0)
            τr[k] = NaN
            τi[k] = NaN
            qr_inv[k] = NaN
            return (false, false)
        end
        ξr = R[col_k + k]
        ξi = I[col_k + k]
        sgn = copysign(1.0, ξr)
        ν = copysign(normu, ξr)
        ξr_s = ξr / normu + sgn
        ξi_s = ξi / normu
        R[col_k + k] = -ν
        I[col_k + k] = 0.0
        qr_factors[k, k] = complex(-ν, 0.0)
        τr[k] = sgn * ξr_s
        τi[k] = sgn * ξi_s
        dw = muladd(ξr_s, ξr_s, ξi_s * ξi_s)
        inv_dw = inv(dw)
        wr = ξr_s * inv_dw
        wi = -ξi_s * inv_dw
        for i in (k + 1):m
            r = R[col_k + i] / normu
            im_v = I[col_k + i] / normu
            R[col_k + i] = muladd(r, wr, -(im_v * wi))
            I[col_k + i] = muladd(r, wi, im_v * wr)
        end
        inv_r = inv(-ν)
        if isfinite(inv_r) && abs(inv_r) >= floatmin(Float64)
            qr_inv[k] = inv_r
            return (true, true)
        else
            qr_inv[k] = NaN
            return (true, false)
        end
    end
end

function zgeqrf!(
        A::Matrix{ComplexF64}, τ::Vector{ComplexF64}, work::Memory{ComplexF64}, lwork::Int,
    )::Nothing
    m, n = size(A)
    info = Ref{Int64}(0)
    ccall(
        (LA.BLAS.@blasfunc(zgeqrf_), LA.BLAS.libblastrampoline), Cvoid,
        (
            Ref{Int64}, Ref{Int64}, Ptr{ComplexF64}, Ref{Int64}, Ptr{ComplexF64},
            Ptr{ComplexF64}, Ref{Int64}, Ptr{Int64},
        ),
        m, n, A, max(1, m), τ, work, lwork, info,
    )
    return nothing
end

function zgeqrf_lwork(A::Matrix{ComplexF64}, τ::Vector{ComplexF64})::Int
    query = Memory{ComplexF64}(undef, 1)
    zgeqrf!(A, τ, query, -1)
    return max(size(A, 2), Int(real(query[1])))
end

# `zgeqrf` stores the same reflectors as `split_qr_mem!`, H = I - τvvᴴ with v₁ = 1 and
# a real diagonal of R, so the split solves apply to its factors unchanged.
function lapack_qr_mem!(WS::MatrixWorkspace, m::Int, n::Int)
    Amem = WS.A.mem
    F = WS.qr.factors
    τ = WS.qr.τ
    R = WS.qr_re
    I = WS.qr_im
    qr_inv = WS.qr_inv
    mn = m * n
    @inbounds @simd ivdep for idx in 1:mn
        F[idx] = Amem[idx]
    end
    zgeqrf!(F, τ, WS.qr_work, length(WS.qr_work))
    all_valid = true
    @inbounds begin
        @simd ivdep for idx in 1:mn
            z = F[idx]
            R[idx] = real(z)
            I[idx] = imag(z)
        end
        for k in 1:n
            WS.τ_re[k] = real(τ[k])
            WS.τ_im[k] = imag(τ[k])
            inv_r = inv(R[(k - 1) * m + k])
            valid = isfinite(inv_r) && abs(inv_r) >= floatmin(Float64)
            qr_inv[k] = valid ? inv_r : NaN
            all_valid &= valid
        end
    end
    WS.qr_all_inv_valid = all_valid
    return WS
end

# Separate real and imaginary arrays keep Householder reductions and trailing
# column updates contiguous for packed Float64 FMA vectorization; the diagonal
# of R is real and mirrored into `qr.factors` for overdetermined condition checks.
function split_qr_mem!(WS::MatrixWorkspace, m::Int, n::Int)
    isempty(WS.qr_work) || return lapack_qr_mem!(WS, m, n)
    Amem = WS.A.mem
    R = WS.qr_re
    I = WS.qr_im
    τr = WS.τ_re
    τi = WS.τ_im
    qr_inv = WS.qr_inv
    qr_factors = WS.qr.factors
    mn = m * n
    all_valid = true
    @inbounds begin
        @simd ivdep for idx in 1:mn
            z = Amem[idx]
            R[idx] = real(z)
            I[idx] = imag(z)
        end
        for k in 1:n
            col_k = (k - 1) * m
            ξr = R[col_k + k]
            ξi = I[col_k + k]
            normu2 = muladd(ξr, ξr, ξi * ξi)
            @simd for i in (k + 1):m
                ri = R[col_k + i]
                ii = I[col_k + i]
                normu2 += ri * ri + ii * ii
            end
            if in_fast_window(normu2)
                normu = sqrt(normu2)
                ν = copysign(normu, ξr)
                ξr += ν
                R[col_k + k] = -ν
                I[col_k + k] = 0.0
                qr_factors[k, k] = complex(-ν, 0.0)
                inv_ν = inv(ν)
                qr_inv[k] = -inv_ν
                inv_d = inv(muladd(ξr, ξr, ξi * ξi))
                ir = ξr * inv_d
                ii = -ξi * inv_d
                @simd ivdep for i in (k + 1):m
                    r = R[col_k + i]
                    s = I[col_k + i]
                    R[col_k + i] = muladd(r, ir, -(s * ii))
                    I[col_k + i] = muladd(r, ii, s * ir)
                end
                τrk = ξr * inv_ν
                τik = ξi * inv_ν
                τr[k] = τrk
                τi[k] = τik
            else
                ok, valid = split_qr_reflector_slow_mem!(
                    R, I, τr, τi, qr_inv, qr_factors, k, m,
                )
                all_valid &= valid
                ok || continue
                τrk = τr[k]
                τik = τi[k]
            end
            j = k + 1
            while j + 3 <= n
                col_j = (j - 1) * m
                col_j1 = j * m
                col_j2 = (j + 1) * m
                col_j3 = (j + 2) * m
                s1r = R[col_j + k]
                s1i = I[col_j + k]
                s2r = R[col_j1 + k]
                s2i = I[col_j1 + k]
                s3r = R[col_j2 + k]
                s3i = I[col_j2 + k]
                s4r = R[col_j3 + k]
                s4i = I[col_j3 + k]
                @simd for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    r1 = R[col_j + i]
                    i1 = I[col_j + i]
                    r2 = R[col_j1 + i]
                    i2 = I[col_j1 + i]
                    r3 = R[col_j2 + i]
                    i3 = I[col_j2 + i]
                    r4 = R[col_j3 + i]
                    i4 = I[col_j3 + i]
                    s1r += xr * r1 + xi * i1
                    s1i += xr * i1 - xi * r1
                    s2r += xr * r2 + xi * i2
                    s2i += xr * i2 - xi * r2
                    s3r += xr * r3 + xi * i3
                    s3i += xr * i3 - xi * r3
                    s4r += xr * r4 + xi * i4
                    s4i += xr * i4 - xi * r4
                end
                v1r = muladd(τrk, s1r, τik * s1i)
                v1i = muladd(τrk, s1i, -(τik * s1r))
                v2r = muladd(τrk, s2r, τik * s2i)
                v2i = muladd(τrk, s2i, -(τik * s2r))
                v3r = muladd(τrk, s3r, τik * s3i)
                v3i = muladd(τrk, s3i, -(τik * s3r))
                v4r = muladd(τrk, s4r, τik * s4i)
                v4i = muladd(τrk, s4i, -(τik * s4r))
                R[col_j + k] -= v1r
                I[col_j + k] -= v1i
                R[col_j1 + k] -= v2r
                I[col_j1 + k] -= v2i
                R[col_j2 + k] -= v3r
                I[col_j2 + k] -= v3i
                R[col_j3 + k] -= v4r
                I[col_j3 + k] -= v4i
                @simd ivdep for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    R[col_j + i] = muladd(-xr, v1r, muladd(xi, v1i, R[col_j + i]))
                    I[col_j + i] = muladd(-xr, v1i, muladd(-xi, v1r, I[col_j + i]))
                    R[col_j1 + i] = muladd(-xr, v2r, muladd(xi, v2i, R[col_j1 + i]))
                    I[col_j1 + i] = muladd(-xr, v2i, muladd(-xi, v2r, I[col_j1 + i]))
                    R[col_j2 + i] = muladd(-xr, v3r, muladd(xi, v3i, R[col_j2 + i]))
                    I[col_j2 + i] = muladd(-xr, v3i, muladd(-xi, v3r, I[col_j2 + i]))
                    R[col_j3 + i] = muladd(-xr, v4r, muladd(xi, v4i, R[col_j3 + i]))
                    I[col_j3 + i] = muladd(-xr, v4i, muladd(-xi, v4r, I[col_j3 + i]))
                end
                j += 4
            end
            while j < n
                col_j = (j - 1) * m
                col_j1 = j * m
                s1r = R[col_j + k]
                s1i = I[col_j + k]
                s2r = R[col_j1 + k]
                s2i = I[col_j1 + k]
                @simd for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    r1 = R[col_j + i]
                    i1 = I[col_j + i]
                    r2 = R[col_j1 + i]
                    i2 = I[col_j1 + i]
                    s1r += xr * r1 + xi * i1
                    s1i += xr * i1 - xi * r1
                    s2r += xr * r2 + xi * i2
                    s2i += xr * i2 - xi * r2
                end
                v1r = muladd(τrk, s1r, τik * s1i)
                v1i = muladd(τrk, s1i, -(τik * s1r))
                v2r = muladd(τrk, s2r, τik * s2i)
                v2i = muladd(τrk, s2i, -(τik * s2r))
                R[col_j + k] -= v1r
                I[col_j + k] -= v1i
                R[col_j1 + k] -= v2r
                I[col_j1 + k] -= v2i
                @simd ivdep for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    R[col_j + i] = muladd(-xr, v1r, muladd(xi, v1i, R[col_j + i]))
                    I[col_j + i] = muladd(-xr, v1i, muladd(-xi, v1r, I[col_j + i]))
                    R[col_j1 + i] = muladd(-xr, v2r, muladd(xi, v2i, R[col_j1 + i]))
                    I[col_j1 + i] = muladd(-xr, v2i, muladd(-xi, v2r, I[col_j1 + i]))
                end
                j += 2
            end
            if j == n
                col_j = (j - 1) * m
                sr = R[col_j + k]
                si = I[col_j + k]
                @simd for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    r1 = R[col_j + i]
                    i1 = I[col_j + i]
                    sr += xr * r1 + xi * i1
                    si += xr * i1 - xi * r1
                end
                vr = muladd(τrk, sr, τik * si)
                vi = muladd(τrk, si, -(τik * sr))
                R[col_j + k] -= vr
                I[col_j + k] -= vi
                @simd ivdep for i in (k + 1):m
                    xr = R[col_k + i]
                    xi = I[col_k + i]
                    R[col_j + i] = muladd(-xr, vr, muladd(xi, vi, R[col_j + i]))
                    I[col_j + i] = muladd(-xr, vi, muladd(-xi, vr, I[col_j + i]))
                end
            end
        end
    end
    WS.qr_all_inv_valid = all_valid
    return WS
end

function factorize!(WS::MatrixWorkspace)
    WS.factorized && return WS
    m, n = size(WS)
    if m == n
        split_lu_mem!(WS, n)
    else
        split_qr_mem!(WS, m, n)
    end
    WS.factorized = true
    return WS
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
