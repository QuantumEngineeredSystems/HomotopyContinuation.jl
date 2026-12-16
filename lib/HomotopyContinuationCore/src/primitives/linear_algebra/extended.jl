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

# Adjoint solve `J' * x = b` in place on `b` using the LU of `dd_lu_factor!`.
# Both triangular sweeps stream column-major along `J`.
function dd_lu_solve_adj!(
        b::FSVec{ComplexDF64}, J::FSMat{ComplexDF64}, piv::Vector{Int},
    )::Nothing
    n = size(J, 1)
    (size(J, 2) == n && length(b) >= n && length(piv) >= n) || throw_linalg_dim_mismatch()
    @inbounds begin
        for k in 1:n
            s = b[k]
            for i in 1:(k - 1)
                s -= conj(J[i, k]) * b[i]
            end
            b[k] = s / conj(J[k, k])
        end
        for k in n:-1:1
            s = b[k]
            for i in (k + 1):n
                s -= conj(J[i, k]) * b[i]
            end
            b[k] = s
        end
        for k in n:-1:1
            p = piv[k]
            if k != p
                b[k], b[p] = b[p], b[k]
            end
        end
    end
    return nothing
end

# ‖J⁻¹‖∞: exact column-by-column for `n <= 4`, and 4-solve Hager-Higham 1-norm
# estimator on `(J')⁻¹` for `n >= 5`.
function dd_inverse_inf_norm!(
        J::FSMat{ComplexDF64},
        piv::Vector{Int},
        col::FSVec{ComplexDF64},
        row_sums::FSVec{Float64},
    )::Float64
    n = size(J, 1)
    (size(J, 2) == n && length(piv) >= n && length(col) >= n && length(row_sums) >= n) ||
        throw_linalg_dim_mismatch()
    if n <= 4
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
    @inbounds begin
        inv_n = ComplexDF64(inv(Float64(n)))
        for i in 1:n
            col[i] = inv_n
        end
        dd_lu_solve_adj!(col, J, piv)
        γ = 0.0
        for i in 1:n
            yi = col[i]
            yf = ComplexF64(yi)
            ay = abs(yf)
            γ += ay
            col[i] = iszero(ay) ? one(ComplexDF64) :
                ComplexDF64(real(yf) / ay, imag(yf) / ay)
        end
        isfinite(γ) || return γ
        dd_lu_solve!(col, J, piv)
        j = 1
        max_x = abs(Float64(real(col[1])))
        for i in 2:n
            ax = abs(Float64(real(col[i])))
            if ax > max_x
                max_x = ax
                j = i
            end
        end
        for i in 1:n
            col[i] = zero(ComplexDF64)
        end
        col[j] = one(ComplexDF64)
        dd_lu_solve_adj!(col, J, piv)
        γ2 = 0.0
        for i in 1:n
            γ2 += dd_abs(col[i])
        end
        best = max(γ, γ2)
        # Higham's alternating-sign probe catches symmetric blocks whose constant-RHS solve cancels.
        inv_nm1 = inv(Float64(n - 1))
        inv_l1 = inv(1.5 * Float64(n))
        for i in 1:n
            sgn = isodd(i) ? 1.0 : -1.0
            col[i] = ComplexDF64(sgn * (1.0 + Float64(i - 1) * inv_nm1) * inv_l1)
        end
        dd_lu_solve_adj!(col, J, piv)
        γ3 = 0.0
        for i in 1:n
            γ3 += dd_abs(col[i])
        end
        return max(best, γ3)
    end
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
        for j in n:-1:1
            bj = col[j] / rdiag[j]
            col[j] = bj
            for i in 1:(j - 1)
                col[i] -= J[i, j] * bj
            end
        end
    end
    return nothing
end

# Inline error-free complex double-double multiply `a * b` in split `(rh, rl, ih, il)`
# limbs so loops over contiguous `Memory{Float64}` arrays vectorize with SIMD FMA.
@inline function dd_cmul_soa(
        arh::Float64, arl::Float64, aih::Float64, ail::Float64,
        brh::Float64, brl::Float64, bih::Float64, bil::Float64,
    )::NTuple{4, Float64}
    p1 = arh * brh
    e1 = fma(arh, brh, -p1) + muladd(arh, brl, arl * brh)
    p2 = aih * bih
    e2 = fma(aih, bih, -p2) + muladd(aih, bil, ail * bih)
    pr = p1 - p2
    vp = pr - p1
    per = (p1 - (pr - vp)) - (p2 + vp) + (e1 - e2)
    rh = pr + per
    vr = rh - pr
    rl = (pr - (rh - vr)) + (per - vr)

    q1 = arh * bih
    f1 = fma(arh, bih, -q1) + muladd(arh, bil, arl * bih)
    q2 = aih * brh
    f2 = fma(aih, brh, -q2) + muladd(aih, brl, ail * brh)
    pi_ = q1 + q2
    up = pi_ - q1
    pei = (q1 - (pi_ - up)) + (q2 - up) + (f1 + f2)
    ih = pi_ + pei
    vi = ih - pi_
    il = (pi_ - (ih - vi)) + (pei - vi)
    return (rh, rl, ih, il)
end

# Inline `c - a * b` in split `(rh, rl, ih, il)` limbs.
@inline function dd_fnmadd_soa(
        crh::Float64, crl::Float64, cih::Float64, cil::Float64,
        arh::Float64, arl::Float64, aih::Float64, ail::Float64,
        brh::Float64, brl::Float64, bih::Float64, bil::Float64,
    )::NTuple{4, Float64}
    prh, prl, pih, pil = dd_cmul_soa(arh, arl, aih, ail, brh, brl, bih, bil)
    s = crh - prh
    vs = s - crh
    es = (crh - (s - vs)) - (prh + vs) + (crl - prl)
    nh = s + es
    vnh = nh - s
    nl = (s - (nh - vnh)) + (es - vnh)

    t = cih - pih
    vt = t - cih
    et = (cih - (t - vt)) - (pih + vt) + (cil - pil)
    mh = t + et
    vmh = mh - t
    ml = (t - (mh - vmh)) + (et - vmh)
    return (nh, nl, mh, ml)
end

@inline function dd_cadd_soa(
        crh::Float64, crl::Float64, cih::Float64, cil::Float64,
        arh::Float64, arl::Float64, aih::Float64, ail::Float64,
    )::NTuple{4, Float64}
    s = crh + arh
    vs = s - crh
    es = (crh - (s - vs)) + (arh - vs) + (crl + arl)
    nh = s + es
    vnh = nh - s
    nl = (s - (nh - vnh)) + (es - vnh)

    t = cih + aih
    vt = t - cih
    et = (cih - (t - vt)) + (aih - vt) + (cil + ail)
    mh = t + et
    vmh = mh - t
    ml = (t - (mh - vmh)) + (et - vmh)
    return (nh, nl, mh, ml)
end

@noinline function dd_soa_pivot_slow!(
        rh::Memory{Float64}, rl::Memory{Float64},
        ih::Memory{Float64}, il::Memory{Float64},
        piv::Vector{Int},
        irh::Memory{Float64}, irl::Memory{Float64},
        iih::Memory{Float64}, iil::Memory{Float64},
        k::Int, n::Int,
    )::Tuple{Bool, Bool}
    return @inbounds begin
        col_k = (k - 1) * n
        p = k
        amax = hypot(rh[col_k + k], ih[col_k + k])
        for i in (k + 1):n
            a = hypot(rh[col_k + i], ih[col_k + i])
            if a > amax
                amax = a
                p = i
            end
        end
        piv[k] = p
        if p != k
            for j in 1:n
                cj = (j - 1) * n
                rh[cj + k], rh[cj + p] = rh[cj + p], rh[cj + k]
                rl[cj + k], rl[cj + p] = rl[cj + p], rl[cj + k]
                ih[cj + k], ih[cj + p] = ih[cj + p], ih[cj + k]
                il[cj + k], il[cj + p] = il[cj + p], il[cj + k]
            end
        end
        piv_z = ComplexDF64(
            DoubleF64(rh[col_k + k], rl[col_k + k]),
            DoubleF64(ih[col_k + k], il[col_k + k]),
        )
        iszero(piv_z) && return (false, false)
        d = inv(piv_z)
        dr, di = reim(d)
        if isfinite(dr.hi) && isfinite(dr.lo) && isfinite(di.hi) && isfinite(di.lo) &&
                (abs(dr.hi) >= floatmin(DoubleF64) || abs(di.hi) >= floatmin(DoubleF64))
            drh, drl, dih, dil = dr.hi, dr.lo, di.hi, di.lo
            irh[k] = drh
            irl[k] = drl
            iih[k] = dih
            iil[k] = dil
            @simd ivdep for i in (k + 1):n
                nr_h, nr_l, ni_h, ni_l = dd_cmul_soa(
                    rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                    drh, drl, dih, dil,
                )
                rh[col_k + i] = nr_h
                rl[col_k + i] = nr_l
                ih[col_k + i] = ni_h
                il[col_k + i] = ni_l
            end
            return (true, true)
        else
            irh[k] = NaN
            irl[k] = NaN
            iih[k] = NaN
            iil[k] = NaN
            for i in (k + 1):n
                z = ComplexDF64(
                    DoubleF64(rh[col_k + i], rl[col_k + i]),
                    DoubleF64(ih[col_k + i], il[col_k + i]),
                ) / piv_z
                zr, zi = reim(z)
                rh[col_k + i] = zr.hi
                rl[col_k + i] = zr.lo
                ih[col_k + i] = zi.hi
                il[col_k + i] = zi.lo
            end
            return (true, false)
        end
    end
end

@inline function dd_soa_pivot!(
        rh::Memory{Float64}, rl::Memory{Float64},
        ih::Memory{Float64}, il::Memory{Float64},
        piv::Vector{Int},
        irh::Memory{Float64}, irl::Memory{Float64},
        iih::Memory{Float64}, iil::Memory{Float64},
        k::Int, n::Int,
    )::Tuple{Bool, Bool}
    @inbounds begin
        col_k = (k - 1) * n
        p = k
        rk = rh[col_k + k]
        ik = ih[col_k + k]
        amax = muladd(rk, rk, ik * ik)
        for i in (k + 1):n
            ri = rh[col_k + i]
            ii_v = ih[col_k + i]
            a = muladd(ri, ri, ii_v * ii_v)
            if a > amax
                amax = a
                p = i
            end
        end
        in_fast_window(amax) ||
            return dd_soa_pivot_slow!(rh, rl, ih, il, piv, irh, irl, iih, iil, k, n)
        piv[k] = p
        if p != k
            for j in 1:n
                cj = (j - 1) * n
                rh[cj + k], rh[cj + p] = rh[cj + p], rh[cj + k]
                rl[cj + k], rl[cj + p] = rl[cj + p], rl[cj + k]
                ih[cj + k], ih[cj + p] = ih[cj + p], ih[cj + k]
                il[cj + k], il[cj + p] = il[cj + p], il[cj + k]
            end
        end
        piv_z = ComplexDF64(
            DoubleF64(rh[col_k + k], rl[col_k + k]),
            DoubleF64(ih[col_k + k], il[col_k + k]),
        )
        d = inv(piv_z)
        dr, di = reim(d)
        drh, drl, dih, dil = dr.hi, dr.lo, di.hi, di.lo
        irh[k] = drh
        irl[k] = drl
        iih[k] = dih
        iil[k] = dil
        @simd ivdep for i in (k + 1):n
            nr_h, nr_l, ni_h, ni_l = dd_cmul_soa(
                rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                drh, drl, dih, dil,
            )
            rh[col_k + i] = nr_h
            rl[col_k + i] = nr_l
            ih[col_k + i] = ni_h
            il[col_k + i] = ni_l
        end
        return (true, true)
    end
end

@inline function dd_soa_update_col!(
        rh::Memory{Float64}, rl::Memory{Float64},
        ih::Memory{Float64}, il::Memory{Float64},
        j::Int, k::Int, n::Int,
    )::Nothing
    @inbounds begin
        col_k = (k - 1) * n
        col_j = (j - 1) * n
        brh, brl = rh[col_j + k], rl[col_j + k]
        bih, bil = ih[col_j + k], il[col_j + k]
        @simd ivdep for i in (k + 1):n
            nh, nl, mh, ml = dd_fnmadd_soa(
                rh[col_j + i], rl[col_j + i], ih[col_j + i], il[col_j + i],
                rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                brh, brl, bih, bil,
            )
            rh[col_j + i] = nh
            rl[col_j + i] = nl
            ih[col_j + i] = mh
            il[col_j + i] = ml
        end
    end
    return nothing
end

function dd_lu_soa_factor!(
        rh::Memory{Float64}, rl::Memory{Float64},
        ih::Memory{Float64}, il::Memory{Float64},
        piv::Vector{Int},
        irh::Memory{Float64}, irl::Memory{Float64},
        iih::Memory{Float64}, iil::Memory{Float64},
        n::Int,
    )::Tuple{Bool, Bool}
    all_inv_valid = true
    k = 1
    @inbounds while k <= n
        ok1, v1 = dd_soa_pivot!(rh, rl, ih, il, piv, irh, irl, iih, iil, k, n)
        ok1 || return (false, false)
        all_inv_valid &= v1
        k == n && break
        dd_soa_update_col!(rh, rl, ih, il, k + 1, k, n)
        ok2, v2 = dd_soa_pivot!(rh, rl, ih, il, piv, irh, irl, iih, iil, k + 1, n)
        ok2 || return (false, false)
        all_inv_valid &= v2

        col_k = (k - 1) * n
        col_k1 = k * n
        lr1h, lr1l = rh[col_k + k + 1], rl[col_k + k + 1]
        li1h, li1l = ih[col_k + k + 1], il[col_k + k + 1]
        for j in (k + 2):n
            col_j = (j - 1) * n
            brh, brl = rh[col_j + k], rl[col_j + k]
            bih, bil = ih[col_j + k], il[col_j + k]
            crh, crl, cih, cil = dd_fnmadd_soa(
                rh[col_j + k + 1], rl[col_j + k + 1],
                ih[col_j + k + 1], il[col_j + k + 1],
                lr1h, lr1l, li1h, li1l,
                brh, brl, bih, bil,
            )
            rh[col_j + k + 1] = crh
            rl[col_j + k + 1] = crl
            ih[col_j + k + 1] = cih
            il[col_j + k + 1] = cil
            @simd ivdep for i in (k + 2):n
                sh, sl, th, tl = dd_fnmadd_soa(
                    rh[col_j + i], rl[col_j + i], ih[col_j + i], il[col_j + i],
                    rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                    brh, brl, bih, bil,
                )
                nh, nl, mh, ml = dd_fnmadd_soa(
                    sh, sl, th, tl,
                    rh[col_k1 + i], rl[col_k1 + i], ih[col_k1 + i], il[col_k1 + i],
                    crh, crl, cih, cil,
                )
                rh[col_j + i] = nh
                rl[col_j + i] = nl
                ih[col_j + i] = mh
                il[col_j + i] = ml
            end
        end
        k += 2
    end
    return (true, all_inv_valid)
end

function dd_lu_soa_solve!(
        brh::Memory{Float64}, brl::Memory{Float64},
        bih::Memory{Float64}, bil::Memory{Float64},
        rh::Memory{Float64}, rl::Memory{Float64},
        ih::Memory{Float64}, il::Memory{Float64},
        piv::Vector{Int},
        irh::Memory{Float64}, irl::Memory{Float64},
        iih::Memory{Float64}, iil::Memory{Float64},
        all_inv_valid::Bool,
        n::Int,
    )::Nothing
    @inbounds begin
        for k in 1:n
            p = piv[k]
            if p != k
                brh[k], brh[p] = brh[p], brh[k]
                brl[k], brl[p] = brl[p], brl[k]
                bih[k], bih[p] = bih[p], bih[k]
                bil[k], bil[p] = bil[p], bil[k]
            end
        end
        for k in 1:(n - 1)
            col_k = (k - 1) * n
            krh, krl = brh[k], brl[k]
            kih, kil = bih[k], bil[k]
            @simd ivdep for i in (k + 1):n
                nh, nl, mh, ml = dd_fnmadd_soa(
                    brh[i], brl[i], bih[i], bil[i],
                    rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                    krh, krl, kih, kil,
                )
                brh[i] = nh
                brl[i] = nl
                bih[i] = mh
                bil[i] = ml
            end
        end
        for k in n:-1:1
            col_k = (k - 1) * n
            if all_inv_valid || isfinite(irh[k])
                krh, krl, kih, kil = dd_cmul_soa(
                    brh[k], brl[k], bih[k], bil[k],
                    irh[k], irl[k], iih[k], iil[k],
                )
            else
                z = ComplexDF64(DoubleF64(brh[k], brl[k]), DoubleF64(bih[k], bil[k])) /
                    ComplexDF64(
                    DoubleF64(rh[col_k + k], rl[col_k + k]),
                    DoubleF64(ih[col_k + k], il[col_k + k]),
                )
                zr, zi = reim(z)
                krh, krl, kih, kil = zr.hi, zr.lo, zi.hi, zi.lo
            end
            brh[k] = krh
            brl[k] = krl
            bih[k] = kih
            bil[k] = kil
            @simd ivdep for i in 1:(k - 1)
                nh, nl, mh, ml = dd_fnmadd_soa(
                    brh[i], brl[i], bih[i], bil[i],
                    rh[col_k + i], rl[col_k + i], ih[col_k + i], il[col_k + i],
                    krh, krl, kih, kil,
                )
                brh[i] = nh
                brl[i] = nl
                bih[i] = mh
                bil[i] = ml
            end
        end
    end
    return nothing
end

mutable struct ExtendedLinearWorkspace
    const A::FSMat{ComplexDF64}
    const lu_re_hi::Memory{Float64}
    const lu_re_lo::Memory{Float64}
    const lu_im_hi::Memory{Float64}
    const lu_im_lo::Memory{Float64}
    const inv_re_hi::Memory{Float64}
    const inv_re_lo::Memory{Float64}
    const inv_im_hi::Memory{Float64}
    const inv_im_lo::Memory{Float64}
    const vec_re_hi::Memory{Float64}
    const vec_re_lo::Memory{Float64}
    const vec_im_hi::Memory{Float64}
    const vec_im_lo::Memory{Float64}
    const scale_buf::Memory{Float64}
    const residual::FSVec{ComplexDF64}
    const correction::FSVec{ComplexDF64}
    const pivots::Vector{Int}
    all_inv_valid::Bool
    factorized::Bool
end

function ExtendedLinearWorkspace(n::Int)::ExtendedLinearWorkspace
    nn = n * n
    return ExtendedLinearWorkspace(
        FSMat{ComplexDF64}(zeros(ComplexDF64, n, n)),
        Memory{Float64}(undef, nn),
        Memory{Float64}(undef, nn),
        Memory{Float64}(undef, nn),
        Memory{Float64}(undef, nn),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        Memory{Float64}(undef, n),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        zeros(Int, n),
        false,
        false,
    )
end

function extended_factorize!(W::ExtendedLinearWorkspace)::Bool
    n = size(W.A, 1)
    nn = n * n
    Amem = W.A.mem
    rh = W.lu_re_hi
    rl = W.lu_re_lo
    ih = W.lu_im_hi
    il = W.lu_im_lo
    @inbounds for idx in 1:nn
        z = Amem[idx]
        zr, zi = reim(z)
        rh[idx] = zr.hi
        rl[idx] = zr.lo
        ih[idx] = zi.hi
        il[idx] = zi.lo
    end
    ok, all_valid = dd_lu_soa_factor!(
        rh, rl, ih, il, W.pivots,
        W.inv_re_hi, W.inv_re_lo, W.inv_im_hi, W.inv_im_lo, n,
    )
    W.all_inv_valid = all_valid
    W.factorized = ok
    return ok
end

function updated!(W::ExtendedLinearWorkspace)::ExtendedLinearWorkspace
    W.factorized = false
    return W
end

function extended_ldiv!(W::ExtendedLinearWorkspace)::Bool
    W.factorized || return false
    n = length(W.correction)
    rmem = W.residual.mem
    cmem = W.correction.mem
    vrh = W.vec_re_hi
    vrl = W.vec_re_lo
    vih = W.vec_im_hi
    vil = W.vec_im_lo
    @inbounds for i in 1:n
        zr, zi = reim(rmem[i])
        vrh[i] = zr.hi
        vrl[i] = zr.lo
        vih[i] = zi.hi
        vil[i] = zi.lo
    end
    dd_lu_soa_solve!(
        vrh, vrl, vih, vil,
        W.lu_re_hi, W.lu_re_lo, W.lu_im_hi, W.lu_im_lo,
        W.pivots,
        W.inv_re_hi, W.inv_re_lo, W.inv_im_hi, W.inv_im_lo,
        W.all_inv_valid, n,
    )
    @inbounds for i in 1:n
        c = ComplexDF64(DoubleF64(vrh[i], vrl[i]), DoubleF64(vih[i], vil[i]))
        isfinite(c) || return false
        cmem[i] = c
    end

    # Column-major termwise backward-error check `|A * c - r|_i <= 1e-25 * (|r|_i + sum_j |A_ij c_j|)`.
    sbuf = W.scale_buf
    Amem = W.A.mem
    @inbounds for i in 1:n
        zr, zi = reim(rmem[i])
        vrh[i] = -zr.hi
        vrl[i] = -zr.lo
        vih[i] = -zi.hi
        vil[i] = -zi.lo
        sbuf[i] = hypot(zr.hi, zi.hi)
    end
    @inbounds for j in 1:n
        cj = cmem[j]
        cjr, cji = reim(cj)
        cjrh, cjrl, cjih, cjil = cjr.hi, cjr.lo, cji.hi, cji.lo
        col_j = (j - 1) * n
        for i in 1:n
            aij = Amem[col_j + i]
            ar, ai = reim(aij)
            trh, trl, tih, til = dd_cmul_soa(
                ar.hi, ar.lo, ai.hi, ai.lo, cjrh, cjrl, cjih, cjil,
            )
            nh, nl, mh, ml = dd_cadd_soa(
                vrh[i], vrl[i], vih[i], vil[i], trh, trl, tih, til,
            )
            vrh[i] = nh
            vrl[i] = nl
            vih[i] = mh
            vil[i] = ml
            m2 = muladd(trh, trh, tih * tih)
            sbuf[i] += in_fast_window(m2) ? sqrt(m2) : hypot(trh, tih)
        end
    end
    tol = 1.0e-25
    @inbounds for i in 1:n
        hypot(vrh[i], vih[i]) <= tol * sbuf[i] || return false
    end
    return true
end
