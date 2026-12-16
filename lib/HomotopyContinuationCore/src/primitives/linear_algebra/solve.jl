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

function lu_ldiv!(
        x::AbstractVector{ComplexF64}, LU::LA.LU, b::AbstractVector{ComplexF64},
    )
    x === b || copyto!(x, b)
    forward_ipiv!(LU, x)
    ldiv_unit_lower!(LU.factors, x)
    ldiv_upper!(LU.factors, x)
    return x
end

@inline function split_inv_mul_or_div(
        br::Float64, bi::Float64,
        ir::Float64, ii::Float64,
        ar::Float64, ai::Float64,
    )::Tuple{Float64, Float64}
    if isfinite(ir)
        return (muladd(br, ir, -(bi * ii)), muladd(br, ii, bi * ir))
    else
        return reim(complex(br, bi) / complex(ar, ai))
    end
end

@noinline function split_upper_solve_slow_mem!(
        xr::Memory{Float64},
        xi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        n::Int,
    )
    j = n
    @inbounds while j >= 1
        col_j = (j - 1) * n
        yr, yi = split_inv_mul_or_div(
            xr[j], xi[j], inv_re[j], inv_im[j], R[col_j + j], I[col_j + j],
        )
        xr[j] = yr
        xi[j] = yi
        j == 1 && break
        col_jm1 = (j - 2) * n
        ur1 = R[col_j + j - 1]
        ui1 = I[col_j + j - 1]
        zr, zi = split_inv_mul_or_div(
            muladd(-ur1, yr, muladd(ui1, yi, xr[j - 1])),
            muladd(-ur1, yi, muladd(-ui1, yr, xi[j - 1])),
            inv_re[j - 1], inv_im[j - 1],
            R[col_jm1 + j - 1], I[col_jm1 + j - 1],
        )
        xr[j - 1] = zr
        xi[j - 1] = zi
        @simd ivdep for i in 1:(j - 2)
            ur = R[col_j + i]
            ui = I[col_j + i]
            vr = R[col_jm1 + i]
            vi = I[col_jm1 + i]
            sr = muladd(-ur, yr, muladd(ui, yi, xr[i]))
            si = muladd(-ur, yi, muladd(-ui, yr, xi[i]))
            xr[i] = muladd(-vr, zr, muladd(vi, zi, sr))
            xi[i] = muladd(-vr, zi, muladd(-vi, zr, si))
        end
        j -= 2
    end
    return nothing
end

function split_lu_solve_core!(
        xr::Memory{Float64},
        xi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        all_inv_valid::Bool,
        n::Int,
    )
    @inbounds begin
        for i in 1:n
            p = ipiv[i]
            if p != i
                xr[i], xr[p] = xr[p], xr[i]
                xi[i], xi[p] = xi[p], xi[i]
            end
        end
        j = 1
        while j < n
            col_j = (j - 1) * n
            col_j1 = j * n
            br = xr[j]
            bi = xi[j]
            lr1 = R[col_j + j + 1]
            li1 = I[col_j + j + 1]
            cr = muladd(-lr1, br, muladd(li1, bi, xr[j + 1]))
            ci = muladd(-lr1, bi, muladd(-li1, br, xi[j + 1]))
            xr[j + 1] = cr
            xi[j + 1] = ci
            @simd ivdep for i in (j + 2):n
                lr = R[col_j + i]
                li = I[col_j + i]
                mr = R[col_j1 + i]
                mi = I[col_j1 + i]
                sr = muladd(-lr, br, muladd(li, bi, xr[i]))
                si = muladd(-lr, bi, muladd(-li, br, xi[i]))
                xr[i] = muladd(-mr, cr, muladd(mi, ci, sr))
                xi[i] = muladd(-mr, ci, muladd(-mi, cr, si))
            end
            j += 2
        end
        if all_inv_valid
            j = n
            while j >= 1
                col_j = (j - 1) * n
                ir1 = inv_re[j]
                ii1 = inv_im[j]
                xrj = xr[j]
                xij = xi[j]
                yr = muladd(xrj, ir1, -(xij * ii1))
                yi = muladd(xrj, ii1, xij * ir1)
                xr[j] = yr
                xi[j] = yi
                j == 1 && break
                col_jm1 = (j - 2) * n
                ur1 = R[col_j + j - 1]
                ui1 = I[col_j + j - 1]
                tr = muladd(-ur1, yr, muladd(ui1, yi, xr[j - 1]))
                ti = muladd(-ur1, yi, muladd(-ui1, yr, xi[j - 1]))
                ir2 = inv_re[j - 1]
                ii2 = inv_im[j - 1]
                zr = muladd(tr, ir2, -(ti * ii2))
                zi = muladd(tr, ii2, ti * ir2)
                xr[j - 1] = zr
                xi[j - 1] = zi
                @simd ivdep for i in 1:(j - 2)
                    ur = R[col_j + i]
                    ui = I[col_j + i]
                    vr = R[col_jm1 + i]
                    vi = I[col_jm1 + i]
                    sr = muladd(-ur, yr, muladd(ui, yi, xr[i]))
                    si = muladd(-ur, yi, muladd(-ui, yr, xi[i]))
                    xr[i] = muladd(-vr, zr, muladd(vi, zi, sr))
                    xi[i] = muladd(-vr, zi, muladd(-vi, zr, si))
                end
                j -= 2
            end
        else
            split_upper_solve_slow_mem!(xr, xi, R, I, inv_re, inv_im, n)
        end
    end
    return nothing
end

@generated function split_lu_ldiv_small_mem!(
        ::Val{N},
        x::Memory{ComplexF64},
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        b::Memory{ComplexF64},
        row_scaling::Memory{Float64},
        scaled::Bool,
    ) where {N}
    r = [Symbol(:r_, i) for i in 1:N]
    m = [Symbol(:m_, i) for i in 1:N]
    stmts = Expr[]
    for i in 1:N
        bi = Symbol(:b_, i)
        di = Symbol(:d_, i)
        push!(stmts, :($bi = b[$i]))
        push!(stmts, :($di = ifelse(scaled, row_scaling[$i], 1.0)))
        push!(stmts, :($(r[i]) = ifelse(scaled, real($bi) * $di, real($bi))))
        push!(stmts, :($(m[i]) = ifelse(scaled, imag($bi) * $di, imag($bi))))
    end

    for k in 1:(N - 1)
        pk = Symbol(:p_, k)
        push!(stmts, :($pk = ipiv[$k]))
        for cand in (k + 1):N
            sw = Symbol(:sw_, k, :_, cand)
            rk_old = Symbol(:rko_, k, :_, cand)
            rc_old = Symbol(:rco_, k, :_, cand)
            mk_old = Symbol(:mko_, k, :_, cand)
            mc_old = Symbol(:mco_, k, :_, cand)
            push!(stmts, :($sw = $pk == $cand))
            push!(stmts, :($rk_old = $(r[k]); $rc_old = $(r[cand])))
            push!(stmts, :($(r[k]) = ifelse($sw, $rc_old, $rk_old)))
            push!(stmts, :($(r[cand]) = ifelse($sw, $rk_old, $rc_old)))
            push!(stmts, :($mk_old = $(m[k]); $mc_old = $(m[cand])))
            push!(stmts, :($(m[k]) = ifelse($sw, $mc_old, $mk_old)))
            push!(stmts, :($(m[cand]) = ifelse($sw, $mk_old, $mc_old)))
        end
    end

    for j in 1:(N - 1)
        col_j = (j - 1) * N
        rj = r[j]
        mj = m[j]
        for i in (j + 1):N
            lr = Symbol(:lr_, j, :_, i)
            li = Symbol(:li_, j, :_, i)
            push!(stmts, :($lr = R[$(col_j + i)]))
            push!(stmts, :($li = I[$(col_j + i)]))
            push!(stmts, :($(r[i]) = muladd(-$lr, $rj, muladd($li, $mj, $(r[i])))))
            push!(stmts, :($(m[i]) = muladd(-$lr, $mj, muladd(-$li, $rj, $(m[i])))))
        end
    end

    for j in N:-1:1
        col_j = (j - 1) * N
        ir = Symbol(:ir_, j)
        ii = Symbol(:ii_, j)
        yr = Symbol(:yr_, j)
        yi = Symbol(:yi_, j)
        push!(stmts, :($ir = inv_re[$j]))
        push!(stmts, :($ii = inv_im[$j]))
        push!(stmts, :($yr = muladd($(r[j]), $ir, -($(m[j]) * $ii))))
        push!(stmts, :($yi = muladd($(r[j]), $ii, $(m[j]) * $ir)))
        push!(stmts, :($(r[j]) = $yr))
        push!(stmts, :($(m[j]) = $yi))
        for i in 1:(j - 1)
            ur = Symbol(:ur_, j, :_, i)
            ui = Symbol(:ui_, j, :_, i)
            push!(stmts, :($ur = R[$(col_j + i)]))
            push!(stmts, :($ui = I[$(col_j + i)]))
            push!(stmts, :($(r[i]) = muladd(-$ur, $yr, muladd($ui, $yi, $(r[i])))))
            push!(stmts, :($(m[i]) = muladd(-$ur, $yi, muladd(-$ui, $yr, $(m[i])))))
        end
    end

    for i in 1:N
        push!(stmts, :(x[$i] = complex($(r[i]), $(m[i]))))
    end
    return quote
        $(Expr(:meta, :noinline))
        @inbounds begin
            $(stmts...)
            return x
        end
    end
end

function split_lu_ldiv_mem!(
        x::Memory{ComplexF64},
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        all_inv_valid::Bool,
        xr::Memory{Float64},
        xi::Memory{Float64},
        b::Memory{ComplexF64},
        row_scaling::Memory{Float64},
        scaled::Bool,
        n::Int,
    )
    if all_inv_valid && 2 <= n <= 8
        n == 2 && return split_lu_ldiv_small_mem!(Val(2), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        n == 3 && return split_lu_ldiv_small_mem!(Val(3), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        n == 4 && return split_lu_ldiv_small_mem!(Val(4), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        n == 5 && return split_lu_ldiv_small_mem!(Val(5), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        n == 6 && return split_lu_ldiv_small_mem!(Val(6), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        n == 7 && return split_lu_ldiv_small_mem!(Val(7), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
        return split_lu_ldiv_small_mem!(Val(8), x, R, I, ipiv, inv_re, inv_im, b, row_scaling, scaled)
    end
    @inbounds begin
        if scaled
            @simd ivdep for i in 1:n
                bi = b[i]
                di = row_scaling[i]
                xr[i] = real(bi) * di
                xi[i] = imag(bi) * di
            end
        else
            @simd ivdep for i in 1:n
                bi = b[i]
                xr[i] = real(bi)
                xi[i] = imag(bi)
            end
        end
        split_lu_solve_core!(xr, xi, R, I, ipiv, inv_re, inv_im, all_inv_valid, n)
        @simd ivdep for i in 1:n
            x[i] = complex(xr[i], xi[i])
        end
    end
    return x
end

function split_lu_ldiv!(
        x::AbstractVector{ComplexF64}, WS::MatrixWorkspace, b::AbstractVector{ComplexF64},
    )
    n = size(WS, 1)
    xr = WS.x_re
    xi = WS.x_im
    @inbounds if WS.scaled
        d = WS.row_scaling.mem
        k = 0
        for bi in b
            k += 1
            di = d[k]
            xr[k] = real(bi) * di
            xi[k] = imag(bi) * di
        end
    else
        k = 0
        for bi in b
            k += 1
            xr[k] = real(bi)
            xi[k] = imag(bi)
        end
    end
    split_lu_solve_core!(
        xr, xi, WS.lu_re, WS.lu_im, WS.lu.ipiv, WS.inv_re, WS.inv_im,
        WS.all_inv_valid, n,
    )
    k = 0
    @inbounds for idx in eachindex(x)
        k += 1
        x[idx] = complex(xr[k], xi[k])
    end
    return x
end

@noinline function split_qr_upper_solve_slow_mem!(
        br::Memory{Float64},
        bi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        qr_inv::Memory{Float64},
        m::Int,
        n::Int,
    )
    j = n
    @inbounds while j >= 1
        col_j = (j - 1) * m
        inv1 = qr_inv[j]
        if isfinite(inv1)
            yr = br[j] * inv1
            yi = bi[j] * inv1
        else
            d1 = R[col_j + j]
            yr = br[j] / d1
            yi = bi[j] / d1
        end
        br[j] = yr
        bi[j] = yi
        j == 1 && break
        col_jm1 = (j - 2) * m
        ur1 = R[col_j + j - 1]
        ui1 = I[col_j + j - 1]
        tr = muladd(-ur1, yr, muladd(ui1, yi, br[j - 1]))
        ti = muladd(-ur1, yi, muladd(-ui1, yr, bi[j - 1]))
        inv2 = qr_inv[j - 1]
        if isfinite(inv2)
            zr = tr * inv2
            zi = ti * inv2
        else
            d2 = R[col_jm1 + j - 1]
            zr = tr / d2
            zi = ti / d2
        end
        br[j - 1] = zr
        bi[j - 1] = zi
        @simd ivdep for i in 1:(j - 2)
            ur = R[col_j + i]
            ui = I[col_j + i]
            vr = R[col_jm1 + i]
            vi = I[col_jm1 + i]
            sr = muladd(-ur, yr, muladd(ui, yi, br[i]))
            si = muladd(-ur, yi, muladd(-ui, yr, bi[i]))
            br[i] = muladd(-vr, zr, muladd(vi, zi, sr))
            bi[i] = muladd(-vr, zi, muladd(-vi, zr, si))
        end
        j -= 2
    end
    return nothing
end

function split_qr_solve_core!(
        br::Memory{Float64},
        bi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        τr::Memory{Float64},
        τi::Memory{Float64},
        qr_inv::Memory{Float64},
        all_inv_valid::Bool,
        m::Int,
        n::Int,
    )
    @inbounds begin
        for k in 1:n
            col_k = (k - 1) * m
            sr = br[k]
            si = bi[k]
            @simd for i in (k + 1):m
                xr = R[col_k + i]
                xi = I[col_k + i]
                sr += xr * br[i] + xi * bi[i]
                si += xr * bi[i] - xi * br[i]
            end
            τrk = τr[k]
            τik = τi[k]
            vr = muladd(τrk, sr, τik * si)
            vi = muladd(τrk, si, -(τik * sr))
            br[k] -= vr
            bi[k] -= vi
            @simd ivdep for i in (k + 1):m
                xr = R[col_k + i]
                xi = I[col_k + i]
                br[i] = muladd(-xr, vr, muladd(xi, vi, br[i]))
                bi[i] = muladd(-xr, vi, muladd(-xi, vr, bi[i]))
            end
        end
        if all_inv_valid
            j = n
            while j >= 1
                col_j = (j - 1) * m
                inv1 = qr_inv[j]
                yr = br[j] * inv1
                yi = bi[j] * inv1
                br[j] = yr
                bi[j] = yi
                j == 1 && break
                col_jm1 = (j - 2) * m
                ur1 = R[col_j + j - 1]
                ui1 = I[col_j + j - 1]
                inv2 = qr_inv[j - 1]
                zr = muladd(-ur1, yr, muladd(ui1, yi, br[j - 1])) * inv2
                zi = muladd(-ur1, yi, muladd(-ui1, yr, bi[j - 1])) * inv2
                br[j - 1] = zr
                bi[j - 1] = zi
                @simd ivdep for i in 1:(j - 2)
                    ur = R[col_j + i]
                    ui = I[col_j + i]
                    vr = R[col_jm1 + i]
                    vi = I[col_jm1 + i]
                    sr = muladd(-ur, yr, muladd(ui, yi, br[i]))
                    si = muladd(-ur, yi, muladd(-ui, yr, bi[i]))
                    br[i] = muladd(-vr, zr, muladd(vi, zi, sr))
                    bi[i] = muladd(-vr, zi, muladd(-vi, zr, si))
                end
                j -= 2
            end
        else
            split_qr_upper_solve_slow_mem!(br, bi, R, I, qr_inv, m, n)
        end
    end
    return nothing
end

@noinline function split_qr_ldiv_mem!(
        x::Memory{ComplexF64},
        WS::MatrixWorkspace,
        b::Memory{ComplexF64},
        m::Int,
        n::Int,
    )
    br = WS.b_re
    bi = WS.b_im
    @inbounds begin
        @simd ivdep for i in 1:m
            z = b[i]
            br[i] = real(z)
            bi[i] = imag(z)
        end
        split_qr_solve_core!(
            br, bi, WS.qr_re, WS.qr_im, WS.τ_re, WS.τ_im,
            WS.qr_inv, WS.qr_all_inv_valid, m, n,
        )
        @simd ivdep for i in 1:n
            x[i] = complex(br[i], bi[i])
        end
    end
    return x
end

function split_qr_ldiv!(
        x::AbstractVector{ComplexF64}, WS::MatrixWorkspace, b::AbstractVector{ComplexF64},
    )
    m, n = size(WS)
    br = WS.b_re
    bi = WS.b_im
    @inbounds begin
        k = 0
        for bk in b
            k += 1
            br[k] = real(bk)
            bi[k] = imag(bk)
        end
        split_qr_solve_core!(
            br, bi, WS.qr_re, WS.qr_im, WS.τ_re, WS.τ_im,
            WS.qr_inv, WS.qr_all_inv_valid, m, n,
        )
        k = 0
        for idx in eachindex(x)
            k += 1
            x[idx] = complex(br[k], bi[k])
        end
    end
    return x
end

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
        if WS.lapack_lu
            xmem = x.mem
            bmem = b.mem
            if WS.scaled
                d = WS.row_scaling.mem
                @inbounds @simd ivdep for i in 1:n
                    xmem[i] = bmem[i] * d[i]
                end
            elseif xmem !== bmem
                @inbounds @simd ivdep for i in 1:n
                    xmem[i] = bmem[i]
                end
            end
            LA.ldiv!(WS.lu, x)
        else
            split_lu_ldiv_mem!(
                x.mem, WS.lu_re, WS.lu_im, WS.lu.ipiv, WS.inv_re, WS.inv_im,
                WS.all_inv_valid, WS.x_re, WS.x_im, b.mem, WS.row_scaling.mem,
                WS.scaled, n,
            )
        end
    else
        split_qr_ldiv_mem!(x.mem, WS, b.mem, m, n)
    end
    return x
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, WS::MatrixWorkspace, b::AbstractVector{ComplexF64},
    )
    m, n = size(WS)
    (length(x) == n && length(b) == m) || throw_linalg_dim_mismatch()
    if (m, n) == (1, 1)
        @inbounds x[firstindex(x)] = b[firstindex(b)] / WS.A.mem[1]
        return x
    end
    WS.factorized || factorize!(WS)
    if m == n
        if WS.lapack_lu
            buf = WS.δx
            bmem = buf.mem
            @inbounds if WS.scaled
                d = WS.row_scaling.mem
                k = 0
                for bk in b
                    k += 1
                    bmem[k] = bk * d[k]
                end
            else
                k = 0
                for bk in b
                    k += 1
                    bmem[k] = bk
                end
            end
            LA.ldiv!(WS.lu, buf)
            @inbounds begin
                k = 0
                for idx in eachindex(x)
                    k += 1
                    x[idx] = bmem[k]
                end
            end
        else
            split_lu_ldiv!(x, WS, b)
        end
    else
        split_qr_ldiv!(x, WS, b)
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

function split_lu_ldiv_adj_core!(
        xr::Memory{Float64},
        xi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        n::Int,
        start_j::Int = 1,
    )
    @inbounds begin
        j = start_j
        while j < n
            col_j = (j - 1) * n
            col_j1 = j * n
            zr1 = xr[j]
            zi1 = xi[j]
            zr2 = xr[j + 1]
            zi2 = xi[j + 1]
            @simd for i in start_j:(j - 1)
                xri = xr[i]
                xii = xi[i]
                ur1 = R[col_j + i]
                ui1 = I[col_j + i]
                ur2 = R[col_j1 + i]
                ui2 = I[col_j1 + i]
                zr1 = muladd(-ur1, xri, muladd(-ui1, xii, zr1))
                zi1 = muladd(-ur1, xii, muladd(ui1, xri, zi1))
                zr2 = muladd(-ur2, xri, muladd(-ui2, xii, zr2))
                zi2 = muladd(-ur2, xii, muladd(ui2, xri, zi2))
            end
            ir1 = inv_re[j]
            ii1 = inv_im[j]
            yr1 = muladd(zr1, ir1, zi1 * ii1)
            yi1 = muladd(zi1, ir1, -(zr1 * ii1))
            xr[j] = yr1
            xi[j] = yi1

            ur12 = R[col_j1 + j]
            ui12 = I[col_j1 + j]
            zr2 = muladd(-ur12, yr1, muladd(-ui12, yi1, zr2))
            zi2 = muladd(-ur12, yi1, muladd(ui12, yr1, zi2))
            ir2 = inv_re[j + 1]
            ii2 = inv_im[j + 1]
            xr[j + 1] = muladd(zr2, ir2, zi2 * ii2)
            xi[j + 1] = muladd(zi2, ir2, -(zr2 * ii2))
            j += 2
        end
        if j == n
            col_n = (n - 1) * n
            zr = xr[n]
            zi = xi[n]
            @simd for i in start_j:(n - 1)
                xri = xr[i]
                xii = xi[i]
                ur = R[col_n + i]
                ui = I[col_n + i]
                zr = muladd(-ur, xri, muladd(-ui, xii, zr))
                zi = muladd(-ur, xii, muladd(ui, xri, zi))
            end
            ir = inv_re[n]
            ii = inv_im[n]
            xr[n] = muladd(zr, ir, zi * ii)
            xi[n] = muladd(zi, ir, -(zr * ii))
        end

        j = n
        while j >= 2
            col_j = (j - 1) * n
            col_jm1 = (j - 2) * n
            zr1 = xr[j]
            zi1 = xi[j]
            zr2 = xr[j - 1]
            zi2 = xi[j - 1]
            @simd for i in (j + 1):n
                xri = xr[i]
                xii = xi[i]
                lr1 = R[col_j + i]
                li1 = I[col_j + i]
                lr2 = R[col_jm1 + i]
                li2 = I[col_jm1 + i]
                zr1 = muladd(-lr1, xri, muladd(-li1, xii, zr1))
                zi1 = muladd(-lr1, xii, muladd(li1, xri, zi1))
                zr2 = muladd(-lr2, xri, muladd(-li2, xii, zr2))
                zi2 = muladd(-lr2, xii, muladd(li2, xri, zi2))
            end
            xr[j] = zr1
            xi[j] = zi1
            lr21 = R[col_jm1 + j]
            li21 = I[col_jm1 + j]
            xr[j - 1] = muladd(-lr21, zr1, muladd(-li21, zi1, zr2))
            xi[j - 1] = muladd(-lr21, zi1, muladd(li21, zr1, zi2))
            j -= 2
        end
        if j == 1
            zr = xr[1]
            zi = xi[1]
            @simd for i in 2:n
                xri = xr[i]
                xii = xi[i]
                lr = R[i]
                li = I[i]
                zr = muladd(-lr, xri, muladd(-li, xii, zr))
                zi = muladd(-lr, xii, muladd(li, xri, zi))
            end
            xr[1] = zr
            xi[1] = zi
        end

        i = n
        while i >= 1
            p = ipiv[i]
            if i != p
                xr[i], xr[p] = xr[p], xr[i]
                xi[i], xi[p] = xi[p], xi[i]
            end
            i -= 1
        end
    end
    return nothing
end

# Above this square size, solving all `n` right-hand columns in place with BLAS-3
# `ldiv!(lu, shifted_A)` (`zgetrs!`) beats 2-column split LU solves.
const LAPACK_FROB_MIN = 24

# Squared Frobenius norm of `ws \ ((shifted_A - ws.A) * inv_h)`, solving all `n` columns
# in place via BLAS-3 `zgetrs!` for `n >= LAPACK_FROB_MIN` and two columns per pass over
# the split LU factors on smaller square in-window workspaces.
function frobenius_ldiv_diff_norm2!(
        ws::MatrixWorkspace,
        shifted_A::FSMat{ComplexF64},
        inv_h::Float64,
        r::FSVec{ComplexF64},
        Δx::FSVec{ComplexF64},
    )::Float64
    m, n = size(ws)
    (size(shifted_A) == (m, n) && length(r) == m && length(Δx) == n) ||
        throw_linalg_dim_mismatch()
    n == 0 && return 0.0
    if (m, n) == (1, 1)
        @inbounds d = (shifted_A.mem[1] - ws.A.mem[1]) * inv_h
        @inbounds return abs2(d / ws.A.mem[1])
    end
    ws.factorized || factorize!(ws)
    if m == n && (ws.lapack_lu || (n >= LAPACK_FROB_MIN && HAS_INT64_BLASINT))
        Amem = ws.A.mem
        Smem = shifted_A.mem
        if ws.scaled
            d_row = ws.row_scaling.mem
            @inbounds for j in 1:n
                off = (j - 1) * n
                @simd ivdep for i in 1:n
                    Smem[off + i] = (Smem[off + i] - Amem[off + i]) * (inv_h * d_row[i])
                end
            end
        else
            nn = n * n
            @inbounds @simd ivdep for idx in 1:nn
                Smem[idx] = (Smem[idx] - Amem[idx]) * inv_h
            end
        end
        lu = synced_lu!(ws)
        LA.ldiv!(lu, shifted_A)
        γ² = 0.0
        nn = n * n
        @inbounds @simd for idx in 1:nn
            z = Smem[idx]
            γ² = muladd(real(z), real(z), muladd(imag(z), imag(z), γ²))
        end
        return γ²
    end
    if m == n && ws.all_inv_valid
        R = ws.lu_re
        I = ws.lu_im
        ipiv = ws.lu.ipiv
        inv_re = ws.inv_re
        inv_im = ws.inv_im
        xr = ws.x_re
        xi = ws.x_im
        Amem = ws.A.mem
        Smem = shifted_A.mem
        d_row = ws.row_scaling.mem
        scaled = ws.scaled

        γ² = 0.0
        rhs = 1
        @inbounds while rhs < n
            off1 = (rhs - 1) * n
            off2 = rhs * n
            if scaled
                @simd ivdep for i in 1:n
                    s = inv_h * d_row[i]
                    z1 = Smem[off1 + i] - Amem[off1 + i]
                    z2 = Smem[off2 + i] - Amem[off2 + i]
                    xr[i] = real(z1) * s
                    xi[i] = imag(z1) * s
                    xr[n + i] = real(z2) * s
                    xi[n + i] = imag(z2) * s
                end
            else
                @simd ivdep for i in 1:n
                    z1 = Smem[off1 + i] - Amem[off1 + i]
                    z2 = Smem[off2 + i] - Amem[off2 + i]
                    xr[i] = real(z1) * inv_h
                    xi[i] = imag(z1) * inv_h
                    xr[n + i] = real(z2) * inv_h
                    xi[n + i] = imag(z2) * inv_h
                end
            end
            for i in 1:n
                p = ipiv[i]
                if p != i
                    xr[i], xr[p] = xr[p], xr[i]
                    xi[i], xi[p] = xi[p], xi[i]
                    xr[n + i], xr[n + p] = xr[n + p], xr[n + i]
                    xi[n + i], xi[n + p] = xi[n + p], xi[n + i]
                end
            end
            j = 1
            while j < n
                col_j = (j - 1) * n
                col_j1 = j * n
                b1r = xr[j]
                b1i = xi[j]
                b2r = xr[n + j]
                b2i = xi[n + j]
                lr1 = R[col_j + j + 1]
                li1 = I[col_j + j + 1]
                c1r = muladd(-lr1, b1r, muladd(li1, b1i, xr[j + 1]))
                c1i = muladd(-lr1, b1i, muladd(-li1, b1r, xi[j + 1]))
                c2r = muladd(-lr1, b2r, muladd(li1, b2i, xr[n + j + 1]))
                c2i = muladd(-lr1, b2i, muladd(-li1, b2r, xi[n + j + 1]))
                xr[j + 1] = c1r
                xi[j + 1] = c1i
                xr[n + j + 1] = c2r
                xi[n + j + 1] = c2i
                @simd ivdep for i in (j + 2):n
                    lr = R[col_j + i]
                    li = I[col_j + i]
                    mr = R[col_j1 + i]
                    mi = I[col_j1 + i]
                    s1r = muladd(-lr, b1r, muladd(li, b1i, xr[i]))
                    s1i = muladd(-lr, b1i, muladd(-li, b1r, xi[i]))
                    xr[i] = muladd(-mr, c1r, muladd(mi, c1i, s1r))
                    xi[i] = muladd(-mr, c1i, muladd(-mi, c1r, s1i))
                    s2r = muladd(-lr, b2r, muladd(li, b2i, xr[n + i]))
                    s2i = muladd(-lr, b2i, muladd(-li, b2r, xi[n + i]))
                    xr[n + i] = muladd(-mr, c2r, muladd(mi, c2i, s2r))
                    xi[n + i] = muladd(-mr, c2i, muladd(-mi, c2r, s2i))
                end
                j += 2
            end
            j = n
            while j >= 1
                col_j = (j - 1) * n
                ir1_d = inv_re[j]
                ii1_d = inv_im[j]
                x1rj = xr[j]
                x1ij = xi[j]
                y1r = muladd(x1rj, ir1_d, -(x1ij * ii1_d))
                y1i = muladd(x1rj, ii1_d, x1ij * ir1_d)
                x2rj = xr[n + j]
                x2ij = xi[n + j]
                y2r = muladd(x2rj, ir1_d, -(x2ij * ii1_d))
                y2i = muladd(x2rj, ii1_d, x2ij * ir1_d)
                γ² = muladd(y1r, y1r, muladd(y1i, y1i, muladd(y2r, y2r, muladd(y2i, y2i, γ²))))
                j == 1 && break
                col_jm1 = (j - 2) * n
                ur1 = R[col_j + j - 1]
                ui1 = I[col_j + j - 1]
                ir2_d = inv_re[j - 1]
                ii2_d = inv_im[j - 1]
                t1r = muladd(-ur1, y1r, muladd(ui1, y1i, xr[j - 1]))
                t1i = muladd(-ur1, y1i, muladd(-ui1, y1r, xi[j - 1]))
                z1r = muladd(t1r, ir2_d, -(t1i * ii2_d))
                z1i = muladd(t1r, ii2_d, t1i * ir2_d)
                t2r = muladd(-ur1, y2r, muladd(ui1, y2i, xr[n + j - 1]))
                t2i = muladd(-ur1, y2i, muladd(-ui1, y2r, xi[n + j - 1]))
                z2r = muladd(t2r, ir2_d, -(t2i * ii2_d))
                z2i = muladd(t2r, ii2_d, t2i * ir2_d)
                γ² = muladd(z1r, z1r, muladd(z1i, z1i, muladd(z2r, z2r, muladd(z2i, z2i, γ²))))
                @simd ivdep for i in 1:(j - 2)
                    ur = R[col_j + i]
                    ui = I[col_j + i]
                    vr = R[col_jm1 + i]
                    vi = I[col_jm1 + i]
                    s1r = muladd(-ur, y1r, muladd(ui, y1i, xr[i]))
                    s1i = muladd(-ur, y1i, muladd(-ui, y1r, xi[i]))
                    xr[i] = muladd(-vr, z1r, muladd(vi, z1i, s1r))
                    xi[i] = muladd(-vr, z1i, muladd(-vi, z1r, s1i))
                    s2r = muladd(-ur, y2r, muladd(ui, y2i, xr[n + i]))
                    s2i = muladd(-ur, y2i, muladd(-ui, y2r, xi[n + i]))
                    xr[n + i] = muladd(-vr, z2r, muladd(vi, z2i, s2r))
                    xi[n + i] = muladd(-vr, z2i, muladd(-vi, z2r, s2i))
                end
                j -= 2
            end
            rhs += 2
        end
        if rhs == n
            off = (n - 1) * n
            @inbounds if scaled
                @simd ivdep for i in 1:n
                    s = inv_h * d_row[i]
                    z = Smem[off + i] - Amem[off + i]
                    xr[i] = real(z) * s
                    xi[i] = imag(z) * s
                end
            else
                @simd ivdep for i in 1:n
                    z = Smem[off + i] - Amem[off + i]
                    xr[i] = real(z) * inv_h
                    xi[i] = imag(z) * inv_h
                end
            end
            split_lu_solve_core!(xr, xi, R, I, ipiv, inv_re, inv_im, true, n)
            @inbounds @simd for i in 1:n
                γ² = muladd(xr[i], xr[i], muladd(xi[i], xi[i], γ²))
            end
        end
        return γ²
    end

    rmem = r.mem
    Δxmem = Δx.mem
    Amem = ws.A.mem
    Smem = shifted_A.mem
    γ² = 0.0
    @inbounds for j in 1:n
        col_j = (j - 1) * m
        @simd ivdep for i in 1:m
            rmem[i] = (Smem[col_j + i] - Amem[col_j + i]) * inv_h
        end
        LA.ldiv!(Δx, ws, r)
        for i in 1:n
            γ² += abs2(Δxmem[i])
        end
    end
    return γ²
end
