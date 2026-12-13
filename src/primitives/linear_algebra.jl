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
    const lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}
    const lu_re::Memory{Float64}
    const lu_im::Memory{Float64}
    const x_re::Memory{Float64}
    const x_im::Memory{Float64}
    const inv_re::Memory{Float64}
    const inv_im::Memory{Float64}
    all_inv_valid::Bool
    lu_synced::Bool
    const qr::QRFact
    const qr_re::Memory{Float64}
    const qr_im::Memory{Float64}
    const τ_re::Memory{Float64}
    const τ_im::Memory{Float64}
    const b_re::Memory{Float64}
    const b_im::Memory{Float64}
    const qr_inv::Memory{Float64}
    qr_all_inv_valid::Bool
    qr_synced::Bool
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
    sq_len = m == n ? n * n : 0
    vec_len = m == n ? n : 0
    x_vec_len = m == n ? 2 * n : 0
    lu_re = Memory{Float64}(undef, sq_len)
    lu_im = Memory{Float64}(undef, sq_len)
    x_re = Memory{Float64}(undef, x_vec_len)
    x_im = Memory{Float64}(undef, x_vec_len)
    inv_re = Memory{Float64}(undef, vec_len)
    inv_im = Memory{Float64}(undef, vec_len)

    # A plain Matrix, since `qr!` on an FSMat returns a QRCompactWY.
    qr_factors = m == n ? Matrix{ComplexF64}(undef, 0, 0) :
        Matrix{ComplexF64}(undef, m, n)
    qr = LA.QR(qr_factors, Vector{ComplexF64}(undef, size(qr_factors, 2)))
    qr_mn = m == n ? 0 : m * n
    qr_m = m == n ? 0 : m
    qr_n = m == n ? 0 : n
    qr_re = Memory{Float64}(undef, qr_mn)
    qr_im = Memory{Float64}(undef, qr_mn)
    τ_re = Memory{Float64}(undef, qr_n)
    τ_im = Memory{Float64}(undef, qr_n)
    b_re = Memory{Float64}(undef, qr_m)
    b_im = Memory{Float64}(undef, qr_m)
    qr_inv = Memory{Float64}(undef, qr_n)

    r = FSVec{ComplexF64}(zeros(ComplexF64, m))
    r̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, m))
    x̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, n))
    δx = FSVec{ComplexF64}(zeros(ComplexF64, n))
    inf_norm_est_work = FSVec{ComplexF64}(Vector{ComplexF64}(undef, n))
    inf_norm_est_rwork = FSVec{Float64}(Vector{Float64}(undef, n))

    return MatrixWorkspace(
        A, false, lu, lu_re, lu_im, x_re, x_im, inv_re, inv_im, false, false,
        qr, qr_re, qr_im, τ_re, τ_im, b_re, b_im, qr_inv, false, false,
        row_scaling, false,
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
    MW.lu_synced = false
    MW.qr_synced = false
    return MW
end

# Rank-2 elimination halves trailing-submatrix traffic and wins for both even and
# odd sizes from n = 16 upward.
const SPLIT_LU_RANK2_MIN = 16

const LU_FAST_WINDOW_LOW = reinterpret(UInt64, 0x1p-996)
const LU_FAST_WINDOW_SPAN = reinterpret(UInt64, 0x1p996) - LU_FAST_WINDOW_LOW
@inline in_lu_fast_window(d::Float64)::Bool =
    reinterpret(UInt64, d) - LU_FAST_WINDOW_LOW < LU_FAST_WINDOW_SPAN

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
        in_lu_fast_window(amax) ||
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
                R[col_j + k + 1] = muladd(-lr1, br, muladd(li1, bi, R[col_j + k + 1]))
                I[col_j + k + 1] = muladd(-lr1, bi, muladd(-li1, br, I[col_j + k + 1]))
            end
            for j in (k + 2):n
                col_j = (j - 1) * n
                br = R[col_j + k]
                bi = I[col_j + k]
                cr = R[col_j + k + 1]
                ci = I[col_j + k + 1]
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
        push!(stmts, :(in_lu_fast_window($amax) || return false))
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

function split_lu_mem!(WS::MatrixWorkspace, n::Int)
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

# Separate real and imaginary arrays keep Householder reductions and trailing
# column updates contiguous for packed Float64 FMA vectorization; the diagonal
# of R is real and mirrored into `qr.factors` for overdetermined condition checks.
function split_qr_mem!(WS::MatrixWorkspace, m::Int, n::Int)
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
            if in_lu_fast_window(normu2)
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
    WS.qr_synced = false
    return WS
end

function synced_qr!(WS::MatrixWorkspace)::QRFact
    WS.factorized || factorize!(WS)
    if !WS.qr_synced
        F = WS.qr.factors
        τ = WS.qr.τ
        R = WS.qr_re
        I = WS.qr_im
        τr = WS.τ_re
        τi = WS.τ_im
        m, n = size(WS)
        @inbounds for j in 1:n
            col_j = (j - 1) * m
            @simd ivdep for i in 1:m
                F[i, j] = complex(R[col_j + i], I[col_j + i])
            end
            τ[j] = complex(τr[j], τi[j])
        end
        WS.qr_synced = true
    end
    return WS.qr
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

@inline function split_lu_solve_core!(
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

@inline function split_lu_ldiv_mem!(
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

@inline function split_qr_solve_core!(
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

@noinline throw_linalg_dim_mismatch() =
    throw(DimensionMismatch("workspace and vector dimensions do not match"))

@inline function LA.ldiv!(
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
        split_lu_ldiv_mem!(
            x.mem, WS.lu_re, WS.lu_im, WS.lu.ipiv, WS.inv_re, WS.inv_im,
            WS.all_inv_valid, WS.x_re, WS.x_im, b.mem, WS.row_scaling.mem,
            WS.scaled, n,
        )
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
        split_lu_ldiv!(x, WS, b)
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

@inline function split_lu_ldiv_adj_core!(
        xr::Memory{Float64},
        xi::Memory{Float64},
        R::Memory{Float64},
        I::Memory{Float64},
        ipiv::Vector{Int64},
        inv_re::Memory{Float64},
        inv_im::Memory{Float64},
        n::Int,
    )
    @inbounds begin
        j = 1
        while j < n
            col_j = (j - 1) * n
            col_j1 = j * n
            zr1 = xr[j]
            zi1 = xi[j]
            zr2 = xr[j + 1]
            zi2 = xi[j + 1]
            @simd for i in 1:(j - 1)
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
            @simd for i in 1:(n - 1)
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

# Squared Frobenius norm of `ws \ ((shifted_A - ws.A) * inv_h)`, solving two
# right-hand columns per pass over the split LU factors on square in-window workspaces.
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

@generated function skeel_small_accum!(
        ::Val{N},
        dmem::Memory{Float64},
        Amem::Memory{ComplexF64},
        cmem::Memory{Float64},
    )::Float64 where {N}
    stmts = Expr[]
    for j in 1:N
        push!(stmts, :($(Symbol(:c_, j)) = cmem[$j]))
    end
    for j in 1:N
        col = (j - 1) * N
        cj = Symbol(:c_, j)
        for i in 1:N
            a = Symbol(:a_, i, :_, j)
            si = Symbol(:s_, i)
            push!(stmts, :($a = fast_abs(Amem[$(col + i)])))
            if j == 1
                push!(stmts, :($si = $a * $cj))
            else
                push!(stmts, :($si = muladd($a, $cj, $si)))
            end
        end
    end
    push!(stmts, :(dmax = s_1))
    for i in 1:N
        si = Symbol(:s_, i)
        push!(stmts, :(dmem[$i] = $si))
        i > 1 && push!(stmts, :(dmax = max(dmax, $si)))
    end
    return quote
        $(Expr(:meta, :noinline))
        @inbounds begin
            $(stmts...)
            return dmax
        end
    end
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
    dmax = if 2 <= n <= 8
        n == 2 ? skeel_small_accum!(Val(2), dmem, Amem, cmem) :
            n == 3 ? skeel_small_accum!(Val(3), dmem, Amem, cmem) :
            n == 4 ? skeel_small_accum!(Val(4), dmem, Amem, cmem) :
            n == 5 ? skeel_small_accum!(Val(5), dmem, Amem, cmem) :
            n == 6 ? skeel_small_accum!(Val(6), dmem, Amem, cmem) :
            n == 7 ? skeel_small_accum!(Val(7), dmem, Amem, cmem) :
            skeel_small_accum!(Val(8), dmem, Amem, cmem)
    else
        @inbounds for i in 1:n
            dmem[i] = 0.0
        end
        @inbounds for j in 1:n
            cj = cmem[j]
            col_j = (j - 1) * n
            @simd ivdep for i in 1:n
                dmem[i] += fast_abs(Amem[col_j + i]) * cj
            end
        end
        m0 = n > 0 ? @inbounds(dmem[1]) : 0.0
        @inbounds for i in 2:n
            m0 = max(m0, dmem[i])
        end
        m0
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
    W.lu_synced = false
    W.qr_synced = false
    return W
end

@generated function residual_small_mem!(
        ::Val{N},
        rmem::Memory{ComplexF64},
        Amem::Memory{ComplexF64},
        xmem::Memory{ComplexF64},
        bmem::Memory{ComplexF64},
    )::Nothing where {N}
    sr = [Symbol(:sr_, i) for i in 1:N]
    si = [Symbol(:si_, i) for i in 1:N]
    stmts = Expr[]
    for j in 1:N
        col = (j - 1) * N
        xj = Symbol(:xj_, j)
        xjr = Symbol(:xjr_, j)
        xji = Symbol(:xji_, j)
        push!(stmts, :($xj = xmem[$j]; $xjr = real($xj); $xji = imag($xj)))
        for i in 1:N
            a = Symbol(:a_, i, :_, j)
            ar = Symbol(:ar_, i, :_, j)
            ai = Symbol(:ai_, i, :_, j)
            push!(stmts, :($a = Amem[$(col + i)]; $ar = real($a); $ai = imag($a)))
            if j == 1
                push!(stmts, :($(sr[i]) = muladd($ar, $xjr, -($ai * $xji))))
                push!(stmts, :($(si[i]) = muladd($ar, $xji, $ai * $xjr)))
            else
                push!(stmts, :($(sr[i]) = muladd($ar, $xjr, muladd(-$ai, $xji, $(sr[i])))))
                push!(stmts, :($(si[i]) = muladd($ar, $xji, muladd($ai, $xjr, $(si[i])))))
            end
        end
    end
    for i in 1:N
        bi = Symbol(:b_, i)
        push!(stmts, :($bi = bmem[$i]))
        push!(stmts, :(rmem[$i] = complex($(sr[i]) - real($bi), $(si[i]) - imag($bi))))
    end
    return quote
        $(Expr(:meta, :noinline))
        @inbounds begin
            $(stmts...)
            return nothing
        end
    end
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
    if m == n && 3 <= n <= 8
        n == 3 ? residual_small_mem!(Val(3), rmem, Amem, xmem, bmem) :
            n == 4 ? residual_small_mem!(Val(4), rmem, Amem, xmem, bmem) :
            n == 5 ? residual_small_mem!(Val(5), rmem, Amem, xmem, bmem) :
            n == 6 ? residual_small_mem!(Val(6), rmem, Amem, xmem, bmem) :
            n == 7 ? residual_small_mem!(Val(7), rmem, Amem, xmem, bmem) :
            residual_small_mem!(Val(8), rmem, Amem, xmem, bmem)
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

function split_higham_inverse_inf_norm_est!(
        WS::MatrixWorkspace,
        col_mem::Memory{Float64},
        has_col_scaling::Bool,
    )::Float64
    n = size(WS, 1)
    n == 0 && return 0.0
    R = WS.lu_re
    I = WS.lu_im
    ipiv = WS.lu.ipiv
    inv_re = WS.inv_re
    inv_im = WS.inv_im
    xr = WS.x_re
    xi = WS.x_im
    x = WS.inf_norm_est_rwork.mem
    row_mem = WS.row_scaling.mem
    scaled = WS.scaled

    @inbounds begin
        inv_n = inv(n)
        if has_col_scaling
            @simd ivdep for i in 1:n
                xr[i] = inv_n / col_mem[i]
                xi[i] = 0.0
            end
        else
            @simd ivdep for i in 1:n
                xr[i] = inv_n
                xi[i] = 0.0
            end
        end

        split_lu_ldiv_adj_core!(xr, xi, R, I, ipiv, inv_re, inv_im, n)

        γ = 0.0
        for i in 1:n
            yr = xr[i]
            yi = xi[i]
            if scaled
                di = row_mem[i]
                yr *= di
                yi *= di
            end
            ay = sqrt(muladd(yr, yr, yi * yi))
            γ += ay
            if iszero(ay)
                ξr = 1.0
                ξi = 0.0
            else
                ξr = yr / ay
                ξi = yi / ay
            end
            if scaled
                di = row_mem[i]
                ξr *= di
                ξi *= di
            end
            xr[i] = ξr
            xi[i] = ξi
        end

        split_lu_solve_core!(xr, xi, R, I, ipiv, inv_re, inv_im, true, n)

        if has_col_scaling
            @simd ivdep for i in 1:n
                x[i] = xr[i] / col_mem[i]
            end
        else
            @simd ivdep for i in 1:n
                x[i] = xr[i]
            end
        end

        j = 1
        max_xi = abs(x[1])
        for i in 2:n
            abs_xi = abs(x[i])
            if abs_xi > max_xi
                j = i
                max_xi = abs_xi
            end
        end

        @simd ivdep for i in 1:n
            xr[i] = 0.0
            xi[i] = 0.0
        end
        xr[j] = has_col_scaling ? inv(col_mem[j]) : 1.0

        split_lu_ldiv_adj_core!(xr, xi, R, I, ipiv, inv_re, inv_im, n)

        γ̄ = γ
        γ = 0.0
        if scaled
            for i in 1:n
                di = row_mem[i]
                yr = xr[i] * di
                yi = xi[i] * di
                γ += sqrt(muladd(yr, yr, yi * yi))
            end
        else
            for i in 1:n
                yr = xr[i]
                yi = xi[i]
                γ += sqrt(muladd(yr, yr, yi * yi))
            end
        end

        if γ <= γ̄
            γ = γ̄
        end
    end
    return nanmin(γ, Inf)
end

function inverse_inf_norm_est(WS::MatrixWorkspace)::Float64
    m, n = size(WS)
    m == n || return Inf
    WS.factorized || factorize!(WS)
    if WS.all_inv_valid
        return split_higham_inverse_inf_norm_est!(WS, WS.row_scaling.mem, false)
    end
    lu = synced_lu!(WS)
    work = WS.inf_norm_est_work
    rwork = WS.inf_norm_est_rwork
    return if WS.scaled
        d = WS.row_scaling
        row_unscale = (v, i) -> v * @inbounds(d[i])
        higham_inverse_inf_norm_est(lu, work, rwork, row_unscale, row_unscale, unscaled)
    else
        higham_inverse_inf_norm_est(lu, work, rwork, unscaled, unscaled, unscaled)
    end
end

function scaled_inverse_inf_norm_est!(
        WS::MatrixWorkspace,
        col_scaling::FSVec{Float64},
    )::Float64
    m, n = size(WS)
    length(col_scaling) == n || throw_linalg_dim_mismatch()
    m == n || return Inf
    WS.factorized || factorize!(WS)
    if WS.all_inv_valid
        return split_higham_inverse_inf_norm_est!(WS, col_scaling.mem, true)
    end
    lu = synced_lu!(WS)
    return scaled_inverse_inf_norm_est(
        lu, col_scaling, WS.row_scaling, WS.scaled,
        WS.inf_norm_est_work, WS.inf_norm_est_rwork,
    )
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

mutable struct Jacobian
    const workspace::MatrixWorkspace
    factorizations::Int
    ldivs::Int
end

Jacobian(workspace::MatrixWorkspace) = Jacobian(workspace, 0, 0)

function updated!(J::Jacobian)
    updated!(J.workspace)
    return J
end

function init!(J::Jacobian)
    J.factorizations = 0
    J.ldivs = 0
    return J
end

Base.size(J::Jacobian) = size(J.workspace)

@inline function LA.ldiv!(
        x::FSVec{ComplexF64}, J::Jacobian, b::FSVec{ComplexF64},
    )
    WS = J.workspace
    J.factorizations += Int(!WS.factorized)
    LA.ldiv!(x, WS, b)
    J.ldivs += 1
    return x
end

@inline function LA.ldiv!(
        x::FSVec{ComplexF64},
        J::Jacobian,
        b::FSVec{ComplexF64},
        w::WeightedNorm,
    )
    WS = J.workspace
    m, n = size(WS)
    if m == n && !WS.factorized
        skeel_row_scaling!(WS.row_scaling, WS.A, w.weights)
        apply_row_scaling!(WS)
    end
    return LA.ldiv!(x, J, b)
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, J::Jacobian, b::AbstractVector{ComplexF64},
    )
    WS = J.workspace
    J.factorizations += Int(!WS.factorized)
    LA.ldiv!(x, WS, b)
    J.ldivs += 1
    return x
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64},
        J::Jacobian,
        b::AbstractVector{ComplexF64},
        w::WeightedNorm,
    )
    WS = J.workspace
    m, n = size(WS)
    if m == n && !WS.factorized
        skeel_row_scaling!(WS, w.weights)
        apply_row_scaling!(WS)
    end
    return LA.ldiv!(x, J, b)
end

LA.cond(J::Jacobian) = LA.cond(J.workspace)
