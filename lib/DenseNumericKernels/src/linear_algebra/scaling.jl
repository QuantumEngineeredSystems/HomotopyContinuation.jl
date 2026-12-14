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
