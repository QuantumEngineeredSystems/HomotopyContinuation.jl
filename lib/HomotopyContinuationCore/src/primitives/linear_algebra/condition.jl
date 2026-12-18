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
        if scaled
            for i in 1:n
                di = row_mem[i]
                yr = xr[i] * di
                yi = xi[i] * di
                ay = sqrt(muladd(yr, yr, yi * yi))
                γ += ay
                if iszero(ay)
                    xr[i] = di
                    xi[i] = 0.0
                else
                    inv_ay = inv(ay)
                    xr[i] = (yr * inv_ay) * di
                    xi[i] = (yi * inv_ay) * di
                end
            end
        else
            for i in 1:n
                yr = xr[i]
                yi = xi[i]
                ay = sqrt(muladd(yr, yr, yi * yi))
                γ += ay
                if iszero(ay)
                    xr[i] = 1.0
                    xi[i] = 0.0
                else
                    inv_ay = inv(ay)
                    xr[i] = yr * inv_ay
                    xi[i] = yi * inv_ay
                end
            end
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

        split_lu_ldiv_adj_core!(xr, xi, R, I, ipiv, inv_re, inv_im, n, j)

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

    use_lapack = n >= LAPACK_LU_MIN && HAS_INT64_BLASINT
    @inbounds for i in 1:n
        x[i] = col_unscale(inv(n), i)
    end

    @inbounds for i in 1:n
        y[i] = x[i]
    end
    use_lapack ? LA.ldiv!(lu', y) : lu_ldiv_adj!(y, lu, y)

    @inbounds for i in 1:n
        y[i] = adj_scale(y[i], i)
    end

    γ = sum(fast_abs, y)

    @inbounds for i in 1:n
        ay = fast_abs(y[i])
        ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] * inv(ay)
    end
    @inbounds for i in 1:n
        ξ[i] = fwd_scale(ξ[i], i)
    end

    use_lapack ? LA.ldiv!(lu, ξ) : lu_ldiv!(z, lu, ξ)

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
        use_lapack ? LA.ldiv!(lu', y) : lu_ldiv_adj!(y, lu, y)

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
            ξ[i] = iszero(ay) ? one(ComplexF64) : y[i] * inv(ay)
        end
        @inbounds for i in 1:n
            ξ[i] = fwd_scale(ξ[i], i)
        end

        use_lapack ? LA.ldiv!(lu, ξ) : lu_ldiv!(z, lu, ξ)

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

# Column-major accumulation into `row_sums` so every inner loop streams contiguously
# through `A` while propagating `NaN` entries faithfully via IEEE `max`.
function inf_norm_matrix!(
        row_sums::Memory{Float64},
        A::FSMat{ComplexF64},
        col_weight::F = unit_weight,
    )::Float64 where {F}
    m, n = size(A)
    m == 0 && return -Inf
    n == 0 && return 0.0
    Amem = A.mem
    @inbounds begin
        w1 = col_weight(1)
        @simd ivdep for i in 1:m
            row_sums[i] = fast_abs(Amem[i]) * w1
        end
        for j in 2:n
            wj = col_weight(j)
            col = (j - 1) * m
            @simd ivdep for i in 1:m
                row_sums[i] += fast_abs(Amem[col + i]) * wj
            end
        end
        norm_val = -Inf
        for i in 1:m
            norm_val = max(norm_val, row_sums[i])
        end
        return norm_val
    end
end

# A NaN entry gives a NaN norm, since the IEEE `max` propagates it where
# `@fastmath max` may drop it. Process 4 contiguous rows per pass over columns
# to avoid heap scratch while keeping column accesses cache-friendly.
function inf_norm_matrix(
        A::AbstractMatrix{ComplexF64}, col_weight::F = unit_weight,
    )::Float64 where {F}
    m, n = size(A)
    norm_val = -Inf
    i = 1
    @inbounds while i + 3 <= m
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for j in 1:n
            wj = col_weight(j)
            s0 += fast_abs(A[i, j]) * wj
            s1 += fast_abs(A[i + 1, j]) * wj
            s2 += fast_abs(A[i + 2, j]) * wj
            s3 += fast_abs(A[i + 3, j]) * wj
        end
        norm_val = max(norm_val, max(max(s0, s1), max(s2, s3)))
        i += 4
    end
    @inbounds while i <= m
        row_sum = 0.0
        for j in 1:n
            row_sum += fast_abs(A[i, j]) * col_weight(j)
        end
        norm_val = max(norm_val, row_sum)
        i += 1
    end
    return norm_val
end

function LA.cond(WS::MatrixWorkspace)
    m, n = size(WS)
    if m == n == 1
        a = WS.A[1, 1]
        isnan(a) && return NaN
        return iszero(a) ? Inf : 1.0
    end
    row_sums = m == n ? WS.inf_norm_est_rwork.mem : WS.b_re
    norm_A = inf_norm_matrix!(row_sums, WS.A, unit_weight)
    isnan(norm_A) && return NaN
    iszero(norm_A) && return Inf
    return norm_A * inverse_inf_norm_est(WS)
end

@inline function scaled_inf_norm_square!(
        A::FSMat{ComplexF64},
        col_scaling::FSVec{Float64},
        row_sums::Memory{Float64},
    )::Float64
    n = size(A, 1)
    (size(A, 2) == n && length(col_scaling) == n && length(row_sums) == n) ||
        throw_linalg_dim_mismatch()
    n == 0 && return -Inf
    Amem = A.mem
    cmem = col_scaling.mem
    @inbounds begin
        c1 = cmem[1]
        @simd ivdep for i in 1:n
            row_sums[i] = fast_abs(Amem[i]) * c1
        end
        for j in 2:n
            cj = cmem[j]
            col = (j - 1) * n
            @simd ivdep for i in 1:n
                row_sums[i] += fast_abs(Amem[col + i]) * cj
            end
        end
        norm_val = -Inf
        for i in 1:n
            norm_val = max(norm_val, row_sums[i])
        end
        return norm_val
    end
end

function scaled_cond_with_norm(
        ws::MatrixWorkspace, col_scaling::FSVec{Float64}, norm_A::Float64,
    )::Float64
    m, n = size(ws)
    if m == n == 1
        return inv(fast_abs(ws.A[1, 1]) * col_scaling[1])
    elseif m > n
        ws.factorized || factorize!(ws)
        rmax = -Inf
        rmin = Inf
        @inbounds for i in 1:n
            ri = fast_abs(ws.qr.factors[i, i]) * col_scaling[i]
            rmax = max(rmax, ri)
            rmin = min(rmin, ri)
        end
        (isnan(rmax) || isnan(rmin)) && return NaN
        return iszero(rmin) ? Inf : rmax / rmin
    else
        isnan(norm_A) && return NaN
        iszero(norm_A) && return Inf
        return norm_A * scaled_inverse_inf_norm_est!(ws, col_scaling)
    end
end

function scaled_cond(ws::MatrixWorkspace, col_scaling::FSVec{Float64})::Float64
    m, n = size(ws)
    if m == n && n > 1
        norm_A = scaled_inf_norm_square!(ws.A, col_scaling, ws.inf_norm_est_rwork.mem)
        return scaled_cond_with_norm(ws, col_scaling, norm_A)
    end
    return scaled_cond_with_norm(ws, col_scaling, 0.0)
end
