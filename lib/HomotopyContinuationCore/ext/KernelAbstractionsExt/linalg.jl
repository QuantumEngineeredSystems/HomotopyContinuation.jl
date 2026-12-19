@inline cabs1(z::Complex{T}) where {T} = abs(real(z)) + abs(imag(z))

# In-place SoA row-equilibrated partial-pivoting LU factorization on J[p, 1:n, 1:n].
# Stores row scale factors in `row_scale[p, i]` and `inv(U[k, k])` on the diagonal of `J`
# so back-substitution performs only multiplies and avoids repeated complex reciprocals.
@inline function lu_factorize_soa!(
        J, ipiv, row_scale, p::Int32, n::Int32, ::Type{T},
    )::Bool where {T}
    @inbounds begin
        for i in Int32(1):n
            rmax = zero(T)
            for j in Int32(1):n
                a = cabs1(J[p, i, j])
                if isnan(a)
                    return false
                end
                rmax = ifelse(a > rmax, a, rmax)
            end
            if !(rmax > zero(T)) || !isfinite(rmax)
                return false
            end
            s = inv(rmax)
            row_scale[p, i] = s
            for j in Int32(1):n
                J[p, i, j] = J[p, i, j] * s
            end
        end
        for k in Int32(1):n
            kp = k
            amax = cabs1(J[p, k, k])
            for i in (k + Int32(1)):n
                a = cabs1(J[p, i, k])
                if a > amax
                    amax = a
                    kp = i
                end
            end
            if !(amax > zero(T)) || !isfinite(amax)
                return false
            end
            ipiv[p, k] = kp
            if kp != k
                for j in Int32(1):n
                    tmp = J[p, k, j]
                    J[p, k, j] = J[p, kp, j]
                    J[p, kp, j] = tmp
                end
            end
            inv_piv = op_inv(J[p, k, k])
            J[p, k, k] = inv_piv
            for i in (k + Int32(1)):n
                l_ik = J[p, i, k] * inv_piv
                J[p, i, k] = l_ik
                for j in (k + Int32(1)):n
                    J[p, i, j] = J[p, i, j] - l_ik * J[p, k, j]
                end
            end
        end
    end
    return true
end

# Solve J * x = (+/-) b using equilibrated factored P * (D_r * J) = L * U with
# `row_scale[p, i] = (D_r)_{ii}` and `J[p, k, k] = inv(U[k, k])`.
# All row swaps must precede forward substitution because lu_factorize_soa!
# permutes every column of L alongside U.
@inline function lu_backsub_soa!(
        x_out, J, ipiv, row_scale, b_in, p::Int32, n::Int32, negate::Bool,
    )
    @inbounds begin
        for i in Int32(1):n
            bi = b_in[p, i] * row_scale[p, i]
            x_out[p, i] = negate ? -bi : bi
        end
        for k in Int32(1):n
            kp = ipiv[p, k]
            if kp != k
                tmp = x_out[p, k]
                x_out[p, k] = x_out[p, kp]
                x_out[p, kp] = tmp
            end
        end
        for k in Int32(1):n
            xk = x_out[p, k]
            for i in (k + Int32(1)):n
                x_out[p, i] = x_out[p, i] - J[p, i, k] * xk
            end
        end
        for k in n:Int32(-1):Int32(1)
            s = x_out[p, k]
            for j in (k + Int32(1)):n
                s = s - J[p, k, j] * x_out[p, j]
            end
            x_out[p, k] = s * J[p, k, k]
        end
    end
    return nothing
end

@inline function inf_norm_soa(v, p::Int32, n::Int32, ::Type{T})::T where {T}
    m = zero(T)
    @inbounds for i in Int32(1):n
        a = abs2(v[p, i])
        if isnan(a)
            return T(NaN)
        end
        m = ifelse(a > m, a, m)
    end
    return sqrt(m)
end

@inline function weighted_norm_soa(v, w, p::Int32, n::Int32, ::Type{T})::T where {T}
    m = zero(T)
    @inbounds for i in Int32(1):n
        wi = w[p, i]
        a = abs2(v[p, i]) / (wi * wi)
        if isnan(a)
            return T(NaN)
        end
        m = ifelse(a > m, a, m)
    end
    return sqrt(m)
end

@inline function update_weights_soa!(w, x, p::Int32, n::Int32, ::Type{T}) where {T}
    @inbounds for i in Int32(1):n
        a = sqrt(abs2(x[p, i]))
        w[p, i] = max(T(1.0e-4), a)
    end
    return nothing
end

# Record per-row scaled Jacobian norms ||J[p, i, :] * diag(w)||_1 into `row_norms_out[p, i]`
# before in-place LU overwrites `J`, returning ||J * diag(w)||_inf.
@inline function record_scaled_jac_rows_soa!(
        row_norms_out, J, w, p::Int32, n::Int32, ::Type{T} = Float64,
    )::T where {T <: AbstractFloat}
    j_inf = zero(T)
    @inbounds for i in Int32(1):n
        row_scale = zero(T)
        for j in Int32(1):n
            row_scale += T(sqrt(abs2(J[p, i, j]))) * w[p, j]
        end
        row_norms_out[p, i] = row_scale
        j_inf = max(j_inf, row_scale)
    end
    return j_inf
end

@inline function max_relative_residual_from_rows_soa(
        r, row_norms, p::Int32, n::Int32, ::Type{T} = Float64,
    )::T where {T <: AbstractFloat}
    worst_res = zero(T)
    @inbounds for i in Int32(1):n
        row_scale = T(real(row_norms[p, i]))
        rv = r[p, i]
        ri = sqrt(abs2(Complex{T}(T(real(rv)), T(imag(rv)))))
        row_res = isfinite(row_scale) ? ri / max(row_scale, one(T)) : T(NaN)
        worst_res = max(worst_res, row_res)
    end
    return worst_res
end

# Two-step column-scaled infinity-norm estimate of ||(J * diag(w))^{-1}||_inf * ||J * diag(w)||_inf.
@inline function estimate_scaled_cond_soa!(
        tmp_b, tmp_x, j_scaled_inf::T, J_lu, ipiv, row_scale, w, p::Int32, n::Int32,
        ::Type{T} = Float64,
    )::T where {T <: AbstractFloat}
    @inbounds begin
        for i in Int32(1):n
            tmp_b[p, i] = one(eltype(tmp_b))
        end
        lu_backsub_soa!(tmp_x, J_lu, ipiv, row_scale, tmp_b, p, n, false)
        inv_est = weighted_norm_soa(tmp_x, w, p, n, T)
        isfinite(inv_est) || return T(NaN)
        for i in Int32(1):n
            xi = tmp_x[p, i]
            ax = sqrt(abs2(xi))
            tmp_b[p, i] = ax > zero(ax) ? xi / ax : one(eltype(tmp_b))
        end
        lu_backsub_soa!(tmp_x, J_lu, ipiv, row_scale, tmp_b, p, n, false)
        inv_est2 = weighted_norm_soa(tmp_x, w, p, n, T)
        isfinite(inv_est2) || return T(NaN)
        return j_scaled_inf * max(inv_est, inv_est2)
    end
end

# Cooperative shared-memory row-equilibrated partial-pivoting LU factorization for `G` lanes
# sharing path `lp` inside a workgroup. Every `@synchronize()` is executed uniformly by all
# lanes in the workgroup; inactive paths predicate their memory writes with `path_active`.
@inline function lu_factorize_smem!(
        J_smem, piv_smem, scale_smem, ok_smem, kp_smem, inv_piv_smem,
        J_global, p::Int32, lp::Int32, lane::Int32, G::Int32, n::Int32,
        path_active::Bool, ::Type{T},
    )::Bool where {T}
    base_J = (lp - Int32(1)) * n * n
    base_v = (lp - Int32(1)) * n
    @inbounds begin
        if lane == Int32(1)
            ok_smem[lp] = path_active ? Int32(1) : Int32(0)
        end
        @synchronize()
        if path_active
            i = lane
            while i <= n
                rmax = zero(T)
                has_nan = false
                for j in Int32(1):n
                    val = J_global[p, i, j]
                    J_smem[base_J + (j - Int32(1)) * n + i] = val
                    a = cabs1(val)
                    has_nan |= isnan(a)
                    rmax = ifelse(a > rmax, a, rmax)
                end
                if has_nan || !(rmax > zero(T)) || !isfinite(rmax)
                    ok_smem[lp] = Int32(0)
                else
                    s = inv(rmax)
                    scale_smem[base_v + i] = s
                    for j in Int32(1):n
                        idx = base_J + (j - Int32(1)) * n + i
                        J_smem[idx] = J_smem[idx] * s
                    end
                end
                i += G
            end
        end
        @synchronize()
        for k in Int32(1):n
            if lane == Int32(1) && ok_smem[lp] == Int32(1)
                col_k = base_J + (k - Int32(1)) * n
                kp = k
                amax = cabs1(J_smem[col_k + k])
                for i in (k + Int32(1)):n
                    a = cabs1(J_smem[col_k + i])
                    if a > amax
                        amax = a
                        kp = i
                    end
                end
                if !(amax > zero(T)) || !isfinite(amax)
                    ok_smem[lp] = Int32(0)
                else
                    piv_smem[base_v + k] = kp
                    kp_smem[lp] = kp
                end
            end
            @synchronize()
            ok_local = ok_smem[lp] == Int32(1)
            if ok_local
                kp = kp_smem[lp]
                if kp != k
                    j = lane
                    while j <= n
                        col_j = base_J + (j - Int32(1)) * n
                        tmp = J_smem[col_j + k]
                        J_smem[col_j + k] = J_smem[col_j + kp]
                        J_smem[col_j + kp] = tmp
                        j += G
                    end
                end
            end
            @synchronize()
            if lane == Int32(1) && ok_local
                diag_idx = base_J + (k - Int32(1)) * n + k
                inv_piv = op_inv(J_smem[diag_idx])
                J_smem[diag_idx] = inv_piv
                inv_piv_smem[lp] = inv_piv
            end
            @synchronize()
            if ok_local
                inv_piv = inv_piv_smem[lp]
                col_k = base_J + (k - Int32(1)) * n
                i = k + lane
                while i <= n
                    l_ik = J_smem[col_k + i] * inv_piv
                    J_smem[col_k + i] = l_ik
                    for j in (k + Int32(1)):n
                        col_j = base_J + (j - Int32(1)) * n
                        J_smem[col_j + i] = J_smem[col_j + i] - l_ik * J_smem[col_j + k]
                    end
                    i += G
                end
            end
            @synchronize()
        end
        return ok_smem[lp] == Int32(1)
    end
end

# Cooperative shared-memory triangular solve using column-oriented forward and backward
# substitutions so all `G` lanes stride contiguously down columns of `J_smem`.
@inline function lu_backsub_smem!(
        x_out, rhs_smem, J_smem, piv_smem, scale_smem, b_in,
        p::Int32, lp::Int32, lane::Int32, G::Int32, n::Int32,
        path_active::Bool, negate::Bool,
    )
    base_J = (lp - Int32(1)) * n * n
    base_v = (lp - Int32(1)) * n
    @inbounds begin
        if path_active
            i = lane
            while i <= n
                bi = b_in[p, i] * scale_smem[base_v + i]
                rhs_smem[base_v + i] = negate ? -bi : bi
                i += G
            end
        end
        @synchronize()
        if lane == Int32(1) && path_active
            for k in Int32(1):n
                kp = piv_smem[base_v + k]
                if kp != k
                    tmp = rhs_smem[base_v + k]
                    rhs_smem[base_v + k] = rhs_smem[base_v + kp]
                    rhs_smem[base_v + kp] = tmp
                end
            end
        end
        @synchronize()
        for k in Int32(1):n
            if path_active
                xk = rhs_smem[base_v + k]
                col_k = base_J + (k - Int32(1)) * n
                i = k + lane
                while i <= n
                    rhs_smem[base_v + i] = rhs_smem[base_v + i] - J_smem[col_k + i] * xk
                    i += G
                end
            end
            @synchronize()
        end
        for k in n:Int32(-1):Int32(1)
            if lane == Int32(1) && path_active
                rhs_smem[base_v + k] =
                    rhs_smem[base_v + k] * J_smem[base_J + (k - Int32(1)) * n + k]
            end
            @synchronize()
            if path_active
                xk = rhs_smem[base_v + k]
                col_k = base_J + (k - Int32(1)) * n
                i = lane
                while i < k
                    rhs_smem[base_v + i] = rhs_smem[base_v + i] - J_smem[col_k + i] * xk
                    i += G
                end
            end
            @synchronize()
        end
        if path_active
            i = lane
            while i <= n
                x_out[p, i] = rhs_smem[base_v + i]
                i += G
            end
        end
        @synchronize()
    end
    return nothing
end

# Complex Householder QR least-squares solve for tall `(m, n)` matrix `A[p, :, :]`
# and right-hand side `rhs[p, :]` (used by corank-1 LVZ deflation with `m = 2n + 1`).
@inline function qr_solve_lvz_soa!(
        x_out, A, rhs, p::Int32, m::Int32, n::Int32,
    )::Bool
    @inbounds begin
        max_diag = 0.0
        for j in Int32(1):n
            norm2 = 0.0
            for i in j:m
                norm2 += abs2(A[p, i, j])
            end
            σ = sqrt(norm2)
            (!isfinite(σ) || σ <= 1.0e-15) && return false
            ajj = A[p, j, j]
            a_abs = sqrt(abs2(ajj))
            phase = a_abs > 0.0 ? ajj / a_abs : one(ComplexF64)
            α = -σ * phase
            v0 = ajj - α
            v_norm2 = abs2(v0)
            for i in (j + Int32(1)):m
                v_norm2 += abs2(A[p, i, j])
            end
            if v_norm2 > 0.0
                A[p, j, j] = v0
                inv_vn2 = 2.0 / v_norm2
                for k in (j + Int32(1)):n
                    dot = zero(ComplexF64)
                    for i in j:m
                        dot += conj(A[p, i, j]) * A[p, i, k]
                    end
                    s = inv_vn2 * dot
                    for i in j:m
                        A[p, i, k] = A[p, i, k] - s * A[p, i, j]
                    end
                end
                dot_r = zero(ComplexF64)
                for i in j:m
                    dot_r += conj(A[p, i, j]) * rhs[p, i]
                end
                s_r = inv_vn2 * dot_r
                for i in j:m
                    rhs[p, i] = rhs[p, i] - s_r * A[p, i, j]
                end
            end
            A[p, j, j] = α
            max_diag = max(max_diag, σ)
        end
        tol_diag = 1.0e-12 * max(max_diag, 1.0)
        for j in n:Int32(-1):Int32(1)
            rjj = A[p, j, j]
            abs(rjj) <= tol_diag && return false
            acc = rhs[p, j]
            for k in (j + Int32(1)):n
                acc -= A[p, j, k] * x_out[p, k]
            end
            xj = acc * op_inv(rjj)
            isfinite(real(xj)) && isfinite(imag(xj)) || return false
            x_out[p, j] = xj
        end
    end
    return true
end
