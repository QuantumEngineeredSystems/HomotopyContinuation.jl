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

# Record per-row scaled Jacobian norms ||J[p, i, :] * diag(w)||_1 into the real part of
# `row_norms_out[p, i]` before in-place LU overwrites `J`, returning ||J * diag(w)||_inf.
@inline function record_scaled_jac_rows_soa!(
        row_norms_out, J, w, p::Int32, n::Int32,
    )::Float64
    j_inf = 0.0
    @inbounds for i in Int32(1):n
        row_scale = 0.0
        for j in Int32(1):n
            row_scale += sqrt(abs2(J[p, i, j])) * w[p, j]
        end
        row_norms_out[p, i] = ComplexF64(row_scale, 0.0)
        j_inf = max(j_inf, row_scale)
    end
    return j_inf
end

@inline function max_relative_residual_from_rows_soa(
        r, row_norms, p::Int32, n::Int32,
    )::Float64
    worst_res = 0.0
    @inbounds for i in Int32(1):n
        row_scale = real(row_norms[p, i])
        ri = sqrt(abs2(r[p, i]))
        row_res = isfinite(row_scale) ? ri / max(row_scale, 1.0) : NaN
        worst_res = max(worst_res, row_res)
    end
    return worst_res
end

# Two-step column-scaled infinity-norm estimate of ||(J * diag(w))^{-1}||_inf * ||J * diag(w)||_inf.
@inline function estimate_scaled_cond_soa!(
        tmp_b, tmp_x, j_scaled_inf::Float64, J_lu, ipiv, row_scale, w, p::Int32, n::Int32,
    )::Float64
    @inbounds begin
        for i in Int32(1):n
            tmp_b[p, i] = one(ComplexF64)
        end
        lu_backsub_soa!(tmp_x, J_lu, ipiv, row_scale, tmp_b, p, n, false)
        inv_est = weighted_norm_soa(tmp_x, w, p, n, Float64)
        isfinite(inv_est) || return NaN
        for i in Int32(1):n
            xi = tmp_x[p, i]
            ax = sqrt(abs2(xi))
            tmp_b[p, i] = ax > 0.0 ? xi / ax : one(ComplexF64)
        end
        lu_backsub_soa!(tmp_x, J_lu, ipiv, row_scale, tmp_b, p, n, false)
        inv_est2 = weighted_norm_soa(tmp_x, w, p, n, Float64)
        isfinite(inv_est2) || return NaN
        return j_scaled_inf * max(inv_est, inv_est2)
    end
end
