# ------------------------------------------------------------------------------
# Compacted on-device Cauchy circle endgame and zero-recompile LVZ deflation
# ------------------------------------------------------------------------------

@kernel function gpu_gather_endgame_kernel!(
        @Const(eg_ids),
        @Const(x_src),
        @Const(t_src),
        ebuf::EndgameBuffers,
        n::Int32,
    )
    k = Int32(@index(Global))
    @inbounds begin
        p = eg_ids[k]
        for i in Int32(1):n
            xi = ComplexF64(x_src[p, i])
            ebuf.x[k, i] = xi
            ebuf.x_start[k, i] = xi
        end
        ebuf.t_start[k] = Float64(t_src[p])
        ebuf.accuracy[k] = Inf
        ebuf.residual[k] = NaN
        ebuf.cond_est[k] = NaN
        ebuf.winding[k] = Int32(1)
        ebuf.status[k] = ST_HANDOFF
    end
end

# Track one complex-time segment `t_from -> t_to` on lane `k` using tangential predictor
# and full Newton, subdividing recursively (stack depth <= 4) if a single step fails.
@inline function cauchy_step_single!(
        ebuf::EndgameBuffers,
        k::Int32,
        item_idx::Int32,
        t_from::ComplexF64,
        t_to::ComplexF64,
        H::AbstractDeviceHomotopy{Float64},
    )::Bool
    n = H.n
    Δt = t_to - t_from
    @inbounds for i in Int32(1):n
        ebuf.x_hat[k, i] = ebuf.x[k, i] + Δt * ebuf.dx[k, i]
    end
    update_weights_soa!(ebuf.w, ebuf.x_hat, k, n, Float64)
    prepare_step_params!(ebuf.tape, k, item_idx, t_to, H)

    converged = false
    @inbounds for iter in Int32(1):Int32(5)
        eval_homotopy_jac_soa!(
            ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
            ebuf.x_hat, t_to, k, item_idx, H, has_fused_ht(H),
        )
        lu_factorize_soa!(ebuf.J, ebuf.ipiv, ebuf.row_scale, k, n, Float64) || return false
        lu_backsub_soa!(ebuf.Δx, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.r, k, n, false)
        ndx = weighted_norm_soa(ebuf.Δx, ebuf.w, k, n, Float64)
        (!isfinite(ndx) || (iter == Int32(1) && ndx > 0.25)) && return false
        for i in Int32(1):n
            ebuf.x_hat[k, i] = ebuf.x_hat[k, i] - ebuf.Δx[k, i]
        end
        if ndx <= 1.0e-10
            converged = true
            break
        end
    end
    converged || return false
    @inbounds for i in Int32(1):n
        ebuf.x[k, i] = ebuf.x_hat[k, i]
    end
    if has_param_ht(H)
        eval_homotopy_param_ht_soa!(
            ebuf.ht, ebuf.tape_res, ebuf.tape_d, ebuf.x, t_to, k, item_idx, H,
        )
    end
    lu_backsub_soa!(ebuf.dx, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.ht, k, n, true)
    return isfinite(weighted_norm_soa(ebuf.dx, ebuf.w, k, n, Float64))
end

@inline function cauchy_track_segment!(
        ebuf::EndgameBuffers,
        k::Int32,
        item_idx::Int32,
        t_from::ComplexF64,
        t_to::ComplexF64,
        H::AbstractDeviceHomotopy{Float64},
    )::Bool
    # Adaptive step-halving loop along the straight complex segment `t_from -> t_to`.
    s = 0.0
    ds = 1.0
    sub_steps = Int32(0)
    while s < 1.0 && sub_steps < Int32(32)
        sub_steps += Int32(1)
        s_next = min(s + ds, 1.0)
        ta = t_from + s * (t_to - t_from)
        tb = t_from + s_next * (t_to - t_from)
        if cauchy_step_single!(ebuf, k, item_idx, ta, tb, H)
            s = s_next
            ds = min(ds * 1.5, 1.0 - s)
        else
            ds *= 0.5
            ds < 0.03125 && return false
        end
    end
    return s >= 1.0
end

# Run circular Cauchy tracking at radius `r` (8 angular steps per turn).
# If `fixed_c == 0`, determines winding number `c ∈ 1:6` by loop closure against `x_start`;
# otherwise runs exactly `fixed_c` turns. Stores Cauchy integral mean in `ebuf.x_mean`.
@inline function cauchy_circle_pass!(
        ebuf::EndgameBuffers,
        k::Int32,
        item_idx::Int32,
        r::Float64,
        fixed_c::Int32,
        H::AbstractDeviceHomotopy{Float64},
    )::Int32
    n = H.n
    @inbounds for i in Int32(1):n
        ebuf.x_mean[k, i] = zero(ComplexF64)
    end
    max_turns = fixed_c > Int32(0) ? fixed_c : Int32(6)
    samples = Int32(0)
    # 8-step regular octagon on the circle |t| = r (cos/sin of multiples of π/4).
    inv_s2 = 0.7071067811865475
    t_cur = complex(r, 0.0)
    for turn in Int32(1):max_turns
        for step in Int32(1):Int32(8)
            c_ang, s_ang = if step == Int32(1)
                (inv_s2, inv_s2)
            elseif step == Int32(2)
                (0.0, 1.0)
            elseif step == Int32(3)
                (-inv_s2, inv_s2)
            elseif step == Int32(4)
                (-1.0, 0.0)
            elseif step == Int32(5)
                (-inv_s2, -inv_s2)
            elseif step == Int32(6)
                (0.0, -1.0)
            elseif step == Int32(7)
                (inv_s2, -inv_s2)
            else
                (1.0, 0.0)
            end
            t_next = complex(r * c_ang, r * s_ang)
            cauchy_track_segment!(ebuf, k, item_idx, t_cur, t_next, H) || return Int32(0)
            t_cur = t_next
            @inbounds for i in Int32(1):n
                ebuf.x_mean[k, i] = ebuf.x_mean[k, i] + ebuf.x[k, i]
            end
            samples += Int32(1)
        end
        if fixed_c == Int32(0)
            # Check loop closure against `ebuf.x_start`.
            err_close = 0.0
            scale_s = 1.0
            @inbounds for i in Int32(1):n
                scale_s = max(scale_s, abs(ebuf.x_start[k, i]))
                err_close = max(err_close, abs(ebuf.x[k, i] - ebuf.x_start[k, i]))
            end
            if isfinite(err_close) && err_close <= 1.0e-5 * scale_s
                inv_s = inv(Float64(samples))
                @inbounds for i in Int32(1):n
                    ebuf.x_mean[k, i] = ebuf.x_mean[k, i] * inv_s
                end
                return turn
            end
        end
    end
    if fixed_c > Int32(0)
        inv_s = inv(Float64(samples))
        @inbounds for i in Int32(1):n
            ebuf.x_mean[k, i] = ebuf.x_mean[k, i] * inv_s
        end
        return fixed_c
    end
    return Int32(0)
end

# Guard against declaring a tight cluster of regular roots singular: if regular Newton
# at t = 0 from `x_start` shows quadratic convergence outside the FP64 condition floor
# (Smale's α = βγ test), return `true` so CPU `EndgameTracker` resolves the cluster.
@inline function probe_regular_cluster_lane!(
        ebuf::EndgameBuffers,
        k::Int32,
        item_idx::Int32,
        H::AbstractDeviceHomotopy{Float64},
    )::Bool
    n = H.n
    @inbounds for i in Int32(1):n
        ebuf.x_hat[k, i] = ebuf.x_start[k, i]
    end
    prepare_step_params!(ebuf.tape, k, item_idx, 0.0, H)
    prev = Inf
    @inbounds for iter in Int32(1):Int32(30)
        update_weights_soa!(ebuf.w, ebuf.x_hat, k, n, Float64)
        eval_homotopy_jac_soa!(
            ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
            ebuf.x_hat, 0.0, k, item_idx, H, false,
        )
        j_inf = record_scaled_jac_rows_soa!(ebuf.ht, ebuf.J, ebuf.w, k, n, Float64)
        lu_factorize_soa!(ebuf.J, ebuf.ipiv, ebuf.row_scale, k, n, Float64) || return false
        lu_backsub_soa!(ebuf.Δx, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.r, k, n, false)
        δ = 0.0
        for i in Int32(1):n
            xi_new = ebuf.x_hat[k, i] - ebuf.Δx[k, i]
            ebuf.x_hat[k, i] = xi_new
            δ = max(δ, abs(ebuf.Δx[k, i]) / max(1.0, abs(xi_new)))
        end
        isfinite(δ) || return false
        if iter >= Int32(2) && δ <= 1.0e-11 && δ <= 0.0625 * prev
            cond_est = estimate_scaled_cond_soa!(
                ebuf.ht, ebuf.Δx, j_inf, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.w, k, n, Float64,
            )
            # Near a true multiple root, FP64 cancellation hits at δ ~ eps * κ where
            # prev ~ sqrt(eps) and κ ~ 1 / sqrt(eps) (so eps * κ >= 0.05 * prev).
            if isfinite(cond_est) && eps(Float64) * cond_est < 0.05 * prev
                return true
            end
            return false
        end
        prev = δ
    end
    return false
end

# Zero-recompile LVZ corank-1 deflation polish on `ebuf.x_mean`: solves the `(2n + 1) x 2n`
# augmented system `[F(x); J(x) v; c^T v - 1] = 0` via Householder QR using a single
# forward-mode dual pass over `H.target_jac` to compute `H_v = D_x(J(x) v)`.
@inline function lvz_deflate_corank1_lane!(
        ebuf::EndgameBuffers,
        k::Int32,
        item_idx::Int32,
        H::AbstractDeviceHomotopy{Float64},
        max_residual::Float64,
    )::Tuple{Bool, Float64, Float64}
    n = H.n
    n_qr = Int32(2) * n
    m_qr = n_qr + Int32(1)

    # Start from Cauchy estimate `ebuf.x_mean` copied into `ebuf.x_hat`.
    @inbounds for i in Int32(1):n
        ebuf.x_hat[k, i] = ebuf.x_mean[k, i]
    end
    # Obtain approximate right nullvector `v_null` via 2 steps of inverse iteration on
    # `J(x_est)` (with tiny diagonal shift if `J` is numerically exact zero pivot).
    prepare_step_params!(ebuf.tape, k, item_idx, 0.0, H)
    eval_homotopy_jac_soa!(
        ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
        ebuf.x_hat, 0.0, k, item_idx, H, false,
    )
    @inbounds for i in Int32(1):n
        ebuf.J[k, i, i] = ebuf.J[k, i, i] + complex(1.0e-12, 3.0e-13)
    end
    lu_factorize_soa!(ebuf.J, ebuf.ipiv, ebuf.row_scale, k, n, Float64) ||
        return (false, Inf, NaN)
    @inbounds for i in Int32(1):n
        ang = 2.399963229728653 * Float64(i)
        ebuf.v_null[k, i] = complex(cos(ang), sin(ang))
    end
    for _ in Int32(1):Int32(2)
        lu_backsub_soa!(ebuf.Δx, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.v_null, k, n, false)
        vn2 = 0.0
        @inbounds for i in Int32(1):n
            vn2 += abs2(ebuf.Δx[k, i])
        end
        (!isfinite(vn2) || vn2 <= 0.0) && return (false, Inf, NaN)
        inv_vn = inv(sqrt(vn2))
        @inbounds for i in Int32(1):n
            ebuf.v_null[k, i] = ebuf.Δx[k, i] * inv_vn
        end
    end
    @inbounds for i in Int32(1):n
        ebuf.c_norm[k, i] = conj(ebuf.v_null[k, i])
    end

    acc = Inf
    ok_lvz = false
    for _ in Int32(1):Int32(8)
        eval_target_jac_dual_soa!(
            ebuf.r, ebuf.J, ebuf.H_v, ebuf.u_work, ebuf.J_work, ebuf.H_work,
            ebuf.tape, ebuf.tape_d, ebuf.x_hat, ebuf.v_null, k, item_idx, H,
        )
        # Assemble `(2n + 1) x 2n` augmented Jacobian `dg` and residual `-g_rhs`.
        @inbounds begin
            for j in Int32(1):n_qr, i in Int32(1):m_qr
                ebuf.dg[k, i, j] = zero(ComplexF64)
            end
            for j in Int32(1):n, i in Int32(1):n
                jij = ebuf.J[k, i, j]
                ebuf.dg[k, i, j] = jij
                ebuf.dg[k, n + i, j] = ebuf.H_v[k, i, j]
                ebuf.dg[k, n + i, n + j] = jij
            end
            ctv = zero(ComplexF64)
            for j in Int32(1):n
                cj = ebuf.c_norm[k, j]
                ebuf.dg[k, m_qr, n + j] = cj
                ctv += cj * ebuf.v_null[k, j]
            end
            for i in Int32(1):n
                ebuf.g_rhs[k, i] = -ebuf.r[k, i]
                jv_i = zero(ComplexF64)
                for j in Int32(1):n
                    jv_i += ebuf.J[k, i, j] * ebuf.v_null[k, j]
                end
                ebuf.g_rhs[k, n + i] = -jv_i
            end
            ebuf.g_rhs[k, m_qr] = -(ctv - one(ComplexF64))
        end

        qr_solve_lvz_soa!(ebuf.dz, ebuf.dg, ebuf.g_rhs, k, m_qr, n_qr) || return (false, Inf, NaN)

        dx_norm = 0.0
        dz_norm = 0.0
        @inbounds for i in Int32(1):n
            dxi = ebuf.dz[k, i]
            dvi = ebuf.dz[k, n + i]
            ebuf.x_hat[k, i] = ebuf.x_hat[k, i] + dxi
            ebuf.v_null[k, i] = ebuf.v_null[k, i] + dvi
            dx_norm = max(dx_norm, abs(dxi) / max(1.0, abs(ebuf.x_hat[k, i])))
            dz_norm = max(dz_norm, abs(dvi) / max(1.0, abs(ebuf.v_null[k, i])))
        end
        isfinite(dx_norm) && isfinite(dz_norm) || return (false, Inf, NaN)
        acc = max(dx_norm, dz_norm)
        if acc <= 1.0e-12
            ok_lvz = true
            break
        end
    end
    ok_lvz || return (false, acc, NaN)

    # Verify deflated root stays close to the Cauchy estimate and satisfies F(x) = 0, J(x)v = 0.
    drift = 0.0
    scale_m = 1.0
    @inbounds for i in Int32(1):n
        scale_m = max(scale_m, abs(ebuf.x_mean[k, i]))
        drift = max(drift, abs(ebuf.x_hat[k, i] - ebuf.x_mean[k, i]))
    end
    drift <= 1.0e-3 * scale_m || return (false, acc, NaN)

    update_weights_soa!(ebuf.w, ebuf.x_hat, k, n, Float64)
    prepare_step_params!(ebuf.tape, k, item_idx, 0.0, H)
    eval_homotopy_jac_soa!(
        ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
        ebuf.x_hat, 0.0, k, item_idx, H, false,
    )
    record_scaled_jac_rows_soa!(ebuf.ht, ebuf.J, ebuf.w, k, n, Float64)
    res = max_relative_residual_from_rows_soa(ebuf.r, ebuf.ht, k, n)
    # Require tight residual (<= min(5e-15, max_residual)) so tight regular clusters
    # like (x - 1)^2 - 1e-14 = 0 never pass deflation as a singular root.
    if isfinite(res) && res <= min(5.0e-15, max_residual)
        jv_err = 0.0
        j_max = 1.0
        @inbounds for i in Int32(1):n
            jv_i = zero(ComplexF64)
            for j in Int32(1):n
                jij = ebuf.J[k, i, j]
                jv_i += jij * ebuf.v_null[k, j]
                j_max = max(j_max, abs(jij))
            end
            jv_err = max(jv_err, abs(jv_i))
        end
        if isfinite(jv_err) && jv_err <= 1.0e-11 * j_max
            @inbounds for i in Int32(1):n
                ebuf.x[k, i] = ebuf.x_hat[k, i]
            end
            return (true, max(acc, eps(Float64)), res)
        end
    end
    return (false, acc, res)
end

@kernel function gpu_cauchy_endgame_kernel!(
        @Const(eg_item_ids),
        ebuf::EndgameBuffers,
        @Const(H::AbstractDeviceHomotopy{Float64}),
        max_residual::Float64,
        singular_accuracy::Float64,
        can_lvz::Bool,
    )
    k = Int32(@index(Global))
    @inbounds item_idx = eg_item_ids[k]
    @inbounds r1 = ebuf.t_start[k]
    n = H.n

    (isfinite(r1) && r1 > 1.0e-12) || return nothing

    # Guard against clusters of regular roots before investing in Cauchy circles.
    if probe_regular_cluster_lane!(ebuf, k, item_idx, H)
        return nothing
    end

    # Initialize tangent at `(x_start, r1)` for complex-time Cauchy circle tracking.
    preload_homotopy_tapes!(ebuf.tape, ebuf.tape_res, ebuf.tape_d, k, H)
    update_weights_soa!(ebuf.w, ebuf.x, k, n, Float64)
    prepare_step_params!(ebuf.tape, k, item_idx, complex(r1, 0.0), H)
    eval_homotopy_jac_soa!(
        ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
        ebuf.x, complex(r1, 0.0), k, item_idx, H, has_fused_ht(H),
    )
    lu_factorize_soa!(ebuf.J, ebuf.ipiv, ebuf.row_scale, k, n, Float64) || return nothing
    if has_param_ht(H)
        eval_homotopy_param_ht_soa!(
            ebuf.ht, ebuf.tape_res, ebuf.tape_d, ebuf.x, complex(r1, 0.0), k, item_idx, H,
        )
    end
    lu_backsub_soa!(ebuf.dx, ebuf.J, ebuf.ipiv, ebuf.row_scale, ebuf.ht, k, n, true)
    isfinite(weighted_norm_soa(ebuf.dx, ebuf.w, k, n, Float64)) || return nothing

    # Pass 1 at radius r1: discover winding number c ∈ 1:6 and first Cauchy mean.
    c = cauchy_circle_pass!(ebuf, k, item_idx, r1, Int32(0), H)
    c >= Int32(2) || return nothing

    @inbounds for i in Int32(1):n
        ebuf.x_est1[k, i] = ebuf.x_mean[k, i]
    end

    # Track radially inward from r1 to r2 = 0.25 * r1 and compute second Cauchy mean.
    r2 = 0.25 * r1
    cauchy_track_segment!(ebuf, k, item_idx, complex(r1, 0.0), complex(r2, 0.0), H) ||
        return nothing
    c2 = cauchy_circle_pass!(ebuf, k, item_idx, r2, c, H)
    c2 == c || return nothing

    # Measure multi-radius Cauchy agreement.
    cauchy_err = 0.0
    scale_e = 1.0
    @inbounds for i in Int32(1):n
        xm = ebuf.x_mean[k, i]
        scale_e = max(scale_e, abs(xm))
        cauchy_err = max(cauchy_err, abs(xm - ebuf.x_est1[k, i]))
    end
    rel_err = cauchy_err / scale_e
    (isfinite(rel_err) && rel_err <= 1.0e-5) || return nothing

    # Attempt zero-recompile LVZ corank-1 deflation polish to machine precision.
    if can_lvz
        ok_lvz, lvz_acc, lvz_res = lvz_deflate_corank1_lane!(ebuf, k, item_idx, H, max_residual)
        if ok_lvz
            @inbounds begin
                ebuf.accuracy[k] = lvz_acc
                ebuf.residual[k] = lvz_res
                ebuf.cond_est[k] = Inf
                ebuf.winding[k] = c
                ebuf.status[k] = ST_SINGULAR_CONVERGED
            end
            return nothing
        end
    end

    # Fallback: accept multi-radius Cauchy estimate directly only when both Cauchy error
    # and target residual are very tight (prevents accepting unresolved clusters).
    update_weights_soa!(ebuf.w, ebuf.x_mean, k, n, Float64)
    prepare_step_params!(ebuf.tape, k, item_idx, 0.0, H)
    eval_homotopy_jac_soa!(
        ebuf.r, ebuf.J, ebuf.ht, ebuf.u_work, ebuf.J_work, ebuf.tape,
        ebuf.x_mean, 0.0, k, item_idx, H, false,
    )
    record_scaled_jac_rows_soa!(ebuf.ht, ebuf.J, ebuf.w, k, n, Float64)
    res = max_relative_residual_from_rows_soa(ebuf.r, ebuf.ht, k, n)
    if isfinite(res) && res <= min(5.0e-15, max_residual) &&
            rel_err <= min(1.0e-8, singular_accuracy)
        @inbounds begin
            for i in Int32(1):n
                ebuf.x[k, i] = ebuf.x_mean[k, i]
            end
            ebuf.accuracy[k] = max(rel_err, eps(Float64))
            ebuf.residual[k] = res
            ebuf.cond_est[k] = Inf
            ebuf.winding[k] = c
            ebuf.status[k] = ST_SINGULAR_CONVERGED
        end
    end
end
