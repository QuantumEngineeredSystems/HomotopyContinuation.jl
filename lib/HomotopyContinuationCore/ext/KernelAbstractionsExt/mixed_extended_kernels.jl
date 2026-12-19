# ------------------------------------------------------------------------------
# Mixed-precision Newton-IR kernels (FP64 state & residual + FP32 Jacobian & LU)
# ------------------------------------------------------------------------------

@inline function factor_jac_f32_from_f64!(
        buf::MixedBatchBuffers, x_f64, t::Float64, p::Int32, item_idx::Int32,
        H32::AbstractDeviceHomotopy{Float32},
    )::Bool
    n = H32.n
    @inbounds for i in Int32(1):n
        buf.x32[p, i] = ComplexF32(x_f64[p, i])
    end
    eval_homotopy_jac_soa!(
        buf.r32, buf.J32, buf.ht32, buf.u_work32, buf.J_work32, buf.tape32,
        buf.x32, Float32(t), p, item_idx, H32, false,
    )
    return lu_factorize_soa!(buf.J32, buf.ipiv, buf.row_scale32, p, n, Float32)
end

@inline function solve_f32_into_f64!(
        out_f64, rhs_f64, buf::MixedBatchBuffers, p::Int32, n::Int32, negate::Bool,
    )
    @inbounds for i in Int32(1):n
        buf.r32[p, i] = ComplexF32(rhs_f64[p, i])
    end
    lu_backsub_soa!(buf.Δx32, buf.J32, buf.ipiv, buf.row_scale32, buf.r32, p, n, negate)
    @inbounds for i in Int32(1):n
        out_f64[p, i] = ComplexF64(buf.Δx32[p, i])
    end
    return nothing
end

@inline function eval_mixed_ht_soa!(
        buf::MixedBatchBuffers, t::Float64, p::Int32, item_idx::Int32,
        H64::AbstractDeviceHomotopy{Float64},
    )
    if has_param_ht(H64)
        eval_homotopy_param_ht_soa!(
            buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, item_idx, H64,
        )
    else
        eval_homotopy_res_soa!(
            buf.r, buf.ht, buf.u_work, buf.tape_res, buf.x, t, p, item_idx, H64, true,
        )
    end
    return nothing
end

@kernel function gpu_mixed_init_kernel!(
        @Const(item_ids),
        buf::MixedBatchBuffers,
        @Const(H64::AbstractDeviceHomotopy{Float64}),
        @Const(H32::AbstractDeviceHomotopy{Float32}),
        params::DeviceTrackerParams{Float64},
        reset_counts::Bool,
        fail_status::Int32,
    )
    p = Int32(@index(Global))
    if !reset_counts
        @inbounds buf.status[p] == ST_NEEDS_POLISH || return nothing
    end
    n = H64.n
    @inbounds item_idx = item_ids[p]
    reset_counts && preload_homotopy_tapes!(buf.tape32, buf.tape_res, buf.tape_d, p, H64)
    update_weights_soa!(buf.w, buf.x, p, n, Float64)
    prepare_step_params!(buf.tape32, p, item_idx, 1.0f0, H32)
    prepare_eval_step_params!(buf.tape_res, p, item_idx, 1.0, H64)
    ok = factor_jac_f32_from_f64!(buf, buf.x, 1.0, p, item_idx, H32)
    reset_lane_tracking_fields!(
        buf, p, 1.0, params.max_initial_step_size, 1.0, eps(Float64), reset_counts,
    )
    @inbounds if ok
        eval_mixed_ht_soa!(buf, 1.0, p, item_idx, H64)
        solve_f32_into_f64!(buf.dx, buf.ht, buf, p, n, true)
        dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, Float64)
        buf.status[p] = isfinite(dx_n) ? ST_TRACKING : fail_status
    else
        buf.status[p] = fail_status
    end
end

@kernel function gpu_mixed_chunk_kernel!(
        @Const(active_ids),
        @Const(item_ids),
        buf::MixedBatchBuffers,
        @Const(H64::AbstractDeviceHomotopy{Float64}),
        @Const(H32::AbstractDeviceHomotopy{Float32}),
        params::DeviceTrackerParams{Float64},
        chunk_steps::Int32,
    )
    aid = Int32(@index(Global))
    @inbounds p = active_ids[aid]
    @inbounds st = buf.status[p]
    st == ST_TRACKING || return nothing

    n = H64.n
    @inbounds item_idx = item_ids[p]
    t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev = load_lane_scalars(buf, p)

    a = params.a
    h_a = params.h_a
    sqrt_1m2ha = params.sqrt_1m2ha
    h_a_step = params.h_a_step
    β_ω = params.β_ω
    max_dt = params.max_step_size
    min_dt = params.min_step_size
    eg_start = params.endgame_start
    max_steps = params.max_steps
    a5_ha = a * a * a * a * a * h_a
    tol_conv = 1.0e-10
    tol_loose = 1.0e-7

    done_chunk = Int32(0)
    @inbounds while st == ST_TRACKING && done_chunk < chunk_steps && (acc + rej) < max_steps
        done_chunk += Int32(1)
        if t <= 0.0
            st = ST_NEEDS_POLISH
            break
        end
        step_dt, t_next = plan_continuation_step(t, dt, eg_start)
        used_order4 = has_prev
        τ_pole = hermite_pade_predict_soa!(
            buf, p, n, has_prev, t, t_prev, -step_dt, true, Float64,
        )
        update_weights_soa!(buf.w, buf.x_hat, p, n, Float64)
        prepare_step_params!(buf.tape32, p, item_idx, Float32(t_next), H32)
        prepare_eval_step_params!(buf.tape_res, p, item_idx, t_next, H64)

        # In-kernel mixed-precision Newton-IR: factor J in FP32, evaluate residual in FP64,
        # and reuse factored J32 for cheap chord-IR sweeps once inside the quadratic basin.
        converged = false
        singular_lu = false
        norm_dx0 = 0.0
        norm_dx_prev = 0.0
        norm_dx = 0.0
        ā = a
        n_factor = Int32(0)
        need_factor = true

        for k in Int32(1):Int32(6)
            if need_factor
                if !factor_jac_f32_from_f64!(buf, buf.x_hat, t_next, p, item_idx, H32)
                    singular_lu = true
                    break
                end
                n_factor += Int32(1)
                need_factor = false
            end
            eval_homotopy_res_soa!(
                buf.r, buf.ht, buf.u_work, buf.tape_res, buf.x_hat, t_next, p, item_idx,
                H64, has_fused_ht(H64),
            )
            solve_f32_into_f64!(buf.Δx, buf.r, buf, p, n, false)
            norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, Float64)
            if !isfinite(norm_dx)
                singular_lu = true
                break
            end
            for i in Int32(1):n
                buf.x_hat[p, i] = buf.x_hat[p, i] - buf.Δx[p, i]
            end
            if k == Int32(1)
                norm_dx0 = norm_dx
                if (acc > Int32(0) && 0.125 * norm_dx0 * ω > h_a) || norm_dx0 > 0.25
                    break
                end
                if norm_dx0 > 1.0e-3
                    need_factor = true
                end
            else
                ω = newton_update_ω(k, norm_dx, norm_dx_prev, ω, Float64)
                θ = norm_dx_prev > eps(Float64) ? norm_dx / norm_dx_prev : 0.0
                if θ > ā && norm_dx > tol_conv
                    if n_factor < Int32(2) && θ < 0.8
                        need_factor = true
                    else
                        break
                    end
                elseif θ > 0.2 && n_factor < Int32(2) && norm_dx > tol_conv
                    need_factor = true
                end
            end
            loose_ok = ω * norm_dx * norm_dx < 2.0 * μ * sqrt_1m2ha && norm_dx <= tol_loose
            if loose_ok || norm_dx <= tol_conv
                converged = true
                break
            end
            norm_dx_prev = norm_dx
            if k >= Int32(2)
                ā = need_factor ? ā * ā : min(ā, 0.5)
            end
        end

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, Float64)
            μ_next = max(norm_dx, eps(Float64))
            if !isfinite(x_inf) || ω * μ_next > 1.0e-3 || ω > 500.0
                st = ST_HANDOFF
                break
            end
            commit_accepted_point!(buf, p, n)
            t_prev = t
            t = t_next
            has_prev = true
            acc += Int32(1)
            prev_failed = consec_rej > Int32(0)
            consec_rej = Int32(0)
            μ = μ_next

            if t <= 0.0
                st = ST_NEEDS_POLISH
                break
            end
            if (params.extended_precision && ω * μ > a5_ha) || (t <= eg_start && x_inf > 1.0e5)
                st = ST_HANDOFF
                break
            end

            eval_mixed_ht_soa!(buf, t, p, item_idx, H64)
            solve_f32_into_f64!(buf.dx, buf.ht, buf, p, n, true)
            dt = compute_next_dt(
                step_dt, norm_dx0, ω, h_a_step, β_ω, min_dt, max_dt,
                prev_failed, used_order4, n_factor, 4.0, 0.0, 0.0, τ_pole, Float64,
            )
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = step_dt * 0.5
            if should_handoff_reject(singular_lu, dt, min_dt, consec_rej, t, eg_start)
                st = ST_HANDOFF
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_HANDOFF
    end
    store_lane_scalars!(buf, p, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev, st)
end

# Newton iterative refinement of an endpoint at t = 0: the residual is evaluated in the
# precision `TE` of `x`, the Jacobian is factored in `TL`, and norms and thresholds are in
# the precision `T` of `params`. The pairs in use are (Float64, Float32) for MIXED,
# (DoubleF64, Float64) on FP64 devices and (DoubleF32, Float32) on FP32-only devices.
@inline ir_polish_tolerance(::Type{Float64}) = 1.0e-13
@inline ir_polish_tolerance(::Type{DoubleF64}) = 1.0e-14
@inline ir_polish_tolerance(::Type{DoubleF32}) = 1.0f-12

@inline function factor_polish_jac!(
        x, x_lo, r_lo, ht_lo, u_work_lo, w, row_scale_lo, J_lo, J_work_lo, ipiv, tape_lo,
        k::Int32, item_idx::Int32, H_lo::AbstractDeviceHomotopy{TL}, ::Type{T},
    )::Tuple{Bool, T} where {TL <: AbstractFloat, T <: AbstractFloat}
    n = H_lo.n
    @inbounds for i in Int32(1):n
        v = x[k, i]
        x_lo[k, i] = Complex{TL}(TL(real(v)), TL(imag(v)))
    end
    update_weights_soa!(w, x_lo, k, n, T)
    eval_homotopy_jac_soa!(
        r_lo, J_lo, ht_lo, u_work_lo, J_work_lo, tape_lo, x_lo, zero(TL), k, item_idx, H_lo, false,
    )
    j_inf = record_scaled_jac_rows_soa!(ht_lo, J_lo, w, k, n, T)
    ok = lu_factorize_soa!(J_lo, ipiv, row_scale_lo, k, n, TL)
    return (ok, j_inf)
end

@inline function polish_ir_lane!(
        x, r, u_work, tape, x_lo, r_lo, ht_lo, Δx_lo, u_work_lo, w, row_scale_lo,
        J_lo, J_work_lo, ipiv, tape_lo, k::Int32, item_idx::Int32,
        H::AbstractDeviceHomotopy{TE}, H_lo::AbstractDeviceHomotopy{TL},
        params::DeviceTrackerParams{T}, max_cond::T,
    )::Tuple{T, T, T, Int32} where {TE <: AbstractFloat, TL <: AbstractFloat, T <: AbstractFloat}
    n = H_lo.n
    prepare_step_params!(tape_lo, k, item_idx, zero(TL), H_lo)
    ok_fac, j_inf = factor_polish_jac!(
        x, x_lo, r_lo, ht_lo, u_work_lo, w, row_scale_lo, J_lo, J_work_lo, ipiv, tape_lo,
        k, item_idx, H_lo, T,
    )
    ok_fac || return (T(Inf), T(NaN), T(NaN), ST_NEEDS_POLISH)

    tol = ir_polish_tolerance(TE)
    acc = T(Inf)
    ok_newton = false
    @inbounds for iter in Int32(1):Int32(8)
        eval_target_res_only_soa!(r, u_work, tape, x, k, item_idx, H)
        for i in Int32(1):n
            rv = r[k, i]
            r_lo[k, i] = Complex{TL}(TL(real(rv)), TL(imag(rv)))
        end
        lu_backsub_soa!(Δx_lo, J_lo, ipiv, row_scale_lo, r_lo, k, n, false)
        norm_dx = weighted_norm_soa(Δx_lo, w, k, n, T)
        isfinite(norm_dx) || break
        for i in Int32(1):n
            dv = Δx_lo[k, i]
            x[k, i] = x[k, i] - Complex{TE}(TE(real(dv)), TE(imag(dv)))
        end
        acc = norm_dx
        if norm_dx <= tol
            ok_newton = true
            break
        end
        iter >= Int32(2) && norm_dx > T(0.1) && break
        if iter == Int32(2) && norm_dx > T(1.0e-4)
            ok_re, j_inf = factor_polish_jac!(
                x, x_lo, r_lo, ht_lo, u_work_lo, w, row_scale_lo, J_lo, J_work_lo, ipiv,
                tape_lo, k, item_idx, H_lo, T,
            )
            ok_re || break
        end
    end
    ok_newton || return (acc, T(NaN), T(NaN), ST_NEEDS_POLISH)

    eval_target_res_only_soa!(r, u_work, tape, x, k, item_idx, H)
    res = max_relative_residual_from_rows_soa(r, ht_lo, k, n, T)
    isfinite(res) && res <= params.max_residual || return (acc, T(NaN), T(NaN), ST_NEEDS_POLISH)
    cond_est = estimate_scaled_cond_soa!(
        ht_lo, Δx_lo, j_inf, J_lo, ipiv, row_scale_lo, w, k, n, T,
    )
    endpoint_polish_passes(
        res, cond_est, acc, params.max_residual,
        params.singular_accuracy, params.singular_cond, max_cond,
    ) || return (acc, T(NaN), T(NaN), ST_NEEDS_POLISH)
    return (acc, res, cond_est, ST_CONVERGED)
end

# Endpoints whose condition number exceeds `max_cond` stay `ST_NEEDS_POLISH` for DF64.
@kernel function gpu_polish_mixed_inplace_kernel!(
        @Const(polish_ids),
        @Const(item_ids),
        buf::MixedBatchBuffers,
        @Const(H64::AbstractDeviceHomotopy{Float64}),
        @Const(H32::AbstractDeviceHomotopy{Float32}),
        params::DeviceTrackerParams{Float64},
        max_cond::Float64,
    )
    k = Int32(@index(Global))
    @inbounds p = polish_ids[k]
    @inbounds item_idx = item_ids[p]
    acc, res, cond_est, st = polish_ir_lane!(
        buf.x, buf.r, buf.u_work, buf.tape_res, buf.x32, buf.r32, buf.ht32, buf.Δx32,
        buf.u_work32, buf.w, buf.row_scale32, buf.J32, buf.J_work32, buf.ipiv, buf.tape32,
        p, item_idx, H64, H32, params, max_cond,
    )
    @inbounds if st == ST_CONVERGED
        buf.μ[p] = max(acc, eps(Float64))
        buf.residual[p] = res
        buf.cond_est[p] = cond_est
        buf.status[p] = st
    end
end

@kernel function gpu_gather_to_extended_kernel!(
        @Const(ext_ids),
        x_src,
        ebuf::ExtendedPolishBuffers,
        n::Int32,
        ::Type{TE},
    ) where {TE <: AbstractFloat}
    k = Int32(@index(Global))
    @inbounds p = ext_ids[k]
    @inbounds for i in Int32(1):n
        v = x_src[p, i]
        ebuf.x_ext[k, i] = Complex{TE}(TE(real(v)), TE(imag(v)))
    end
end

@kernel function gpu_polish_extended_kernel!(
        @Const(ext_item_ids),
        ebuf::ExtendedPolishBuffers,
        @Const(H_ext::AbstractDeviceHomotopy{TE}),
        @Const(H_lo::AbstractDeviceHomotopy{TL}),
        params::DeviceTrackerParams{TL},
        max_cond::TL,
    ) where {TE <: AbstractFloat, TL <: AbstractFloat}
    k = Int32(@index(Global))
    @inbounds item_idx = ext_item_ids[k]
    acc, res, cond_est, st = polish_ir_lane!(
        ebuf.x_ext, ebuf.r_ext, ebuf.u_work_ext, ebuf.tape_ext, ebuf.x_lo, ebuf.r_lo,
        ebuf.ht_lo, ebuf.Δx_lo, ebuf.u_work_lo, ebuf.w_lo, ebuf.row_scale_lo, ebuf.J_lo,
        ebuf.J_work_lo, ebuf.ipiv, ebuf.tape_lo, k, item_idx, H_ext, H_lo, params, max_cond,
    )
    @inbounds begin
        ebuf.accuracy[k] = acc
        ebuf.residual[k] = res
        ebuf.cond_est[k] = cond_est
        ebuf.status[k] = st
    end
end
