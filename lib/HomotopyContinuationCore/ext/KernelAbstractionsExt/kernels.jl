@inline function solve_tangent_lane!(
        buf, p::Int32, item_idx::Int32, t, H::AbstractDeviceHomotopy{T},
    )::Bool where {T}
    n = H.n
    prepare_tangent_rhs!(buf, p, item_idx, t, H)
    lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
    return isfinite(weighted_norm_soa(buf.dx, buf.w, p, n, T))
end

@inline function prepare_tangent_rhs!(
        buf, p::Int32, item_idx::Int32, t, H::AbstractDeviceHomotopy,
    )::Nothing
    if has_param_ht(H)
        eval_homotopy_param_ht_soa!(buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, item_idx, H)
    end
    return nothing
end

@inline function init_tangent_lane!(
        buf, p::Int32, item_idx::Int32, t, H::AbstractDeviceHomotopy{T},
    )::Bool where {T}
    prepare_step_params!(buf.tape, p, item_idx, t, H)
    eval_homotopy_jac_soa!(
        buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
        buf.x, t, p, item_idx, H, has_fused_ht(H),
    )
    lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, H.n, T) || return false
    return solve_tangent_lane!(buf, p, item_idx, t, H)
end

# Newton at fixed `t` with frozen weights. A first update above 0.25 means `x` lies outside
# the basin of the path point, so the start is rejected before it is moved. Returns
# `(converged, ‖Δx‖)`, with `‖Δx‖ = Inf` on a singular Jacobian or a rejected start.
@inline function correct_at_fixed_t!(
        buf, x, p::Int32, item_idx::Int32, t, H::AbstractDeviceHomotopy{T},
        max_iters::Int32, tol::T,
    )::Tuple{Bool, T} where {T}
    n = H.n
    prepare_step_params!(buf.tape, p, item_idx, t, H)
    ndx = T(Inf)
    @inbounds for iter in Int32(1):max_iters
        eval_homotopy_jac_soa!(
            buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
            x, t, p, item_idx, H, has_fused_ht(H),
        )
        lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T) || return (false, T(Inf))
        lu_backsub_soa!(buf.Δx, buf.J, buf.ipiv, buf.row_scale, buf.r, p, n, false)
        ndx = weighted_norm_soa(buf.Δx, buf.w, p, n, T)
        (isfinite(ndx) && (iter > Int32(1) || ndx <= T(0.25))) || return (false, T(Inf))
        for i in Int32(1):n
            x[p, i] = x[p, i] - buf.Δx[p, i]
        end
        ndx <= tol && return (true, ndx)
    end
    return (false, ndx)
end

@inline function init_t1_lane!(
        buf::PathBatchBuffers,
        p::Int32,
        item_idx::Int32,
        H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        reset_counts::Bool,
        fail_status::Int32,
    ) where {T}
    reset_counts && preload_homotopy_tapes!(buf.tape, buf.tape_res, buf.tape_d, p, H)
    update_weights_soa!(buf.w, buf.x, p, H.n, T)
    reset_lane_tracking_fields!(
        buf, p, one(T), params.max_initial_step_size, one(T), eps(T), reset_counts,
    )
    ok = init_tangent_lane!(buf, p, item_idx, one(T), H)
    @inbounds buf.status[p] = ok ? ST_TRACKING : fail_status
    return nothing
end

@kernel function gpu_product_init_kernel!(
        x_dev,
        @Const(starts::DeviceProductStarts{T}),
        first_item::Int64,
    ) where {T <: AbstractFloat}
    p = Int32(@index(Global))
    q = (first_item - Int64(1)) + Int64(p - Int32(1))
    nb = starts.nblocks
    @inbounds for b in Int32(1):nb
        d = Int64(starts.block_nroots[b])
        q_next = div(q, d)
        col = q - q_next * d
        q = q_next
        v_lo = starts.var_offsets[b]
        v_hi = starts.var_offsets[b + Int32(1)] - Int32(1)
        k = v_hi - v_lo + Int32(1)
        r_base = starts.root_offsets[b] + Int32(col) * k
        for off in Int32(0):(k - Int32(1))
            var_idx = starts.vars[v_lo + off]
            x_dev[p, var_idx] = starts.roots[r_base + off]
        end
    end
end

@kernel function gpu_init_kernel!(
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::AbstractDeviceHomotopy{T}),
        params::DeviceTrackerParams{T},
    ) where {T}
    p = Int32(@index(Global))
    @inbounds item_idx = item_ids[p]
    init_t1_lane!(buf, p, item_idx, H, params, true, ST_HANDOFF)
end

# Transition survivors from an earlier phase (Polyhedral Phase 1 or Monodromy segment)
# into a fresh t = 1 -> 0 segment while preserving accumulated step counts.
@kernel function gpu_continue_phase_init_kernel!(
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::AbstractDeviceHomotopy{T}),
        params::DeviceTrackerParams{T},
        fail_status::Int32,
    ) where {T}
    p = Int32(@index(Global))
    @inbounds buf.status[p] == ST_NEEDS_POLISH || return nothing
    @inbounds item_idx = item_ids[p]
    init_t1_lane!(buf, p, item_idx, H, params, false, fail_status)
end

# Escalate Float32 ST_HANDOFF paths directly on-device into compact Float64 buffers.
@kernel function gpu_escalate_f32_to_f64_kernel!(
        @Const(esc_ids),
        @Const(esc_item_ids),
        buf32::PathBatchBuffers,
        buf64::PathBatchBuffers,
        @Const(H64::AbstractDeviceHomotopy{Float64}),
        params64::DeviceTrackerParams{Float64},
    )
    k = Int32(@index(Global))
    @inbounds p = esc_ids[k]
    @inbounds item_idx = esc_item_ids[k]
    n = H64.n
    @inbounds begin
        for i in Int32(1):n
            buf64.x[k, i] = ComplexF64(buf32.x[p, i])
        end
        t = Float64(buf32.t[p])
        dt0 = min(max(Float64(buf32.dt[p]), params64.min_step_size), params64.max_initial_step_size)
        ω0 = max(Float64(buf32.ω[p]), 1.0)
        μ0 = max(Float64(buf32.μ[p]), eps(Float64))
        reset_lane_tracking_fields!(buf64, k, t, dt0, ω0, μ0, true)
        buf64.acc[k] = buf32.acc[p]
        buf64.rej[k] = buf32.rej[p]
    end

    preload_homotopy_tapes!(buf64.tape, buf64.tape_res, buf64.tape_d, k, H64)
    update_weights_soa!(buf64.w, buf64.x, k, n, Float64)
    converged, ndx = correct_at_fixed_t!(buf64, buf64.x, k, item_idx, t, H64, Int32(3), 1.0e-11)
    ok = (converged || ndx <= 1.0e-6) && solve_tangent_lane!(buf64, k, item_idx, t, H64)
    @inbounds if ok
        buf64.μ[k] = max(ndx, eps(Float64))
        buf64.status[k] = ST_TRACKING
    else
        buf64.status[k] = ST_HANDOFF
    end
end

@kernel function gpu_gather_f32_to_polish_kernel!(
        @Const(polish_ids),
        buf32::PathBatchBuffers,
        pbuf::PolishBuffers,
        n::Int32,
    )
    k = Int32(@index(Global))
    @inbounds p = polish_ids[k]
    @inbounds for i in Int32(1):n
        pbuf.x[k, i] = ComplexF64(buf32.x[p, i])
    end
end

@inline function predict_standard_step!(
        buf::PathBatchBuffers, p::Int32, n::Int32, t::T, t_prev::T, dt::T, has_prev::Bool,
        eg_start::T,
    )::Tuple{T, T, T} where {T}
    step_dt, t_next = plan_continuation_step(t, dt, eg_start)
    τ_pole = hermite_pade_predict_soa!(buf, p, n, has_prev, t, t_prev, -step_dt, T === Float64, T)
    update_weights_soa!(buf.w, buf.x_hat, p, n, T)
    return (step_dt, t_next, τ_pole)
end

# Accepts a converged corrector step or shrinks the step after a failed one. On an accepted
# step that keeps tracking it leaves the tangent right-hand side in `buf.ht`, to be solved
# with the corrector's LU factors.
@inline function accept_or_reject_step!(
        buf::PathBatchBuffers, p::Int32, n::Int32, item_idx::Int32,
        H::AbstractDeviceHomotopy{T}, params::DeviceTrackerParams{T},
        converged::Bool, singular_lu::Bool, newton::NewtonLane{T}, niters::Int32,
        used_order4::Bool, norm_dx::T, step_dt::T, t_next::T, t::T, t_prev::T, dt::T, ω::T,
        μ::T, acc::Int32, rej::Int32, consec_rej::Int32, has_prev::Bool,
    )::Tuple{Int32, T, T, T, T, T, Int32, Int32, Int32, Bool} where {T}
    eg_start = params.endgame_start
    if !converged
        rej += Int32(1)
        consec_rej += Int32(1)
        dt = rejected_dt(params, newton, step_dt, niters, singular_lu, used_order4)
        eff_min_dt = effective_min_dt(params.min_step_size, t, eg_start, buf.val_streak[p], T)
        st = should_handoff_reject(singular_lu, dt, eff_min_dt, consec_rej, t, eg_start) ?
            ST_HANDOFF : ST_TRACKING
        return (st, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev)
    end
    a = params.a
    a5_ha = a * a * a * a * a * params.h_a
    x_inf = inf_norm_soa(buf.x_hat, p, n, T)
    μ_next = max(norm_dx, eps(T))
    ω = HCN.accepted_ω(newton.ω, ω)
    if step_quality_abort(x_inf, ω, μ_next, params.extended_precision, a5_ha, T)
        return (ST_HANDOFF, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev)
    end
    commit_accepted_point!(buf, p, n)
    st = if t_next <= zero(T)
        ST_NEEDS_POLISH
    elseif t_next <= eg_start && x_inf > (T === Float64 ? T(1.0e12) : T(1.0e5))
        ST_HANDOFF
    else
        ST_TRACKING
    end
    st == ST_TRACKING && prepare_tangent_rhs!(buf, p, item_idx, t_next, H)
    return (st, t_next, t, dt, ω, μ_next, acc + Int32(1), rej, Int32(0), true)
end

@inline function next_step_dt!(
        buf::PathBatchBuffers, p::Int32, n::Int32, params::DeviceTrackerParams{T},
        newton::NewtonLane{T}, ω::T, ω_prev::T, t::T, dt::T, step_dt::T, used_order4::Bool,
        τ_pole::T,
    )::Tuple{Int32, T} where {T}
    eg_start = params.endgame_start
    if T === Float64 && eg_start > zero(T) && t <= eg_start && t > zero(T) &&
            check_valuation_at_infinity_soa!(buf, p, n, t)
        return (ST_AT_INFINITY, dt)
    end
    @inbounds eff_min_dt = effective_min_dt(params.min_step_size, t, eg_start, buf.val_streak[p], T)
    dt = accepted_dt(
        params, newton, ω, ω_prev, step_dt, t, used_order4, τ_pole, eff_min_dt,
        params.max_step_size,
    )
    return (ST_TRACKING, dt)
end

@kernel function gpu_track_chunk_kernel!(
        @Const(active_ids),
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::AbstractDeviceHomotopy{T}),
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
    ) where {T}
    aid = Int32(@index(Global))
    @inbounds p = active_ids[aid]
    @inbounds st = buf.status[p]
    st == ST_TRACKING || return nothing

    n = H.n
    @inbounds item_idx = item_ids[p]
    t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev = load_lane_scalars(buf, p)

    a = params.a
    h_a = params.h_a
    max_steps = params.max_steps

    done_chunk = Int32(0)
    @inbounds while st == ST_TRACKING && done_chunk < chunk_steps && (acc + rej) < max_steps
        done_chunk += Int32(1)
        if t <= zero(T)
            st = ST_NEEDS_POLISH
            break
        end
        step_dt, t_next, τ_pole = predict_standard_step!(
            buf, p, n, t, t_prev, dt, has_prev, params.endgame_start,
        )
        used_order4 = has_prev
        converged, singular_lu, newton, norm_dx, niters = newton_correct_lane!(
            StandardPhase(), buf, p, item_idx, Int32(0), t_next, H,
            a, h_a, params.sqrt_1m2ha, ω, μ, !has_prev, T,
        )
        ω_prev = ω
        st, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev =
            accept_or_reject_step!(
            buf, p, n, item_idx, H, params, converged, singular_lu, newton, niters, used_order4,
            norm_dx, step_dt, t_next, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev,
        )
        if converged && st == ST_TRACKING
            lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
            st, dt = next_step_dt!(
                buf, p, n, params, newton, ω, ω_prev, t, dt, step_dt, used_order4, τ_pole,
            )
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_HANDOFF
    end
    store_lane_scalars!(buf, p, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev, st)
end

# Polyhedral Phase 1 in log-time τ = -log(s): τ decreases monotonically from τ0 -> 0
# (s = exp(-τ) goes 0 -> 1) with no Stage 1/2 restart and full mantissa precision near τ = 0.
@kernel function gpu_toric_init_kernel!(
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::DevicePolyhedralHomotopy{T}),
        params::DeviceTrackerParams{T},
    ) where {T}
    p = Int32(@index(Global))
    n = H.n
    @inbounds item_idx = item_ids[p]
    @inbounds cell = H.poly_cell_idx[item_idx]
    preload_homotopy_tapes!(buf.tape, buf.tape_res, buf.tape_d, p, H)
    @inbounds raw_tau0 = H.poly_tau0[cell]
    τ0 = T === Float64 ? raw_tau0 : min(raw_tau0, T(14.0))
    μ0 = T === Float64 ? T(1.0e-12) : T(1.0e-5)
    dt0 = τ0 <= zero(T) ? zero(T) : min(max(params.max_initial_step_size, T(0.25) * τ0), τ0)
    reset_lane_tracking_fields!(buf, p, τ0, dt0, T(20.0), μ0, true)
    if τ0 <= zero(T)
        @inbounds buf.status[p] = ST_NEEDS_POLISH
        return nothing
    end
    update_weights_soa!(buf.w, buf.x, p, n, T)
    prepare_toric_step_params!(buf.tape, p, cell, τ0, H)
    eval_toric_jac_soa!(buf.r, buf.J, buf.tape, buf.x, p, H)
    ok = lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
    @inbounds if ok
        eval_toric_ht_soa!(buf.ht, buf.tape_res, buf.tape_d, buf.x, τ0, p, cell, H)
        lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
        dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, T)
        buf.status[p] = isfinite(dx_n) ? ST_TRACKING : ST_RETRY_CPU
    else
        buf.status[p] = ST_RETRY_CPU
    end
end

@kernel function gpu_toric_chunk_kernel!(
        @Const(active_ids),
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::DevicePolyhedralHomotopy{T}),
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
    ) where {T}
    aid = Int32(@index(Global))
    @inbounds p = active_ids[aid]
    @inbounds st = buf.status[p]
    st == ST_TRACKING || return nothing

    n = H.n
    @inbounds item_idx = item_ids[p]
    @inbounds cell = H.poly_cell_idx[item_idx]
    @inbounds w_max = H.poly_w_max[cell]
    τ, τ_prev, dt, ω, μ, acc, rej, consec_rej, has_prev = load_lane_scalars(buf, p)

    a = params.a
    h_a = params.h_a
    sqrt_1m2ha = params.sqrt_1m2ha
    max_dt_base = params.max_step_size
    min_dt_floor = T === Float64 ? T(1.0e-12) : T(1.0e-6)
    min_dt = max(min_dt_floor, min(params.min_step_size, T(1.0e-4) / max(w_max, one(T))))
    max_steps = params.max_steps
    a5_ha = a * a * a * a * a * h_a

    done_chunk = Int32(0)
    @inbounds while st == ST_TRACKING && done_chunk < chunk_steps && (acc + rej) < max_steps
        done_chunk += Int32(1)
        if τ <= zero(T)
            st = ST_NEEDS_POLISH
            break
        end

        step_dt = min(dt, τ)
        # Do not leap across a dormant high-weight transition layer (exp(-w_max * τ) < e^-2).
        if τ * w_max > T(2.0) && step_dt > T(0.5) * τ
            step_dt = T(0.5) * τ
        end
        τ_next = τ - step_dt
        if τ_next <= T(1.0e-12)
            τ_next = zero(T)
            step_dt = τ
        end

        used_order4 = has_prev
        τ_pole = hermite_pade_predict_soa!(buf, p, n, has_prev, τ, τ_prev, -step_dt, false, T)
        update_weights_soa!(buf.w, buf.x_hat, p, n, T)

        converged, singular_lu, lane, norm_dx, niters = newton_correct_lane!(
            ToricPhase(), buf, p, item_idx, cell, τ_next, H,
            a, h_a, sqrt_1m2ha, ω, μ, !has_prev, T,
        )

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, T)
            μ_next = max(norm_dx, eps(T))
            ω_prev = ω
            ω = HCN.accepted_ω(lane.ω, ω_prev)
            if step_quality_abort(x_inf, ω, μ_next, params.extended_precision, a5_ha, T) ||
                    x_inf > T(1.0e8)
                st = ST_RETRY_CPU
                break
            end
            commit_accepted_point!(buf, p, n)
            τ_prev = τ
            τ = τ_next
            has_prev = true
            acc += Int32(1)
            consec_rej = Int32(0)
            μ = μ_next

            if τ <= zero(T)
                st = ST_NEEDS_POLISH
                break
            end

            eval_toric_ht_soa!(buf.ht, buf.tape_res, buf.tape_d, buf.x, τ, p, cell, H)
            lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
            dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, T)

            max_dt_toric = max(max_dt_base, T(0.25) * τ)
            # Log-time growth is exponential: cap the step growth and the tangent increment.
            dt_toric = isfinite(dx_n) && dx_n > zero(T) ?
                min(T(2) * step_dt, T(0.15) / dx_n) : T(2) * step_dt
            dt = max(
                min(
                    accepted_dt(
                        params, lane, ω, ω_prev, step_dt, τ, used_order4, τ_pole,
                        min_dt, max_dt_toric,
                    ), dt_toric,
                ), min_dt,
            )
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = rejected_dt(params, lane, step_dt, niters, singular_lu, used_order4)
            if singular_lu || dt < min_dt || consec_rej >= Int32(4)
                st = ST_RETRY_CPU
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_RETRY_CPU
    end
    store_lane_scalars!(buf, p, τ, τ_prev, dt, ω, μ, acc, rej, consec_rej, has_prev, st)
end

# Shared in-place polish core (used both for Float64 in-place on `PathBatchBuffers`
# and for compact Float32 polish on `PolishBuffers`). Reuses the converged LU factorization
# for condition estimation and evaluates only `target_eval` for final residual verification.
@inline function polish_fp64_lane!(
        x_buf, r_buf, ht_buf, Δx_buf, u_work, w_buf, row_scale_buf, J_buf, J_work,
        ipiv_buf, tape_buf, lane::Int32, item_idx::Int32, H::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64}, max_cond::Float64,
    )::Tuple{Float64, Float64, Float64, Int32}
    n = H.n
    prepare_step_params!(tape_buf, lane, item_idx, 0.0, H)
    acc = Inf
    j_inf = NaN
    ok_newton = false

    @inbounds for iter in Int32(1):Int32(5)
        update_weights_soa!(w_buf, x_buf, lane, n, Float64)
        eval_homotopy_jac_soa!(
            r_buf, J_buf, ht_buf, u_work, J_work, tape_buf,
            x_buf, 0.0, lane, item_idx, H, false,
        )
        j_inf = record_scaled_jac_rows_soa!(ht_buf, J_buf, w_buf, lane, n)
        if !lu_factorize_soa!(J_buf, ipiv_buf, row_scale_buf, lane, n, Float64)
            ok_newton = false
            break
        end
        lu_backsub_soa!(Δx_buf, J_buf, ipiv_buf, row_scale_buf, r_buf, lane, n, false)
        norm_dx = weighted_norm_soa(Δx_buf, w_buf, lane, n, Float64)
        if !isfinite(norm_dx)
            ok_newton = false
            break
        end
        for i in Int32(1):n
            x_buf[lane, i] = x_buf[lane, i] - Δx_buf[lane, i]
        end
        acc = norm_dx
        if norm_dx <= 1.0e-13
            ok_newton = true
            break
        end
        if iter >= Int32(2) && norm_dx > 1.0e-2
            ok_newton = false
            break
        end
    end

    @inbounds if ok_newton
        eval_target_res_only_soa!(r_buf, u_work, tape_buf, x_buf, lane, item_idx, H)
        res = max_relative_residual_from_rows_soa(r_buf, ht_buf, lane, n)
        if isfinite(res) && res <= params.max_residual
            cond_est = estimate_scaled_cond_soa!(
                ht_buf, Δx_buf, j_inf, J_buf, ipiv_buf, row_scale_buf, w_buf, lane, n,
            )
            if endpoint_polish_passes(
                    res, cond_est, acc, params.max_residual,
                    params.singular_accuracy, params.singular_cond, max_cond,
                )
                return (max(acc, eps(Float64)), res, cond_est, ST_CONVERGED)
            end
        end
    end
    return (acc, NaN, NaN, ST_NEEDS_POLISH)
end

@kernel function gpu_polish_fp64_inplace_kernel!(
        @Const(polish_ids),
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::AbstractDeviceHomotopy{Float64}),
        params::DeviceTrackerParams{Float64},
        max_cond::Float64,
    )
    k = Int32(@index(Global))
    @inbounds p = polish_ids[k]
    @inbounds item_idx = item_ids[p]
    acc, res, cond_est, st = polish_fp64_lane!(
        buf.x, buf.r, buf.ht, buf.Δx, buf.u_work, buf.w, buf.row_scale, buf.J, buf.J_work,
        buf.ipiv, buf.tape, p, item_idx, H, params, max_cond,
    )
    @inbounds if st == ST_CONVERGED
        buf.μ[p] = acc
        buf.residual[p] = res
        buf.cond_est[p] = cond_est
        buf.status[p] = ST_CONVERGED
    end
end

@kernel function gpu_polish_fp64_kernel!(
        @Const(polish_item_ids),
        pbuf::PolishBuffers,
        @Const(H::AbstractDeviceHomotopy{Float64}),
        params::DeviceTrackerParams{Float64},
    )
    k = Int32(@index(Global))
    @inbounds item_idx = polish_item_ids[k]
    acc, res, cond_est, st = polish_fp64_lane!(
        pbuf.x, pbuf.r, pbuf.ht, pbuf.Δx, pbuf.u_work, pbuf.w, pbuf.row_scale, pbuf.J, pbuf.J_work,
        pbuf.ipiv, pbuf.tape, k, item_idx, H, params, 1.0e4,
    )
    @inbounds begin
        pbuf.accuracy[k] = acc
        pbuf.residual[k] = res
        pbuf.cond_est[k] = cond_est
        pbuf.status[k] = st
    end
end

# Pack all per-path scalar fields into a single contiguous `PathOutcome{T}` array
# (shared by both `PathBatchBuffers` and `MixedBatchBuffers`).
@kernel function gpu_pack_outcomes_kernel!(
        outcomes,
        buf,
        ::Type{T},
    ) where {T}
    p = Int32(@index(Global))
    @inbounds outcomes[p] = PathOutcome{T}(
        buf.t[p],
        buf.ω[p],
        buf.μ[p],
        buf.residual[p],
        buf.cond_est[p],
        buf.acc[p],
        buf.rej[p],
        buf.status[p],
        lane_winding(buf, p),
    )
end

# Workgroup-uniform `any` of the per-work-item predicates `pred`. The flag is read between two
# barriers, so no work-item can see the next call's reset before all have read this result.
@inline function workgroup_any!(flag_smem, lid::Int32, pred::Bool)::Bool
    @inbounds begin
        if lid == Int32(1)
            flag_smem[1] = Int32(0)
        end
        @synchronize()
        if pred
            flag_smem[1] = Int32(1)
        end
        @synchronize()
        result = flag_smem[1] != Int32(0)
        @synchronize()
    end
    return result
end

# Local memory of `gpu_track_chunk_coop_kernel!`, allocation by allocation.
function coop_local_memory_bytes(
        ::Type{T}, smem_cap::Int, vec_cap::Int, p_wg::Int,
    )::Int where {T}
    c = sizeof(Complex{T})
    i = sizeof(Int32)
    return smem_cap * c + vec_cap * (c + sizeof(T) + i) + p_wg * (4 * i + c) + i
end

# `G` work-items cooperate on each path, `P_WG` paths per workgroup. Loop exits go through
# `workgroup_any!`, so every work-item reaches every barrier.
@kernel function gpu_track_chunk_coop_kernel!(
        ::Val{G},
        ::Val{P_WG},
        ::Val{SMEM_CAP},
        ::Val{VEC_CAP},
        @Const(active_ids),
        n_active::Int32,
        @Const(item_ids),
        buf::PathBatchBuffers,
        @Const(H::AbstractDeviceHomotopy{T}),
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
    ) where {G, P_WG, SMEM_CAP, VEC_CAP, T}
    lid = Int32(@index(Local))
    gid = Int32(@index(Group))
    g_i32 = Int32(G)
    lp = Int32((lid - Int32(1)) ÷ g_i32 + Int32(1))
    lane = Int32((lid - Int32(1)) % g_i32 + Int32(1))
    aid = (gid - Int32(1)) * Int32(P_WG) + lp
    in_range = aid <= n_active
    @inbounds p = in_range ? active_ids[aid] : Int32(1)
    @inbounds item_idx = in_range ? item_ids[p] : Int32(1)

    J_smem = @localmem Complex{T} (SMEM_CAP,)
    rhs_smem = @localmem Complex{T} (VEC_CAP,)
    scale_smem = @localmem T (VEC_CAP,)
    piv_smem = @localmem Int32 (VEC_CAP,)
    ok_smem = @localmem Int32 (P_WG,)
    kp_smem = @localmem Int32 (P_WG,)
    inv_piv_smem = @localmem Complex{T} (P_WG,)
    newton_active_smem = @localmem Int32 (P_WG,)
    need_dx_smem = @localmem Int32 (P_WG,)
    any_flag_smem = @localmem Int32 (1,)

    n = H.n
    a = params.a
    h_a = params.h_a
    sqrt_1m2ha = params.sqrt_1m2ha
    max_steps = params.max_steps
    ω_floor = newton_ω_floor(T)

    st = Int32(0)
    t = zero(T)
    t_prev = zero(T)
    dt = zero(T)
    ω = one(T)
    μ = eps(T)
    acc = Int32(0)
    rej = Int32(0)
    consec_rej = Int32(0)
    has_prev = false
    @inbounds if lane == Int32(1) && in_range
        st = buf.status[p]
        if st == ST_TRACKING
            t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev = load_lane_scalars(buf, p)
        end
    end

    @inbounds for _step in Int32(1):chunk_steps
        step_dt = zero(T)
        t_next = zero(T)
        used_order4 = false
        τ_pole = T(Inf)
        converged = false
        singular_lu = false
        norm_dx = zero(T)
        newton = NewtonLane(ω, a)
        ω_prev = ω
        niters = Int32(0)

        stepping = false
        if lane == Int32(1)
            newton_active_smem[lp] = Int32(0)
            need_dx_smem[lp] = Int32(0)
            if in_range && st == ST_TRACKING && (acc + rej) < max_steps
                if t <= zero(T)
                    st = ST_NEEDS_POLISH
                else
                    step_dt, t_next, τ_pole = predict_standard_step!(
                        buf, p, n, t, t_prev, dt, has_prev, params.endgame_start,
                    )
                    used_order4 = has_prev
                    prepare_step_params!(buf.tape, p, item_idx, t_next, H)
                    newton_active_smem[lp] = Int32(1)
                    stepping = true
                end
            end
        end
        workgroup_any!(any_flag_smem, lid, stepping) || break

        for k in Int32(1):(GPU_NEWTON_MAX_ITERS + Int32(1))
            na = newton_active_smem[lp] == Int32(1)
            if lane == Int32(1) && na
                niters = k
                eval_homotopy_jac_soa!(
                    buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
                    buf.x_hat, t_next, p, item_idx, H, has_fused_ht(H),
                )
            end
            workgroup_any!(any_flag_smem, lid, lane == Int32(1) && na) || break

            ok_lu = lu_factorize_smem!(
                J_smem, piv_smem, scale_smem, ok_smem, kp_smem, inv_piv_smem,
                buf.J, p, lp, lane, g_i32, n, na, T,
            )
            lu_backsub_smem!(
                buf.Δx, rhs_smem, J_smem, piv_smem, scale_smem, buf.r,
                p, lp, lane, g_i32, n, na && ok_lu, false,
            )

            if lane == Int32(1) && na
                decision = NEWTON_ABORT
                if ok_lu
                    decision, newton, norm_dx = newton_update_lane!(
                        buf, p, n, k, newton, μ, h_a, sqrt_1m2ha, !has_prev, ω_floor,
                    )
                end
                singular_lu = !ok_lu || !isfinite(norm_dx)
                converged = decision == NEWTON_CONVERGED
                if decision != NEWTON_CONTINUE
                    newton_active_smem[lp] = Int32(0)
                end
            end
            @synchronize()
        end

        if lane == Int32(1) && in_range && st == ST_TRACKING && niters > Int32(0)
            st, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev =
                accept_or_reject_step!(
                buf, p, n, item_idx, H, params, converged, singular_lu, newton, niters,
                used_order4, norm_dx, step_dt, t_next, t, t_prev, dt, ω, μ, acc, rej,
                consec_rej, has_prev,
            )
            if converged && st == ST_TRACKING
                need_dx_smem[lp] = Int32(1)
            end
        end
        @synchronize()

        nd = need_dx_smem[lp] == Int32(1)
        lu_backsub_smem!(
            buf.dx, rhs_smem, J_smem, piv_smem, scale_smem, buf.ht,
            p, lp, lane, g_i32, n, nd, true,
        )
        if lane == Int32(1) && nd
            st, dt = next_step_dt!(
                buf, p, n, params, newton, ω, ω_prev, t, dt, step_dt, used_order4, τ_pole,
            )
        end
        @synchronize()
    end

    @inbounds if lane == Int32(1) && in_range && buf.status[p] == ST_TRACKING
        if st == ST_TRACKING && (acc + rej) >= max_steps
            st = ST_HANDOFF
        end
        store_lane_scalars!(buf, p, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev, st)
    end
end
