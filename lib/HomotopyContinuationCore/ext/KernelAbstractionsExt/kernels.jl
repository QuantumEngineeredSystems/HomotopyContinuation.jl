const ST_TRACKING = Int32(HCN.GPUPathStatus.TRACKING)
const ST_CONVERGED = Int32(HCN.GPUPathStatus.CONVERGED)
const ST_NEEDS_POLISH = Int32(HCN.GPUPathStatus.NEEDS_POLISH)
const ST_HANDOFF = Int32(HCN.GPUPathStatus.HANDOFF)
const ST_RETRY_CPU = Int32(HCN.GPUPathStatus.RETRY_CPU)
const ST_AT_INFINITY = Int32(HCN.GPUPathStatus.AT_INFINITY)
const ST_SINGULAR_CONVERGED = Int32(HCN.GPUPathStatus.SINGULAR_CONVERGED)

struct StandardPhase end
struct ToricPhase end

@inline function init_t1_lane!(
        buf::PathBatchBuffers,
        p::Int32,
        item_idx::Int32,
        H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        reset_counts::Bool,
        fail_status::Int32,
    ) where {T}
    n = H.n
    reset_counts && preload_homotopy_tapes!(buf.tape, buf.tape_res, buf.tape_d, p, H)
    update_weights_soa!(buf.w, buf.x, p, n, T)
    prepare_step_params!(buf.tape, p, item_idx, one(T), H)
    eval_homotopy_jac_soa!(
        buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
        buf.x, one(T), p, item_idx, H, has_fused_ht(H),
    )
    ok = lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
    @inbounds begin
        buf.t[p] = one(T)
        buf.t_prev[p] = one(T)
        buf.dt[p] = params.max_initial_step_size
        buf.ω[p] = one(T)
        buf.μ[p] = eps(T)
        if reset_counts
            buf.residual[p] = T(NaN)
            buf.cond_est[p] = T(NaN)
            buf.acc[p] = Int32(0)
            buf.rej[p] = Int32(0)
        end
        buf.consec_rej[p] = Int32(0)
        buf.has_prev[p] = Int32(0)
        buf.val_prev[p] = zero(T)
        buf.val_x0[p] = zero(T)
        buf.val_coord[p] = Int32(0)
        buf.val_streak[p] = Int32(0)
        buf.winding[p] = Int32(1)
        if ok
            if has_param_ht(H)
                eval_homotopy_param_ht_soa!(
                    buf.ht, buf.tape_res, buf.tape_d, buf.x, one(T), p, item_idx, H,
                )
            end
            lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
            dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, T)
            buf.status[p] = isfinite(dx_n) ? ST_TRACKING : fail_status
        else
            buf.status[p] = fail_status
        end
    end
    return nothing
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
    @inbounds st = buf.status[p]
    st == ST_NEEDS_POLISH || return nothing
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
        buf64.t[k] = t
        buf64.t_prev[k] = t
        buf64.dt[k] = min(max(Float64(buf32.dt[p]), params64.min_step_size), params64.max_initial_step_size)
        buf64.ω[k] = max(Float64(buf32.ω[p]), 1.0)
        buf64.μ[k] = max(Float64(buf32.μ[p]), eps(Float64))
        buf64.residual[k] = NaN
        buf64.cond_est[k] = NaN
        buf64.acc[k] = buf32.acc[p]
        buf64.rej[k] = buf32.rej[p]
        buf64.consec_rej[k] = Int32(0)
        buf64.has_prev[k] = Int32(0)
        buf64.val_prev[k] = 0.0
        buf64.val_x0[k] = 0.0
        buf64.val_coord[k] = Int32(0)
        buf64.val_streak[k] = Int32(0)
        buf64.winding[k] = Int32(1)
    end

    preload_homotopy_tapes!(buf64.tape, buf64.tape_res, buf64.tape_d, k, H64)
    update_weights_soa!(buf64.w, buf64.x, k, n, Float64)
    # FP64 Newton polish at current t before resuming continuation.
    @inbounds t = buf64.t[k]
    prepare_step_params!(buf64.tape, k, item_idx, t, H64)
    ok_init = false
    @inbounds for _ in Int32(1):Int32(3)
        eval_homotopy_jac_soa!(
            buf64.r, buf64.J, buf64.ht, buf64.u_work, buf64.J_work, buf64.tape,
            buf64.x, t, k, item_idx, H64, has_fused_ht(H64),
        )
        if !lu_factorize_soa!(buf64.J, buf64.ipiv, buf64.row_scale, k, n, Float64)
            ok_init = false
            break
        end
        lu_backsub_soa!(buf64.Δx, buf64.J, buf64.ipiv, buf64.row_scale, buf64.r, k, n, false)
        ndx = weighted_norm_soa(buf64.Δx, buf64.w, k, n, Float64)
        if !isfinite(ndx) || ndx > 0.25
            ok_init = false
            break
        end
        for i in Int32(1):n
            buf64.x[k, i] = buf64.x[k, i] - buf64.Δx[k, i]
        end
        buf64.μ[k] = max(ndx, eps(Float64))
        if ndx <= 1.0e-11
            ok_init = true
            break
        end
        ok_init = ndx <= 1.0e-6
    end
    @inbounds if ok_init
        if has_param_ht(H64)
            eval_homotopy_param_ht_soa!(
                buf64.ht, buf64.tape_res, buf64.tape_d, buf64.x, t, k, item_idx, H64,
            )
        end
        lu_backsub_soa!(buf64.dx, buf64.J, buf64.ipiv, buf64.row_scale, buf64.ht, k, n, true)
        dx_n = weighted_norm_soa(buf64.dx, buf64.w, k, n, Float64)
        buf64.status[k] = isfinite(dx_n) ? ST_TRACKING : ST_HANDOFF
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

# Two-point Hermite-Padé [2/1] rational predictor (Euler on first step) with per-coordinate
# cubic Hermite fallback near divided-difference cancellation or pole crossings.
# When `use_pade` is false (Float32 or exponential ToricPhase), uses pure cubic Hermite
# and returns `Inf` so divided-difference noise or exponential growth never spawns fake poles.
# Returns the estimated forward pole-distance trust region τ = min_i |h * d0_i / (d0_i + d1_i)|
# over coordinates whose Padé pole lies ahead of the current step (Re(-d0 / (d0 + d1)) > 0).
@inline function hermite_pade_predict_soa!(
        buf::PathBatchBuffers, p::Int32, n::Int32,
        has_prev::Bool, t::T, t_prev::T, Δt::T, use_pade::Bool, ::Type{T},
    )::T where {T}
    @inbounds if !has_prev
        for i in Int32(1):n
            buf.x_hat[p, i] = buf.x[p, i] + Δt * buf.dx[p, i]
        end
        return T(Inf)
    end
    h = t - t_prev
    inv_h = inv(h)
    abs_h = abs(h)
    s = Δt
    s2 = s * s
    tol_c = T(1.0e-10)
    τ_min = T(Inf)
    @inbounds for i in Int32(1):n
        y0 = buf.x_prev[p, i]
        dy0 = buf.dx_prev[p, i]
        y1 = buf.x[p, i]
        dy1 = buf.dx[p, i]
        δ = (y1 - y0) * inv_h
        d0 = dy0 - δ
        d1 = dy1 - δ
        dsum = d0 + d1
        if use_pade
            scale_d = max(cabs1(dy0), cabs1(dy1), cabs1(δ), T(1.0e-12))
            ad0 = cabs1(d0)
            adsum = cabs1(dsum)
            if adsum > tol_c * scale_d && ad0 > tol_c * scale_d
                # Pole lies ahead of current step iff Re(-d0 / dsum) > 0.
                dot_d = real(d0) * real(dsum) + imag(d0) * imag(dsum)
                if dot_d < zero(T)
                    τ_i = abs_h * sqrt(abs2(d0) / abs2(dsum))
                    if isfinite(τ_i) && τ_i > zero(T)
                        τ_min = min(τ_min, τ_i)
                    end
                end
                denom = h * d0 + dsum * s
                if cabs1(denom) > T(0.25) * abs_h * ad0
                    buf.x_hat[p, i] = y1 + s * dy1 - (d1 * d1 * s2) * op_inv(denom)
                    continue
                end
            end
        end
        buf.x_hat[p, i] = y1 + s * dy1 + s2 * ((d0 + T(2) * d1) * inv_h + (s * dsum) * (inv_h * inv_h))
    end
    return τ_min
end

# Shared full-Newton corrector (max 4 iterations) for standard and log-time toric phases.
# Loads parameters once before the Newton loop since t_next / τ_next is constant across k = 1..4.
# Guards the k = 2 curvature estimate ω_est against the precision roundoff floor so healthy
# Float32 paths do not experience spurious ω blowup.
@inline function newton_correct_lane!(
        phase::Union{StandardPhase, ToricPhase},
        buf::PathBatchBuffers,
        p::Int32,
        item_idx::Int32,
        cell::Int32,
        t_next::T,
        H::AbstractDeviceHomotopy{T},
        a::T,
        h_a::T,
        sqrt_1m2ha::T,
        ω::T,
        μ::T,
        acc::Int32,
        tol_conv::T,
        tol_loose::T,
        norm_dx0_cap::T,
        require_k2_loose::Bool,
        ::Type{T},
    )::Tuple{Bool, Bool, T, T, T, Int32} where {T}
    n = H.n
    if phase isa StandardPhase
        prepare_step_params!(buf.tape, p, item_idx, t_next, H)
    else
        prepare_toric_step_params!(buf.tape, p, cell, t_next, H)
    end

    converged = false
    singular_lu = false
    norm_dx0 = zero(T)
    norm_dx_prev = zero(T)
    norm_dx = zero(T)
    ā = a
    niters = Int32(0)
    ω_dx_floor = T === Float64 ? T(1.0e-7) : T(2.0e-3)
    ω_res_floor = T(32) * eps(T)

    @inbounds for k in Int32(1):Int32(4)
        niters = k
        if phase isa StandardPhase
            eval_homotopy_jac_soa!(
                buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
                buf.x_hat, t_next, p, item_idx, H, has_fused_ht(H),
            )
        else
            eval_toric_jac_soa!(buf.r, buf.J, buf.tape, buf.x_hat, p, H)
        end
        if !lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
            singular_lu = true
            break
        end
        lu_backsub_soa!(buf.Δx, buf.J, buf.ipiv, buf.row_scale, buf.r, p, n, false)
        norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, T)
        if !isfinite(norm_dx)
            singular_lu = true
            break
        end
        for i in Int32(1):n
            buf.x_hat[p, i] = buf.x_hat[p, i] - buf.Δx[p, i]
        end
        if k == Int32(1)
            norm_dx0 = norm_dx
            if (acc > Int32(0) && T(0.125) * norm_dx0 * ω > h_a) || norm_dx0 > norm_dx0_cap
                break
            end
        else
            if k == Int32(2) && norm_dx_prev > ω_dx_floor && norm_dx > ω_res_floor
                ω_est = T(2) * norm_dx / (norm_dx_prev * norm_dx_prev)
                if isfinite(ω_est) && ω_est > zero(T)
                    ω = max(ω_est, T(0.5) * ω, T(0.1))
                end
            end
            θ = norm_dx_prev > eps(T) ? norm_dx / norm_dx_prev : zero(T)
            if θ > ā && norm_dx > tol_conv
                break
            end
        end
        loose_ok = (!require_k2_loose || k >= Int32(2)) &&
            ω * norm_dx * norm_dx < T(2) * μ * sqrt_1m2ha && norm_dx <= tol_loose
        if loose_ok || norm_dx <= tol_conv
            converged = true
            break
        end
        norm_dx_prev = norm_dx
        if k >= Int32(2)
            ā = ā * ā
        end
    end
    return (converged, singular_lu, ω, norm_dx0, norm_dx, niters)
end

# Order-matched adaptive step-size controller: order 4 (sqrt∘sqrt) for two-point
# Hermite-Padé [2/1], order 2 (sqrt) for first-step Euler, bounded by pole trust region τ.
@inline function compute_next_dt(
        step_dt::T,
        norm_dx0::T,
        ω::T,
        h_a_step::T,
        β_ω::T,
        min_dt::T,
        max_dt::T,
        prev_failed::Bool,
        used_order4::Bool,
        niters::Int32,
        growth_cap::T,
        dx_n::T,
        trust_ratio::T,
        τ_pole::T,
        ::Type{T},
    )::T where {T}
    dt_new = if isfinite(norm_dx0) && norm_dx0 > eps(T) && isfinite(ω) && ω > zero(T)
        ratio = h_a_step / (ω * norm_dx0)
        scale = used_order4 ? sqrt(sqrt(ratio)) : sqrt(ratio)
        step_dt * scale / β_ω
    else
        step_dt * T(2.0)
    end
    dt_cap = prev_failed ? step_dt : min(max_dt, step_dt * growth_cap)
    if isfinite(τ_pole) && τ_pole > zero(T)
        # Never shrink an easy 1-iteration step due to a Padé pole estimate; only cap growth.
        pole_cap = niters >= Int32(2) ? T(0.5) * τ_pole : max(step_dt, T(0.5) * τ_pole)
        dt_cap = min(dt_cap, pole_cap)
    end
    if trust_ratio > zero(T) && isfinite(dx_n) && dx_n > zero(T)
        dt_cap = min(dt_cap, trust_ratio / dx_n)
    end
    if niters >= Int32(3)
        dt_cap = min(dt_cap, step_dt * T(0.75))
    end
    return min(max(dt_new, min_dt), dt_cap)
end

# Power-series valuation detector for diverging paths in the endgame (Float64 only).
# Tracks `ν_i = t * Re(conj(x_i) * dx_i) / |x_i|^2` across consecutive endgame steps and
# declares `AT_INFINITY` only after 4 stabilized negative-valuation steps with >= 20x
# coordinate growth past `1e4` at `t < 1e-3`, matching CPU `check_at_infinity!`.
@inline function check_valuation_at_infinity_soa!(
        buf::PathBatchBuffers, p::Int32, n::Int32, t::Float64,
    )::Bool
    @inbounds begin
        i_best = Int32(0)
        ν_min = 0.0
        x_best = 0.0
        for i in Int32(1):n
            xi = buf.x[p, i]
            r2 = abs2(xi)
            r2 > 1.0 || continue
            dxi = buf.dx[p, i]
            νi = t * (real(xi) * real(dxi) + imag(xi) * imag(dxi)) / r2
            if isfinite(νi) && νi < ν_min
                ν_min = νi
                i_best = i
                x_best = sqrt(r2)
            end
        end
        if i_best > Int32(0) && ν_min < -0.2
            prev_c = buf.val_coord[p]
            prev_ν = buf.val_prev[p]
            if prev_c == i_best && abs(ν_min - prev_ν) < 0.015
                streak = buf.val_streak[p] + Int32(1)
                buf.val_streak[p] = streak
                buf.val_prev[p] = ν_min
                growth = x_best / max(buf.val_x0[p], 1.0)
                min_growth = min(max(0.25^(4.0 * ν_min), 20.0), 1.0e5)
                if streak >= Int32(4) && ν_min <= -0.25 && growth > min_growth &&
                        x_best > 1.0e4 && t < 1.0e-3
                    return true
                end
            else
                buf.val_coord[p] = i_best
                buf.val_prev[p] = ν_min
                buf.val_x0[p] = x_best
                buf.val_streak[p] = Int32(1)
            end
        else
            buf.val_coord[p] = Int32(0)
            buf.val_streak[p] = Int32(0)
        end
    end
    return false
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
    @inbounds begin
        t = buf.t[p]
        t_prev = buf.t_prev[p]
        dt = buf.dt[p]
        ω = buf.ω[p]
        μ = buf.μ[p]
        acc = buf.acc[p]
        rej = buf.rej[p]
        consec_rej = buf.consec_rej[p]
        has_prev = buf.has_prev[p] != Int32(0)
    end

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
    tol_conv = T === Float64 ? T(1.0e-10) : T(1.0e-4)
    tol_loose = T === Float64 ? T(1.0e-7) : T(3.0e-4)

    done_chunk = Int32(0)
    @inbounds while st == ST_TRACKING && done_chunk < chunk_steps && (acc + rej) < max_steps
        done_chunk += Int32(1)
        if t <= zero(T)
            st = ST_NEEDS_POLISH
            break
        end
        step_dt = min(dt, t)
        if t <= eg_start && t > T(1.0e-4) && step_dt > T(0.5) * t
            step_dt = T(0.5) * t
        end
        t_next = t - step_dt
        if t_next <= T(1.0e-12)
            t_next = zero(T)
            step_dt = t
        end

        used_order4 = has_prev
        τ_pole = hermite_pade_predict_soa!(
            buf, p, n, has_prev, t, t_prev, -step_dt, T === Float64, T,
        )
        update_weights_soa!(buf.w, buf.x_hat, p, n, T)

        converged, singular_lu, ω, norm_dx0, norm_dx, niters = newton_correct_lane!(
            StandardPhase(), buf, p, item_idx, Int32(0), t_next, H,
            a, h_a, sqrt_1m2ha, ω, μ, acc, tol_conv, tol_loose, T(0.25), false, T,
        )

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, T)
            if !isfinite(x_inf)
                st = ST_HANDOFF
                break
            end

            μ_next = max(norm_dx, eps(T))
            # Abort BEFORE accepting a step into an ill-conditioned region (including the
            # final step to t = 0) so extended precision / Stage 2 resumes from the last
            # well-separated point at t > 0 rather than risking path jumping.
            if T === Float32 && (ω * μ_next > T(0.02) || ω > T(500.0))
                st = ST_HANDOFF
                break
            end
            if T === Float64 && params.extended_precision && ω * μ_next > a5_ha
                st = ST_HANDOFF
                break
            end

            for i in Int32(1):n
                buf.x_prev[p, i] = buf.x[p, i]
                buf.dx_prev[p, i] = buf.dx[p, i]
                buf.x[p, i] = buf.x_hat[p, i]
            end
            t_prev = t
            t = t_next
            has_prev = true
            acc += Int32(1)
            prev_failed = consec_rej > Int32(0)
            consec_rej = Int32(0)
            μ = μ_next

            if t <= zero(T)
                st = ST_NEEDS_POLISH
                break
            end

            # Allow diverging Float64 endgame paths to confirm negative valuation before
            # handing off; still hand off extreme norms or non-Float64 paths to CPU.
            if t <= eg_start && x_inf > (T === Float64 ? T(1.0e12) : T(1.0e5))
                st = ST_HANDOFF
                break
            end

            if has_param_ht(H)
                eval_homotopy_param_ht_soa!(
                    buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, item_idx, H,
                )
            end
            lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)

            if T === Float64 && eg_start > zero(T) && t <= eg_start && t > zero(T)
                if check_valuation_at_infinity_soa!(buf, p, n, t)
                    st = ST_AT_INFINITY
                    break
                end
            end

            eff_min_dt = (T === Float64 && t <= eg_start && buf.val_streak[p] >= Int32(1)) ?
                min(min_dt, T(1.0e-11)) : min_dt
            dt = compute_next_dt(
                step_dt, norm_dx0, ω, h_a_step, β_ω, eff_min_dt, max_dt,
                prev_failed, used_order4, niters, T(4.0), zero(T), zero(T), τ_pole, T,
            )
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = step_dt * T(0.5)
            eff_min_dt = (T === Float64 && t <= eg_start && buf.val_streak[p] >= Int32(1)) ?
                min(min_dt, T(1.0e-11)) : min_dt
            if singular_lu || dt < eff_min_dt || consec_rej >= Int32(3) ||
                    (t <= eg_start && consec_rej >= Int32(2))
                st = ST_HANDOFF
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_HANDOFF
    end

    @inbounds begin
        buf.t[p] = t
        buf.t_prev[p] = t_prev
        buf.dt[p] = dt
        buf.ω[p] = ω
        buf.μ[p] = μ
        buf.acc[p] = acc
        buf.rej[p] = rej
        buf.consec_rej[p] = consec_rej
        buf.has_prev[p] = has_prev ? Int32(1) : Int32(0)
        buf.status[p] = st
    end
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
    @inbounds begin
        buf.t[p] = τ0
        buf.t_prev[p] = τ0
        buf.ω[p] = T(20.0)
        buf.μ[p] = T === Float64 ? T(1.0e-12) : T(1.0e-5)
        buf.residual[p] = T(NaN)
        buf.cond_est[p] = T(NaN)
        buf.acc[p] = Int32(0)
        buf.rej[p] = Int32(0)
        buf.consec_rej[p] = Int32(0)
        buf.has_prev[p] = Int32(0)
        buf.val_prev[p] = zero(T)
        buf.val_x0[p] = zero(T)
        buf.val_coord[p] = Int32(0)
        buf.val_streak[p] = Int32(0)
        buf.winding[p] = Int32(1)
    end
    if τ0 <= zero(T)
        @inbounds begin
            buf.dt[p] = zero(T)
            buf.status[p] = ST_NEEDS_POLISH
        end
        return nothing
    end
    update_weights_soa!(buf.w, buf.x, p, n, T)
    prepare_toric_step_params!(buf.tape, p, cell, τ0, H)
    eval_toric_jac_soa!(buf.r, buf.J, buf.tape, buf.x, p, H)
    ok = lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
    @inbounds begin
        buf.dt[p] = min(max(params.max_initial_step_size, T(0.25) * τ0), τ0)
        if ok
            eval_toric_ht_soa!(
                buf.ht, buf.tape_res, buf.tape_d, buf.x, τ0, p, cell, H,
            )
            lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
            dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, T)
            buf.status[p] = isfinite(dx_n) ? ST_TRACKING : ST_RETRY_CPU
        else
            buf.status[p] = ST_RETRY_CPU
        end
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
    @inbounds begin
        τ = buf.t[p]
        τ_prev = buf.t_prev[p]
        dt = buf.dt[p]
        ω = buf.ω[p]
        μ = buf.μ[p]
        acc = buf.acc[p]
        rej = buf.rej[p]
        consec_rej = buf.consec_rej[p]
        has_prev = buf.has_prev[p] != Int32(0)
    end

    a = params.a
    h_a = params.h_a
    sqrt_1m2ha = params.sqrt_1m2ha
    h_a_step = params.h_a_step
    β_ω = params.β_ω
    max_dt_base = params.max_step_size
    min_dt_floor = T === Float64 ? T(1.0e-12) : T(1.0e-6)
    min_dt = max(min_dt_floor, min(params.min_step_size, T(1.0e-4) / max(w_max, one(T))))
    max_steps = params.max_steps
    a5_ha = a * a * a * a * a * h_a
    tol_conv = T === Float64 ? T(1.0e-10) : T(1.0e-4)
    tol_loose = T === Float64 ? T(1.0e-7) : T(3.0e-4)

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
        τ_pole = hermite_pade_predict_soa!(
            buf, p, n, has_prev, τ, τ_prev, -step_dt, false, T,
        )
        update_weights_soa!(buf.w, buf.x_hat, p, n, T)

        converged, singular_lu, ω, norm_dx0, norm_dx, niters = newton_correct_lane!(
            ToricPhase(), buf, p, item_idx, cell, τ_next, H,
            a, h_a, sqrt_1m2ha, ω, μ, acc, tol_conv, tol_loose, T(0.1), true, T,
        )

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, T)
            if !isfinite(x_inf) || x_inf > T(1.0e8)
                st = ST_RETRY_CPU
                break
            end
            μ_next = max(norm_dx, eps(T))
            if T === Float64
                if params.extended_precision && ω * μ_next > a5_ha
                    st = ST_RETRY_CPU
                    break
                end
            else
                if ω * μ_next > T(0.005) || ω > T(250.0)
                    st = ST_RETRY_CPU
                    break
                end
            end
            for i in Int32(1):n
                buf.x_prev[p, i] = buf.x[p, i]
                buf.dx_prev[p, i] = buf.dx[p, i]
                buf.x[p, i] = buf.x_hat[p, i]
            end
            τ_prev = τ
            τ = τ_next
            has_prev = true
            acc += Int32(1)
            prev_failed = consec_rej > Int32(0)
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
            dt = compute_next_dt(
                step_dt, norm_dx0, ω, h_a_step, β_ω, min_dt, max_dt_toric,
                prev_failed, used_order4, niters, T(2.0), dx_n, T(0.15), τ_pole, T,
            )
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = step_dt * T(0.5)
            if singular_lu || dt < min_dt || consec_rej >= Int32(4)
                st = ST_RETRY_CPU
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_RETRY_CPU
    end

    @inbounds begin
        buf.t[p] = τ
        buf.t_prev[p] = τ_prev
        buf.dt[p] = dt
        buf.ω[p] = ω
        buf.μ[p] = μ
        buf.acc[p] = acc
        buf.rej[p] = rej
        buf.consec_rej[p] = consec_rej
        buf.has_prev[p] = has_prev ? Int32(1) : Int32(0)
        buf.status[p] = st
    end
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
            acc_cap = min(1.0e-10, params.singular_accuracy)
            cond_cap = min(max_cond, params.singular_cond)
            if isfinite(cond_est) && cond_est <= cond_cap && acc <= acc_cap
                return (max(acc, eps(Float64)), res, cond_est, ST_CONVERGED)
            end
        end
    end

    return (acc, NaN, NaN, ST_NEEDS_POLISH)
end

# Zero-copy in-place ComplexF64 polish on an already-allocated Float64 PathBatchBuffers.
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

# Compact ComplexF64 polish on PolishBuffers (for Float32 bulk endpoints).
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

# Pack all per-path scalar fields into a single contiguous `PathOutcome{T}` array so the
# host downloads scalar outcomes in one D2H transfer instead of 8 separate round-trips.
@kernel function gpu_pack_outcomes_kernel!(
        outcomes,
        buf::PathBatchBuffers,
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
        buf.winding[p],
    )
end

# Cooperative shared-memory continuation kernel: `G` lanes cooperate per path, with `P_WG`
# paths per workgroup (`workgroupsize = G * P_WG`, `ndrange = cld(n_active, P_WG) * G * P_WG`).
# Every `@synchronize()` is executed unconditionally by every thread in the workgroup so
# execution is deadlock-free across CUDA, AMDGPU, Metal, oneAPI, and CPU backends.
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
    h_a_step = params.h_a_step
    β_ω = params.β_ω
    max_dt = params.max_step_size
    min_dt = params.min_step_size
    eg_start = params.endgame_start
    max_steps = params.max_steps
    a5_ha = a * a * a * a * a * h_a
    tol_conv = T === Float64 ? T(1.0e-10) : T(1.0e-4)
    tol_loose = T === Float64 ? T(1.0e-7) : T(3.0e-4)
    ω_dx_floor = T === Float64 ? T(1.0e-7) : T(2.0e-3)
    ω_res_floor = T(32) * eps(T)

    # Scalar state is owned by lane 1 of each path.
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
            t = buf.t[p]
            t_prev = buf.t_prev[p]
            dt = buf.dt[p]
            ω = buf.ω[p]
            μ = buf.μ[p]
            acc = buf.acc[p]
            rej = buf.rej[p]
            consec_rej = buf.consec_rej[p]
            has_prev = buf.has_prev[p] != Int32(0)
        end
    end

    @inbounds for _step in Int32(1):chunk_steps
        if lid == Int32(1)
            any_flag_smem[1] = Int32(0)
        end
        if lane == Int32(1)
            newton_active_smem[lp] = Int32(0)
            need_dx_smem[lp] = Int32(0)
        end
        @synchronize()

        step_dt = zero(T)
        t_next = zero(T)
        used_order4 = false
        τ_pole = T(Inf)
        converged = false
        singular_lu = false
        norm_dx0 = zero(T)
        norm_dx_prev = zero(T)
        norm_dx = zero(T)
        ā = a
        niters = Int32(0)

        if lane == Int32(1) && in_range && st == ST_TRACKING && (acc + rej) < max_steps
            if t <= zero(T)
                st = ST_NEEDS_POLISH
            else
                step_dt = min(dt, t)
                if t <= eg_start && t > T(1.0e-4) && step_dt > T(0.5) * t
                    step_dt = T(0.5) * t
                end
                t_next = t - step_dt
                if t_next <= T(1.0e-12)
                    t_next = zero(T)
                    step_dt = t
                end
                used_order4 = has_prev
                τ_pole = hermite_pade_predict_soa!(
                    buf, p, n, has_prev, t, t_prev, -step_dt, T === Float64, T,
                )
                update_weights_soa!(buf.w, buf.x_hat, p, n, T)
                prepare_step_params!(buf.tape, p, item_idx, t_next, H)
                newton_active_smem[lp] = Int32(1)
                any_flag_smem[1] = Int32(1)
            end
        end
        @synchronize()
        any_flag_smem[1] == Int32(0) && break

        for k in Int32(1):Int32(4)
            if lid == Int32(1)
                any_flag_smem[1] = Int32(0)
            end
            @synchronize()
            na = newton_active_smem[lp] == Int32(1)
            if lane == Int32(1) && na
                any_flag_smem[1] = Int32(1)
                niters = k
                eval_homotopy_jac_soa!(
                    buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
                    buf.x_hat, t_next, p, item_idx, H, has_fused_ht(H),
                )
            end
            @synchronize()
            any_flag_smem[1] == Int32(0) && break

            ok_lu = lu_factorize_smem!(
                J_smem, piv_smem, scale_smem, ok_smem, kp_smem, inv_piv_smem,
                buf.J, p, lp, lane, g_i32, n, na, T,
            )
            lu_backsub_smem!(
                buf.Δx, rhs_smem, J_smem, piv_smem, scale_smem, buf.r,
                p, lp, lane, g_i32, n, na && ok_lu, false,
            )

            if lane == Int32(1) && na
                if !ok_lu
                    singular_lu = true
                    newton_active_smem[lp] = Int32(0)
                else
                    norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, T)
                    if !isfinite(norm_dx)
                        singular_lu = true
                        newton_active_smem[lp] = Int32(0)
                    else
                        for i in Int32(1):n
                            buf.x_hat[p, i] = buf.x_hat[p, i] - buf.Δx[p, i]
                        end
                        stop_n = false
                        if k == Int32(1)
                            norm_dx0 = norm_dx
                            if (acc > Int32(0) && T(0.125) * norm_dx0 * ω > h_a) || norm_dx0 > T(0.25)
                                stop_n = true
                            end
                        else
                            if k == Int32(2) && norm_dx_prev > ω_dx_floor && norm_dx > ω_res_floor
                                ω_est = T(2) * norm_dx / (norm_dx_prev * norm_dx_prev)
                                if isfinite(ω_est) && ω_est > zero(T)
                                    ω = max(ω_est, T(0.5) * ω, T(0.1))
                                end
                            end
                            θ = norm_dx_prev > eps(T) ? norm_dx / norm_dx_prev : zero(T)
                            if θ > ā && norm_dx > tol_conv
                                stop_n = true
                            end
                        end
                        if !stop_n
                            loose_ok = ω * norm_dx * norm_dx < T(2) * μ * sqrt_1m2ha &&
                                norm_dx <= tol_loose
                            if loose_ok || norm_dx <= tol_conv
                                converged = true
                                stop_n = true
                            end
                        end
                        if stop_n
                            newton_active_smem[lp] = Int32(0)
                        else
                            norm_dx_prev = norm_dx
                            if k >= Int32(2)
                                ā = ā * ā
                            end
                        end
                    end
                end
            end
            @synchronize()
        end

        # Step acceptance / rejection on lane 1; defer tangent solve `J * dx = -H_t` to
        # cooperative `lu_backsub_smem!` reusing the converged SMEM LU factors.
        prev_failed = false
        if lane == Int32(1) && in_range && st == ST_TRACKING && niters > Int32(0)
            if converged
                x_inf = inf_norm_soa(buf.x_hat, p, n, T)
                μ_next = max(norm_dx, eps(T))
                if !isfinite(x_inf)
                    st = ST_HANDOFF
                elseif T === Float32 && (ω * μ_next > T(0.02) || ω > T(500.0))
                    st = ST_HANDOFF
                elseif T === Float64 && params.extended_precision && ω * μ_next > a5_ha
                    st = ST_HANDOFF
                else
                    for i in Int32(1):n
                        buf.x_prev[p, i] = buf.x[p, i]
                        buf.dx_prev[p, i] = buf.dx[p, i]
                        buf.x[p, i] = buf.x_hat[p, i]
                    end
                    t_prev = t
                    t = t_next
                    has_prev = true
                    acc += Int32(1)
                    prev_failed = consec_rej > Int32(0)
                    consec_rej = Int32(0)
                    μ = μ_next
                    if t <= zero(T)
                        st = ST_NEEDS_POLISH
                    elseif t <= eg_start && x_inf > (T === Float64 ? T(1.0e12) : T(1.0e5))
                        st = ST_HANDOFF
                    else
                        if has_param_ht(H)
                            eval_homotopy_param_ht_soa!(
                                buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, item_idx, H,
                            )
                        end
                        need_dx_smem[lp] = Int32(1)
                    end
                end
            else
                rej += Int32(1)
                consec_rej += Int32(1)
                dt = step_dt * T(0.5)
                eff_min_dt = (T === Float64 && t <= eg_start && buf.val_streak[p] >= Int32(1)) ?
                    min(min_dt, T(1.0e-11)) : min_dt
                if singular_lu || dt < eff_min_dt || consec_rej >= Int32(3) ||
                        (t <= eg_start && consec_rej >= Int32(2))
                    st = ST_HANDOFF
                end
            end
        end
        @synchronize()

        nd = need_dx_smem[lp] == Int32(1)
        lu_backsub_smem!(
            buf.dx, rhs_smem, J_smem, piv_smem, scale_smem, buf.ht,
            p, lp, lane, g_i32, n, nd, true,
        )

        if lane == Int32(1) && nd
            if T === Float64 && eg_start > zero(T) && t <= eg_start && t > zero(T) &&
                    check_valuation_at_infinity_soa!(buf, p, n, t)
                st = ST_AT_INFINITY
            else
                eff_min_dt = (T === Float64 && t <= eg_start && buf.val_streak[p] >= Int32(1)) ?
                    min(min_dt, T(1.0e-11)) : min_dt
                dt = compute_next_dt(
                    step_dt, norm_dx0, ω, h_a_step, β_ω, eff_min_dt, max_dt,
                    prev_failed, used_order4, niters, T(4.0), zero(T), zero(T), τ_pole, T,
                )
            end
        end
        @synchronize()
    end

    @inbounds if lane == Int32(1) && in_range && buf.status[p] == ST_TRACKING
        if st == ST_TRACKING && (acc + rej) >= max_steps
            st = ST_HANDOFF
        end
        buf.t[p] = t
        buf.t_prev[p] = t_prev
        buf.dt[p] = dt
        buf.ω[p] = ω
        buf.μ[p] = μ
        buf.acc[p] = acc
        buf.rej[p] = rej
        buf.consec_rej[p] = consec_rej
        buf.has_prev[p] = has_prev ? Int32(1) : Int32(0)
        buf.status[p] = st
    end
end

# ------------------------------------------------------------------------------
# Mixed-precision Newton-IR kernels (FP64 state & residual + FP32 Jacobian & LU)
# ------------------------------------------------------------------------------

@inline function mixed_hermite_pade_predict_soa!(
        buf::MixedBatchBuffers, p::Int32, n::Int32,
        has_prev::Bool, t::Float64, t_prev::Float64, Δt::Float64,
    )::Float64
    @inbounds if !has_prev
        for i in Int32(1):n
            buf.x_hat[p, i] = buf.x[p, i] + Δt * buf.dx[p, i]
        end
        return Inf
    end
    h = t - t_prev
    inv_h = inv(h)
    abs_h = abs(h)
    s = Δt
    s2 = s * s
    tol_c = 1.0e-10
    τ_min = Inf
    @inbounds for i in Int32(1):n
        y0 = buf.x_prev[p, i]
        dy0 = buf.dx_prev[p, i]
        y1 = buf.x[p, i]
        dy1 = buf.dx[p, i]
        δ = (y1 - y0) * inv_h
        d0 = dy0 - δ
        d1 = dy1 - δ
        dsum = d0 + d1
        scale_d = max(cabs1(dy0), cabs1(dy1), cabs1(δ), 1.0e-12)
        ad0 = cabs1(d0)
        adsum = cabs1(dsum)
        if adsum > tol_c * scale_d && ad0 > tol_c * scale_d
            dot_d = real(d0) * real(dsum) + imag(d0) * imag(dsum)
            if dot_d < 0.0
                τ_i = abs_h * sqrt(abs2(d0) / abs2(dsum))
                if isfinite(τ_i) && τ_i > 0.0
                    τ_min = min(τ_min, τ_i)
                end
            end
            denom = h * d0 + dsum * s
            if cabs1(denom) > 0.25 * abs_h * ad0
                buf.x_hat[p, i] = y1 + s * dy1 - (d1 * d1 * s2) * op_inv(denom)
                continue
            end
        end
        buf.x_hat[p, i] = y1 + s * dy1 + s2 * ((d0 + 2.0 * d1) * inv_h + (s * dsum) * (inv_h * inv_h))
    end
    return τ_min
end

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
        @inbounds st0 = buf.status[p]
        st0 == ST_NEEDS_POLISH || return nothing
    end
    n = H64.n
    @inbounds item_idx = item_ids[p]
    if reset_counts
        preload_homotopy_tapes!(buf.tape32, buf.tape_res, buf.tape_d, p, H64)
    end
    update_weights_soa!(buf.w, buf.x, p, n, Float64)
    prepare_step_params!(buf.tape32, p, item_idx, 1.0f0, H32)
    prepare_eval_step_params!(buf.tape_res, p, item_idx, 1.0, H64)
    ok = factor_jac_f32_from_f64!(buf, buf.x, 1.0, p, item_idx, H32)
    @inbounds begin
        buf.t[p] = 1.0
        buf.t_prev[p] = 1.0
        buf.dt[p] = params.max_initial_step_size
        buf.ω[p] = 1.0
        buf.μ[p] = eps(Float64)
        if reset_counts
            buf.residual[p] = NaN
            buf.cond_est[p] = NaN
            buf.acc[p] = Int32(0)
            buf.rej[p] = Int32(0)
        end
        buf.consec_rej[p] = Int32(0)
        buf.has_prev[p] = Int32(0)
        if ok
            if has_param_ht(H64)
                eval_homotopy_param_ht_soa!(
                    buf.ht, buf.tape_res, buf.tape_d, buf.x, 1.0, p, item_idx, H64,
                )
            else
                eval_homotopy_res_soa!(
                    buf.r, buf.ht, buf.u_work, buf.tape_res, buf.x, 1.0, p, item_idx, H64, true,
                )
            end
            solve_f32_into_f64!(buf.dx, buf.ht, buf, p, n, true)
            dx_n = weighted_norm_soa(buf.dx, buf.w, p, n, Float64)
            buf.status[p] = isfinite(dx_n) ? ST_TRACKING : fail_status
        else
            buf.status[p] = fail_status
        end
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
    @inbounds begin
        t = buf.t[p]
        t_prev = buf.t_prev[p]
        dt = buf.dt[p]
        ω = buf.ω[p]
        μ = buf.μ[p]
        acc = buf.acc[p]
        rej = buf.rej[p]
        consec_rej = buf.consec_rej[p]
        has_prev = buf.has_prev[p] != Int32(0)
    end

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
        step_dt = min(dt, t)
        if t <= eg_start && t > 1.0e-4 && step_dt > 0.5 * t
            step_dt = 0.5 * t
        end
        t_next = t - step_dt
        if t_next <= 1.0e-12
            t_next = 0.0
            step_dt = t
        end

        used_order4 = has_prev
        τ_pole = mixed_hermite_pade_predict_soa!(buf, p, n, has_prev, t, t_prev, -step_dt)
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
                if k == Int32(2) && norm_dx_prev > 1.0e-7 && norm_dx > 32.0 * eps(Float64)
                    ω_est = 2.0 * norm_dx / (norm_dx_prev * norm_dx_prev)
                    if isfinite(ω_est) && ω_est > 0.0
                        ω = max(ω_est, 0.5 * ω, 0.1)
                    end
                end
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
            if k >= Int32(2) && !need_factor
                ā = min(ā, 0.5)
            elseif k >= Int32(2)
                ā = ā * ā
            end
        end

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, Float64)
            if !isfinite(x_inf)
                st = ST_HANDOFF
                break
            end
            μ_next = max(norm_dx, eps(Float64))
            # Abort before accepting a step into an ill-conditioned or clustered region
            # where the Float32 Jacobian loses precision and could jump paths.
            if ω * μ_next > 1.0e-3 || ω > 500.0
                st = ST_HANDOFF
                break
            end
            for i in Int32(1):n
                buf.x_prev[p, i] = buf.x[p, i]
                buf.dx_prev[p, i] = buf.dx[p, i]
                buf.x[p, i] = buf.x_hat[p, i]
            end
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
            if params.extended_precision && ω * μ > a5_ha
                st = ST_HANDOFF
                break
            end
            if t <= eg_start && x_inf > 1.0e5
                st = ST_HANDOFF
                break
            end

            if has_param_ht(H64)
                eval_homotopy_param_ht_soa!(
                    buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, item_idx, H64,
                )
            else
                eval_homotopy_res_soa!(
                    buf.r, buf.ht, buf.u_work, buf.tape_res, buf.x, t, p, item_idx, H64, true,
                )
            end
            solve_f32_into_f64!(buf.dx, buf.ht, buf, p, n, true)

            dt = compute_next_dt(
                step_dt, norm_dx0, ω, h_a_step, β_ω, min_dt, max_dt,
                prev_failed, used_order4, n_factor, 4.0, 0.0, 0.0, τ_pole, Float64,
            )
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = step_dt * 0.5
            if singular_lu || dt < min_dt || consec_rej >= Int32(3) ||
                    (t <= eg_start && consec_rej >= Int32(2))
                st = ST_HANDOFF
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_HANDOFF
    end

    @inbounds begin
        buf.t[p] = t
        buf.t_prev[p] = t_prev
        buf.dt[p] = dt
        buf.ω[p] = ω
        buf.μ[p] = μ
        buf.acc[p] = acc
        buf.rej[p] = rej
        buf.consec_rej[p] = consec_rej
        buf.has_prev[p] = has_prev ? Int32(1) : Int32(0)
        buf.status[p] = st
    end
end

# In-place mixed-precision polish at t = 0: FP32 LU + FP64 target_eval residual IR.
# Endpoints whose condition number exceeds `max_cond` stay `ST_NEEDS_POLISH` for FP64/DF64.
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
    n = H64.n

    prepare_step_params!(buf.tape32, p, item_idx, 0.0f0, H32)
    update_weights_soa!(buf.w, buf.x, p, n, Float64)
    @inbounds for i in Int32(1):n
        buf.x32[p, i] = ComplexF32(buf.x[p, i])
    end
    eval_homotopy_jac_soa!(
        buf.r32, buf.J32, buf.ht32, buf.u_work32, buf.J_work32, buf.tape32,
        buf.x32, 0.0f0, p, item_idx, H32, false,
    )
    j_inf = record_scaled_jac_rows_soa!(buf.ht, buf.J32, buf.w, p, n, Float64)
    if !lu_factorize_soa!(buf.J32, buf.ipiv, buf.row_scale32, p, n, Float32)
        return nothing
    end

    acc = Inf
    ok_newton = false
    @inbounds for iter in Int32(1):Int32(6)
        eval_target_res_only_soa!(buf.r, buf.u_work, buf.tape_res, buf.x, p, item_idx, H64)
        solve_f32_into_f64!(buf.Δx, buf.r, buf, p, n, false)
        norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, Float64)
        if !isfinite(norm_dx)
            ok_newton = false
            break
        end
        for i in Int32(1):n
            buf.x[p, i] = buf.x[p, i] - buf.Δx[p, i]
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
        eval_target_res_only_soa!(buf.r, buf.u_work, buf.tape_res, buf.x, p, item_idx, H64)
        res = max_relative_residual_from_rows_soa(buf.r, buf.ht, p, n)
        if isfinite(res) && res <= params.max_residual
            for i in Int32(1):n
                buf.ht32[p, i] = one(ComplexF32)
            end
            lu_backsub_soa!(buf.Δx32, buf.J32, buf.ipiv, buf.row_scale32, buf.ht32, p, n, false)
            for i in Int32(1):n
                buf.Δx[p, i] = ComplexF64(buf.Δx32[p, i])
            end
            inv_est = weighted_norm_soa(buf.Δx, buf.w, p, n, Float64)
            cond_est = isfinite(inv_est) ? j_inf * inv_est : NaN
            acc_cap = min(1.0e-10, params.singular_accuracy)
            cond_cap = min(max_cond, params.singular_cond)
            if isfinite(cond_est) && cond_est <= cond_cap && acc <= acc_cap
                buf.μ[p] = max(acc, eps(Float64))
                buf.residual[p] = res
                buf.cond_est[p] = cond_est
                buf.status[p] = ST_CONVERGED
            end
        end
    end
end

@kernel function gpu_pack_mixed_outcomes_kernel!(
        outcomes,
        buf::MixedBatchBuffers,
    )
    p = Int32(@index(Global))
    @inbounds outcomes[p] = PathOutcome{Float64}(
        buf.t[p],
        buf.ω[p],
        buf.μ[p],
        buf.residual[p],
        buf.cond_est[p],
        buf.acc[p],
        buf.rej[p],
        buf.status[p],
        Int32(1),
    )
end

# ------------------------------------------------------------------------------
# Compacted extended-precision IR polish (DoubleF64+Float64 or DoubleF32+Float32)
# ------------------------------------------------------------------------------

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

# Factorize Jacobian in `TL` (`Float64` or `Float32`), evaluate residual in `TE`
# (`DoubleF64` or `DoubleF32`), and run iterative refinement on device so ill-conditioned
# algebraic endpoints (cond up to ~1e12 in DF64, or FP32-only backends in DF32) converge
# without CPU fallback.
@kernel function gpu_polish_extended_kernel!(
        @Const(ext_item_ids),
        ebuf::ExtendedPolishBuffers,
        @Const(H_ext::AbstractDeviceHomotopy{TE}),
        @Const(H_lo::AbstractDeviceHomotopy{TL}),
        max_residual::Float64,
        singular_accuracy::Float64,
        singular_cond::Float64,
        max_cond::Float64,
    ) where {TE <: AbstractFloat, TL <: AbstractFloat}
    k = Int32(@index(Global))
    @inbounds item_idx = ext_item_ids[k]
    n = H_lo.n

    prepare_step_params!(ebuf.tape_lo, k, item_idx, zero(TL), H_lo)
    @inbounds for i in Int32(1):n
        v = ebuf.x_ext[k, i]
        ebuf.x_lo[k, i] = Complex{TL}(TL(real(v)), TL(imag(v)))
    end
    update_weights_soa!(ebuf.w_lo, ebuf.x_lo, k, n, TL)
    eval_homotopy_jac_soa!(
        ebuf.r_lo, ebuf.J_lo, ebuf.ht_lo, ebuf.u_work_lo, ebuf.J_work_lo, ebuf.tape_lo,
        ebuf.x_lo, zero(TL), k, item_idx, H_lo, false,
    )
    j_inf = record_scaled_jac_rows_soa!(ebuf.ht_lo, ebuf.J_lo, ebuf.w_lo, k, n, TL)
    if !lu_factorize_soa!(ebuf.J_lo, ebuf.ipiv, ebuf.row_scale_lo, k, n, TL)
        @inbounds begin
            ebuf.accuracy[k] = Inf
            ebuf.residual[k] = NaN
            ebuf.cond_est[k] = NaN
            ebuf.status[k] = ST_NEEDS_POLISH
        end
        return nothing
    end

    acc = Inf
    ok_newton = false
    tol_target = TL === Float64 ? 1.0e-14 : 1.0e-12
    @inbounds for iter in Int32(1):Int32(8)
        eval_target_res_only_soa!(
            ebuf.r_ext, ebuf.u_work_ext, ebuf.tape_ext, ebuf.x_ext, k, item_idx, H_ext,
        )
        for i in Int32(1):n
            rv = ebuf.r_ext[k, i]
            ebuf.r_lo[k, i] = Complex{TL}(TL(real(rv)), TL(imag(rv)))
        end
        lu_backsub_soa!(
            ebuf.Δx_lo, ebuf.J_lo, ebuf.ipiv, ebuf.row_scale_lo, ebuf.r_lo, k, n, false,
        )
        norm_dx = Float64(weighted_norm_soa(ebuf.Δx_lo, ebuf.w_lo, k, n, TL))
        if !isfinite(norm_dx)
            ok_newton = false
            break
        end
        for i in Int32(1):n
            dv = ebuf.Δx_lo[k, i]
            ebuf.x_ext[k, i] = ebuf.x_ext[k, i] - Complex{TE}(TE(real(dv)), TE(imag(dv)))
        end
        acc = norm_dx
        if norm_dx <= tol_target
            ok_newton = true
            break
        end
        if iter >= Int32(2) && norm_dx > 1.0e-1
            ok_newton = false
            break
        end
        if iter == Int32(2) && norm_dx > 1.0e-4
            for i in Int32(1):n
                v = ebuf.x_ext[k, i]
                ebuf.x_lo[k, i] = Complex{TL}(TL(real(v)), TL(imag(v)))
            end
            update_weights_soa!(ebuf.w_lo, ebuf.x_lo, k, n, TL)
            eval_homotopy_jac_soa!(
                ebuf.r_lo, ebuf.J_lo, ebuf.ht_lo, ebuf.u_work_lo, ebuf.J_work_lo, ebuf.tape_lo,
                ebuf.x_lo, zero(TL), k, item_idx, H_lo, false,
            )
            j_inf = record_scaled_jac_rows_soa!(ebuf.ht_lo, ebuf.J_lo, ebuf.w_lo, k, n, TL)
            if !lu_factorize_soa!(ebuf.J_lo, ebuf.ipiv, ebuf.row_scale_lo, k, n, TL)
                ok_newton = false
                break
            end
        end
    end

    @inbounds if ok_newton
        eval_target_res_only_soa!(
            ebuf.r_ext, ebuf.u_work_ext, ebuf.tape_ext, ebuf.x_ext, k, item_idx, H_ext,
        )
        res = max_relative_residual_from_rows_soa(ebuf.r_ext, ebuf.ht_lo, k, n)
        if isfinite(res) && res <= max_residual
            cond_est = estimate_scaled_cond_soa!(
                ebuf.ht_lo, ebuf.Δx_lo, j_inf, ebuf.J_lo, ebuf.ipiv,
                ebuf.row_scale_lo, ebuf.w_lo, k, n, TL,
            )
            acc_cap = min(1.0e-10, singular_accuracy)
            cond_cap = min(max_cond, singular_cond)
            if isfinite(cond_est) && cond_est <= cond_cap && acc <= acc_cap
                ebuf.accuracy[k] = max(acc, eps(Float64))
                ebuf.residual[k] = res
                ebuf.cond_est[k] = cond_est
                ebuf.status[k] = ST_CONVERGED
                return nothing
            end
        end
    end

    @inbounds begin
        ebuf.accuracy[k] = acc
        ebuf.residual[k] = NaN
        ebuf.cond_est[k] = NaN
        ebuf.status[k] = ST_NEEDS_POLISH
    end
end
