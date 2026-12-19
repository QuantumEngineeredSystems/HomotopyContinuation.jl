const ST_TRACKING = Int32(HCN.GPUPathStatus.TRACKING)
const ST_CONVERGED = Int32(HCN.GPUPathStatus.CONVERGED)
const ST_NEEDS_POLISH = Int32(HCN.GPUPathStatus.NEEDS_POLISH)
const ST_HANDOFF = Int32(HCN.GPUPathStatus.HANDOFF)
const ST_RETRY_CPU = Int32(HCN.GPUPathStatus.RETRY_CPU)
const ST_AT_INFINITY = Int32(HCN.GPUPathStatus.AT_INFINITY)
const ST_SINGULAR_CONVERGED = Int32(HCN.GPUPathStatus.SINGULAR_CONVERGED)

const NEWTON_CONTINUE = Int8(0)
const NEWTON_CONVERGED = Int8(1)
const NEWTON_ABORT = Int8(2)

struct StandardPhase end
struct ToricPhase end
struct MonodromySegPhase end

@inline lane_winding(buf::PathBatchBuffers, p::Int32)::Int32 = @inbounds buf.winding[p]
@inline lane_winding(::MixedBatchBuffers, ::Int32)::Int32 = Int32(1)

@inline function reset_lane_tracking_fields!(
        buf::PathBatchBuffers, p::Int32, t0::T, dt0::T, ω0::T, μ0::T, reset_counts::Bool,
    ) where {T}
    @inbounds begin
        buf.t[p] = t0
        buf.t_prev[p] = t0
        buf.dt[p] = dt0
        buf.ω[p] = ω0
        buf.μ[p] = μ0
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
    end
    return nothing
end

@inline function reset_lane_tracking_fields!(
        buf::MixedBatchBuffers, p::Int32, t0::Float64, dt0::Float64,
        ω0::Float64, μ0::Float64, reset_counts::Bool,
    )
    @inbounds begin
        buf.t[p] = t0
        buf.t_prev[p] = t0
        buf.dt[p] = dt0
        buf.ω[p] = ω0
        buf.μ[p] = μ0
        if reset_counts
            buf.residual[p] = NaN
            buf.cond_est[p] = NaN
            buf.acc[p] = Int32(0)
            buf.rej[p] = Int32(0)
        end
        buf.consec_rej[p] = Int32(0)
        buf.has_prev[p] = Int32(0)
    end
    return nothing
end

@inline function load_lane_scalars(buf, p::Int32)
    @inbounds return (
        buf.t[p],
        buf.t_prev[p],
        buf.dt[p],
        buf.ω[p],
        buf.μ[p],
        buf.acc[p],
        buf.rej[p],
        buf.consec_rej[p],
        buf.has_prev[p] != Int32(0),
    )
end

@inline function store_lane_scalars!(
        buf, p::Int32, t, t_prev, dt, ω, μ,
        acc::Int32, rej::Int32, consec_rej::Int32, has_prev::Bool, st::Int32,
    )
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
    return nothing
end

@inline function commit_accepted_point!(buf, p::Int32, n::Int32)
    @inbounds for i in Int32(1):n
        buf.x_prev[p, i] = buf.x[p, i]
        buf.dx_prev[p, i] = buf.dx[p, i]
        buf.x[p, i] = buf.x_hat[p, i]
    end
    return nothing
end

@inline function plan_continuation_step(t::T, dt::T, eg_start::T)::Tuple{T, T} where {T}
    step_dt = min(dt, t)
    if eg_start > zero(T) && t <= eg_start && t > T(1.0e-4) && step_dt > T(0.5) * t
        step_dt = T(0.5) * t
    end
    t_next = t - step_dt
    if t_next <= T(1.0e-12)
        t_next = zero(T)
        step_dt = t
    end
    return (step_dt, t_next)
end

# Two-point Hermite-Pade [2/1] rational predictor (Euler on first step) with per-coordinate
# cubic Hermite fallback near divided-difference cancellation or pole crossings.
# When `use_pade` is false (Float32 or exponential ToricPhase), uses pure cubic Hermite
# and returns `Inf` so divided-difference noise or exponential growth never spawns fake poles.
# Returns the estimated forward pole-distance trust region τ = min_i |h * d0_i / (d0_i + d1_i)|
# over coordinates whose Pade pole lies ahead of the current step (Re(-d0 / (d0 + d1)) > 0).
@inline function hermite_pade_predict_soa!(
        buf, p::Int32, n::Int32,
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

# Guards the k = 2 curvature estimate ω_est against the precision roundoff floor so healthy
# Float32 paths do not experience spurious ω blowup.
@inline function newton_update_ω(
        k::Int32, norm_dx::T, norm_dx_prev::T, ω::T, ::Type{T},
    )::T where {T}
    ω_dx_floor = T === Float64 ? T(1.0e-7) : T(2.0e-3)
    ω_res_floor = T(32) * eps(T)
    if k == Int32(2) && norm_dx_prev > ω_dx_floor && norm_dx > ω_res_floor
        ω_est = T(2) * norm_dx / (norm_dx_prev * norm_dx_prev)
        if isfinite(ω_est) && ω_est > zero(T)
            return max(ω_est, T(0.5) * ω, T(0.1))
        end
    end
    return ω
end

@inline function newton_step_decision(
        k::Int32, acc::Int32, norm_dx::T, norm_dx_prev::T, ω::T, μ::T, ā::T,
        h_a::T, sqrt_1m2ha::T, tol_conv::T, tol_loose::T, norm_dx0_cap::T,
        require_k2_loose::Bool, check_a5_ha::Bool, a5_ha::T, ::Type{T},
    )::Tuple{Int8, T, T} where {T}
    if k == Int32(1)
        if (acc > Int32(0) && T(0.125) * norm_dx * ω > h_a) || norm_dx > norm_dx0_cap
            return (NEWTON_ABORT, ω, ā)
        end
    else
        ω = newton_update_ω(k, norm_dx, norm_dx_prev, ω, T)
        θ = norm_dx_prev > eps(T) ? norm_dx / norm_dx_prev : zero(T)
        if θ > ā && norm_dx > tol_conv
            return (NEWTON_ABORT, ω, ā)
        end
    end
    loose_ok = (!require_k2_loose || k >= Int32(2)) &&
        ω * norm_dx * norm_dx < T(2) * μ * sqrt_1m2ha && norm_dx <= tol_loose &&
        (!check_a5_ha || ω * norm_dx <= a5_ha)
    if loose_ok || norm_dx <= tol_conv
        return (NEWTON_CONVERGED, ω, ā)
    end
    ā_next = k >= Int32(2) ? ā * ā : ā
    return (NEWTON_CONTINUE, ω, ā_next)
end

# Applies the solved update `buf.Δx` to `buf.x_hat`; a non-finite update aborts with a
# non-finite `norm_dx`, which callers treat as a singular Jacobian.
@inline function newton_update_lane!(
        buf, p::Int32, n::Int32, k::Int32, acc::Int32, ω::T, μ::T, ā::T,
        norm_dx0::T, norm_dx_prev::T, h_a::T, sqrt_1m2ha::T, tol_conv::T, tol_loose::T,
        norm_dx0_cap::T, require_k2_loose::Bool, check_a5_ha::Bool, a5_ha::T, ::Type{T},
    )::Tuple{Int8, T, T, T, T} where {T}
    norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, T)
    isfinite(norm_dx) || return (NEWTON_ABORT, ω, ā, norm_dx0, norm_dx)
    @inbounds for i in Int32(1):n
        buf.x_hat[p, i] = buf.x_hat[p, i] - buf.Δx[p, i]
    end
    if k == Int32(1)
        norm_dx0 = norm_dx
    end
    decision, ω, ā = newton_step_decision(
        k, acc, norm_dx, norm_dx_prev, ω, μ, ā, h_a, sqrt_1m2ha,
        tol_conv, tol_loose, norm_dx0_cap, require_k2_loose, check_a5_ha, a5_ha, T,
    )
    return (decision, ω, ā, norm_dx0, norm_dx)
end

# Shared full-Newton corrector (max 4 iterations) for standard, toric, and monodromy phases.
# Loads parameters once before the Newton loop since t_next / τ_next is constant across k = 1..4.
@inline function newton_correct_lane!(
        phase::Union{StandardPhase, ToricPhase, MonodromySegPhase},
        buf::PathBatchBuffers,
        p::Int32,
        item_idx::Int32,
        aux::Int32,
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
        check_a5_ha::Bool,
        a5_ha::T,
        ::Type{T},
    )::Tuple{Bool, Bool, T, T, T, Int32} where {T}
    n = H.n
    if phase isa StandardPhase
        prepare_step_params!(buf.tape, p, item_idx, t_next, H)
    elseif phase isa ToricPhase
        prepare_toric_step_params!(buf.tape, p, aux, t_next, H)
    else
        prepare_monodromy_seg_params!(buf.tape, p, aux, t_next, H)
    end

    converged = false
    singular_lu = false
    norm_dx0 = zero(T)
    norm_dx_prev = zero(T)
    norm_dx = zero(T)
    ā = a
    niters = Int32(0)

    @inbounds for k in Int32(1):Int32(4)
        niters = k
        if phase isa StandardPhase
            eval_homotopy_jac_soa!(
                buf.r, buf.J, buf.ht, buf.u_work, buf.J_work, buf.tape,
                buf.x_hat, t_next, p, item_idx, H, has_fused_ht(H),
            )
        elseif phase isa ToricPhase
            eval_toric_jac_soa!(buf.r, buf.J, buf.tape, buf.x_hat, p, H)
        else
            eval_param_homotopy_jac_common!(buf.r, buf.J, buf.tape, buf.x_hat, p, H)
        end
        if !lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
            singular_lu = true
            break
        end
        lu_backsub_soa!(buf.Δx, buf.J, buf.ipiv, buf.row_scale, buf.r, p, n, false)
        decision, ω, ā, norm_dx0, norm_dx = newton_update_lane!(
            buf, p, n, k, acc, ω, μ, ā, norm_dx0, norm_dx_prev, h_a, sqrt_1m2ha,
            tol_conv, tol_loose, norm_dx0_cap, require_k2_loose, check_a5_ha, a5_ha, T,
        )
        if !isfinite(norm_dx)
            singular_lu = true
            break
        elseif decision == NEWTON_CONVERGED
            converged = true
            break
        elseif decision == NEWTON_ABORT
            break
        end
        norm_dx_prev = norm_dx
    end
    return (converged, singular_lu, ω, norm_dx0, norm_dx, niters)
end

@inline function step_quality_abort(
        x_inf::T, ω::T, μ_next::T, extended_precision::Bool, a5_ha::T, ::Type{T},
    )::Bool where {T}
    !isfinite(x_inf) && return true
    if T === Float32 && (ω * μ_next > T(0.02) || ω > T(500.0))
        return true
    end
    if T === Float64 && extended_precision && ω * μ_next > a5_ha
        return true
    end
    return false
end

@inline function effective_min_dt(
        min_dt::T, t::T, eg_start::T, val_streak::Int32, ::Type{T},
    )::T where {T}
    return (T === Float64 && t <= eg_start && val_streak >= Int32(1)) ?
        min(min_dt, T(1.0e-11)) : min_dt
end

@inline function should_handoff_reject(
        singular_lu::Bool, dt::T, eff_min_dt::T, consec_rej::Int32, t::T, eg_start::T,
    )::Bool where {T}
    return singular_lu || dt < eff_min_dt || consec_rej >= Int32(3) ||
        (t <= eg_start && consec_rej >= Int32(2))
end

@inline function endpoint_polish_passes(
        res::Float64, cond_est::Float64, acc::Float64,
        max_residual::Float64, singular_accuracy::Float64,
        singular_cond::Float64, max_cond::Float64,
    )::Bool
    isfinite(res) && res <= max_residual || return false
    acc_cap = min(1.0e-10, singular_accuracy)
    cond_cap = min(max_cond, singular_cond)
    return isfinite(cond_est) && cond_est <= cond_cap && acc <= acc_cap
end

# Order-matched adaptive step-size controller: order 4 (sqrt∘sqrt) for two-point
# Hermite-Pade [2/1], order 2 (sqrt) for first-step Euler, bounded by pole trust region τ.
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
        # Never shrink an easy 1-iteration step due to a Pade pole estimate; only cap growth.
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
