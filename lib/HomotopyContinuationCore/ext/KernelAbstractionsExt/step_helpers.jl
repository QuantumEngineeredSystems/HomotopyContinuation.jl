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
        buf.val_prev[p] = 0.0
        buf.val_x0[p] = 0.0
        buf.val_coord[p] = Int32(0)
        buf.val_streak[p] = Int32(0)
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

@inline newton_ω_floor(::Type{Float64}) = eps(Float64)
# A Float32 correction carries a relative error of order κ eps(Float32); below this size it
# masks the quadratic term of the curvature estimate for κ up to about 1e4.
@inline newton_ω_floor(::Type{Float32}) = 2.0f-3

const GPU_NEWTON_MAX_ITERS = Int32(4)

struct NewtonLane{T}
    ω::T
    θ::T
    ā::T
    norm_dx_prev::T
    norm_dx0::T
    norm_contracted::T
    k_contracted::Int32
    verifying::Bool
end

@inline NewtonLane(ω::T, a::T) where {T} =
    NewtonLane{T}(ω, zero(T), a, zero(T), zero(T), zero(T), Int32(0), false)

# Drives `HCN.classify_newton_iterate` and, after a contraction, `HCN.verify_newton` on the next
# correction, which is computed with a Jacobian evaluated at the contracted iterate.
@inline function advance_newton(
        s::NewtonLane{T}, k::Int32, norm_dx::T, μ::T, h_a::T, sqrt_1m2ha::T,
        first_correction::Bool, ω_floor::T,
    )::Tuple{Int8, NewtonLane{T}} where {T}
    if s.verifying
        verified, ω = HCN.verify_newton(s.k_contracted, s.norm_contracted, norm_dx, s.ω)
        s_next = NewtonLane{T}(
            ω, s.θ, s.ā, s.norm_dx_prev, s.norm_dx0, s.norm_contracted, s.k_contracted, true,
        )
        return (verified ? NEWTON_CONVERGED : NEWTON_ABORT, s_next)
    end
    k0 = k - Int32(1)
    norm_dx0 = k0 == Int32(0) ? norm_dx : s.norm_dx0
    verdict, ω, θ, ā = HCN.classify_newton_iterate(
        k0, norm_dx, s.norm_dx_prev, s.ω, s.ā, μ, h_a, sqrt_1m2ha, first_correction, ω_floor,
    )
    contracted = verdict == HCN.NewtonIterate.CONTRACTED
    s_next = NewtonLane{T}(
        ω, θ, ā, norm_dx, norm_dx0, contracted ? norm_dx : zero(T),
        contracted ? k0 : Int32(0), contracted,
    )
    stop = verdict == HCN.NewtonIterate.DIVERGING ||
        (verdict == HCN.NewtonIterate.CONTINUE && k >= GPU_NEWTON_MAX_ITERS)
    return (stop ? NEWTON_ABORT : NEWTON_CONTINUE, s_next)
end

# Applies the solved update `buf.Δx` to `buf.x_hat`; a non-finite update aborts with a
# non-finite `norm_dx`, which callers treat as a singular Jacobian.
@inline function newton_update_lane!(
        buf, p::Int32, n::Int32, k::Int32, newton::NewtonLane{T}, μ::T, h_a::T,
        sqrt_1m2ha::T, first_correction::Bool, ω_floor::T,
    )::Tuple{Int8, NewtonLane{T}, T} where {T}
    norm_dx = weighted_norm_soa(buf.Δx, buf.w, p, n, T)
    isfinite(norm_dx) || return (NEWTON_ABORT, newton, norm_dx)
    @inbounds for i in Int32(1):n
        buf.x_hat[p, i] = buf.x_hat[p, i] - buf.Δx[p, i]
    end
    decision, newton = advance_newton(
        newton, k, norm_dx, μ, h_a, sqrt_1m2ha, first_correction, ω_floor,
    )
    return (decision, newton, norm_dx)
end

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
        first_correction::Bool,
        ::Type{T},
    )::Tuple{Bool, Bool, NewtonLane{T}, T, Int32} where {T}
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
    norm_dx = zero(T)
    lane = NewtonLane(ω, a)
    ω_floor = newton_ω_floor(T)
    niters = Int32(0)

    @inbounds for k in Int32(1):(GPU_NEWTON_MAX_ITERS + Int32(1))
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
        decision, lane, norm_dx = newton_update_lane!(
            buf, p, n, k, lane, μ, h_a, sqrt_1m2ha, first_correction, ω_floor,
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
    end
    return (converged, singular_lu, lane, norm_dx, niters)
end

# `Tc` is the precision of the Newton correction, `T` that of the path state.
@inline function step_quality_abort(
        x_inf::T, ω::T, μ_next::T, extended_precision::Bool, a5_ha::T, ::Type{Tc},
    )::Bool where {T, Tc}
    !isfinite(x_inf) && return true
    if Tc === Float32 &&
            ((T === Float32 && x_inf > T(1.0e4)) || ω * μ_next > T(0.02) || ω > T(500.0))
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
        res::T, cond_est::T, acc::T, max_residual::T, singular_accuracy::T,
        singular_cond::T, max_cond::T,
    )::Bool where {T <: AbstractFloat}
    isfinite(res) && res <= max_residual || return false
    acc_cap = min(T(1.0e-10), singular_accuracy)
    cond_cap = min(max_cond, singular_cond)
    return isfinite(cond_est) && cond_est <= cond_cap && acc <= acc_cap
end

# The local error coefficient comes from the first Newton correction of the step, which
# measures the predictor error: order 4 for the two-point Hermite-Pade predictor and order 2
# for the first-step Euler predictor.
@inline function accepted_dt(
        params::DeviceTrackerParams{T}, lane::NewtonLane{T}, ω::T, ω_prev::T, step_dt::T,
        dist_to_target::T, used_order4::Bool, τ_pole::T, min_dt::T, max_dt::T,
    )::T where {T}
    s2 = step_dt * step_dt
    e = lane.norm_dx0 / (used_order4 ? s2 * s2 : s2)
    τ_step = HCN.trust_region_step(
        τ_pole, dist_to_target, params.β_τ, params.strict_β_τ, max_dt,
    )
    dt = HCN.accepted_step_size(
        ω, ω_prev, e, used_order4 ? Int32(4) : Int32(2), τ_step, step_dt, params.h_a_step,
        params.β_ω,
    )
    return max(dt, min_dt)
end

@inline function rejected_dt(
        params::DeviceTrackerParams{T}, lane::NewtonLane{T}, step_dt::T, niters::Int32,
        singular_lu::Bool, used_order4::Bool,
    )::T where {T}
    return HCN.rejected_step_size(
        step_dt, lane.θ, niters, singular_lu, used_order4 ? Int32(4) : Int32(2),
        params.a, params.β_a,
    )
end

# Power-series valuation detector for diverging paths in the endgame (Float64 only).
# Tracks `ν_i = t * Re(conj(x_i) * dx_i) / |x_i|^2` across consecutive endgame steps and
# declares `AT_INFINITY` only after 4 stabilized negative-valuation steps with >= 20x
# coordinate growth past `1e4` at `t < 1e-3`, matching CPU `check_at_infinity!`.
@inline function check_valuation_at_infinity_soa!(
        buf::Union{PathBatchBuffers, MixedBatchBuffers}, p::Int32, n::Int32, t::Float64,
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
