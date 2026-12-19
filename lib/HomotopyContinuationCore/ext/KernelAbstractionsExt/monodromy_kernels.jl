# ------------------------------------------------------------------------------
# Fused 3-segment monodromy loop tracker and on-device spatial-hash deduplication
# ------------------------------------------------------------------------------

@inline function init_monodromy_seg_lane!(
        buf::PathBatchBuffers,
        p::Int32,
        seg::Int32,
        H::DeviceMonodromyLoop{T},
        params::DeviceTrackerParams{T},
        reset_counts::Bool,
    )::Bool where {T}
    n = H.n
    reset_counts && zero_dual_vars!(buf.tape_d, p, H.target_eval)
    update_weights_soa!(buf.w, buf.x, p, n, T)
    prepare_monodromy_seg_params!(buf.tape, p, seg, one(T), H)
    eval_param_homotopy_jac_common!(buf.r, buf.J, buf.tape, buf.x, p, H)
    ok = lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, T)
    reset_lane_tracking_fields!(
        buf, p, one(T), params.max_initial_step_size, one(T), eps(T), reset_counts,
    )
    @inbounds if ok
        eval_monodromy_seg_ht_soa!(
            buf.ht, buf.tape_res, buf.tape_d, buf.x, one(T), p, seg, H,
        )
        lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
        return isfinite(weighted_norm_soa(buf.dx, buf.w, p, n, T))
    end
    return false
end

@kernel function gpu_monodromy_fused_init_kernel!(
        seg_dev,
        buf::PathBatchBuffers,
        @Const(H::DeviceMonodromyLoop{T}),
        params::DeviceTrackerParams{T},
    ) where {T}
    p = Int32(@index(Global))
    @inbounds seg_dev[p] = Int32(1)
    ok = init_monodromy_seg_lane!(buf, p, Int32(1), H, params, true)
    @inbounds buf.status[p] = ok ? ST_TRACKING : ST_RETRY_CPU
end

@inline function polish_monodromy_base_f64!(
        buf::PathBatchBuffers,
        p::Int32,
        H::DeviceMonodromyLoop{Float64},
        params::DeviceTrackerParams{Float64},
    )::Int32
    n = H.n
    update_weights_soa!(buf.w, buf.x, p, n, Float64)
    prepare_monodromy_seg_params!(buf.tape, p, Int32(3), 0.0, H)
    acc = Inf
    ok_newton = false
    @inbounds for _ in Int32(1):Int32(6)
        eval_param_homotopy_jac_common!(buf.r, buf.J, buf.tape, buf.x, p, H)
        if !lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, Float64)
            ok_newton = false
            break
        end
        lu_backsub_soa!(buf.Δx, buf.J, buf.ipiv, buf.row_scale, buf.r, p, n, false)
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
    end
    @inbounds if ok_newton
        eval_param_homotopy_jac_common!(buf.r, buf.J, buf.tape, buf.x, p, H)
        j_inf = record_scaled_jac_rows_soa!(buf.ht, buf.J, buf.w, p, n, Float64)
        res = max_relative_residual_from_rows_soa(buf.r, buf.ht, p, n)
        if isfinite(res) && res <= params.max_residual &&
                lu_factorize_soa!(buf.J, buf.ipiv, buf.row_scale, p, n, Float64)
            cond_est = estimate_scaled_cond_soa!(
                buf.ht, buf.Δx, j_inf, buf.J, buf.ipiv, buf.row_scale, buf.w, p, n, Float64,
            )
            if endpoint_polish_passes(
                    res, cond_est, acc, params.max_residual,
                    params.singular_accuracy, params.singular_cond, 1.0e6,
                )
                buf.μ[p] = max(acc, eps(Float64))
                buf.residual[p] = res
                buf.cond_est[p] = cond_est
                return ST_CONVERGED
            end
        end
    end
    return ST_RETRY_CPU
end

# Fused single-kernel 3-segment monodromy loop tracker: each lane transitions directly
# from segment 1 (p0->p1) -> segment 2 (p1->p2) -> segment 3 (p2->p0) -> inline FP64
# endpoint polish without inter-segment host sync barriers or straggler stalls.
@kernel function gpu_monodromy_fused_chunk_kernel!(
        @Const(active_ids),
        seg_dev,
        buf::PathBatchBuffers,
        @Const(H::DeviceMonodromyLoop{T}),
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
    ) where {T}
    aid = Int32(@index(Global))
    @inbounds p = active_ids[aid]
    @inbounds st = buf.status[p]
    st == ST_TRACKING || return nothing

    n = H.n
    @inbounds seg = seg_dev[p]
    t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev = load_lane_scalars(buf, p)

    a = params.a
    h_a = params.h_a
    sqrt_1m2ha = params.sqrt_1m2ha
    h_a_step = params.h_a_step
    β_ω = params.β_ω
    max_dt = params.max_step_size
    min_dt = T === Float64 ? min(params.min_step_size, T(1.0e-10)) : min(params.min_step_size, T(1.0e-5))
    max_steps = params.max_steps * Int32(3)
    a5_ha = a * a * a * a * a * h_a
    tol_conv = T === Float64 ? T(1.0e-10) : T(1.0e-4)
    tol_loose = T === Float64 ? T(1.0e-7) : T(3.0e-4)

    done_chunk = Int32(0)
    @inbounds while st == ST_TRACKING && done_chunk < chunk_steps && (acc + rej) < max_steps
        done_chunk += Int32(1)
        step_dt, t_next = plan_continuation_step(t, dt, zero(T))
        used_order4 = has_prev
        τ_pole = hermite_pade_predict_soa!(
            buf, p, n, has_prev, t, t_prev, -step_dt, T === Float64, T,
        )
        update_weights_soa!(buf.w, buf.x_hat, p, n, T)

        converged, singular_lu, ω, norm_dx0, norm_dx, niters = newton_correct_lane!(
            MonodromySegPhase(), buf, p, Int32(0), seg, t_next, H,
            a, h_a, sqrt_1m2ha, ω, μ, acc, tol_conv, tol_loose, T(0.25),
            false, T === Float64, a5_ha, T,
        )

        if converged
            x_inf = inf_norm_soa(buf.x_hat, p, n, T)
            μ_next = max(norm_dx, eps(T))
            if !isfinite(x_inf) || (T === Float32 && (ω * μ_next > T(0.02) || ω > T(500.0)))
                st = (T === Float32 && seg == Int32(3)) ? ST_HANDOFF : ST_RETRY_CPU
                break
            end
            if T === Float64 && ω * μ_next > T(0.02)
                st = ST_RETRY_CPU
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

            if t <= zero(T)
                if seg < Int32(3)
                    seg += Int32(1)
                    if init_monodromy_seg_lane!(buf, p, seg, H, params, false)
                        t = one(T)
                        t_prev = one(T)
                        dt = params.max_initial_step_size
                        ω = one(T)
                        μ = eps(T)
                        consec_rej = Int32(0)
                        has_prev = false
                    else
                        st = ST_RETRY_CPU
                        break
                    end
                elseif T === Float64
                    st = polish_monodromy_base_f64!(buf, p, H, params)
                    μ = buf.μ[p]
                    break
                else
                    st = ST_NEEDS_POLISH
                    break
                end
            else
                eval_monodromy_seg_ht_soa!(
                    buf.ht, buf.tape_res, buf.tape_d, buf.x, t, p, seg, H,
                )
                lu_backsub_soa!(buf.dx, buf.J, buf.ipiv, buf.row_scale, buf.ht, p, n, true)
                dt = compute_next_dt(
                    step_dt, norm_dx0, ω, h_a_step, β_ω, min_dt, max_dt,
                    prev_failed, used_order4, niters, T(4.0), zero(T), zero(T), τ_pole, T,
                )
            end
        else
            rej += Int32(1)
            consec_rej += Int32(1)
            dt = step_dt * T(0.5)
            # Monodromy loops scale parameters up to 1000x; allow up to 12 halvings
            # before escalating so smooth near-branch-point passes stay on device.
            if singular_lu || dt < min_dt || consec_rej >= Int32(12)
                st = (T === Float32 && seg == Int32(3)) ? ST_HANDOFF : ST_RETRY_CPU
                break
            end
        end
    end

    if st == ST_TRACKING && (acc + rej) >= max_steps
        st = ST_RETRY_CPU
    end

    @inbounds seg_dev[p] = seg
    store_lane_scalars!(buf, p, t, t_prev, dt, ω, μ, acc, rej, consec_rej, has_prev, st)
end

# Portable two-pass spatial-hash deduplication across a monodromy wave.
# Pass 1 claims hash buckets (benign 32-bit race: one valid converged lane wins each
# bucket). Pass 2 checks exact relative Euclidean distance <= 1e-10 against the bucket
# owner so hash collisions never produce false duplicates.
@inline function splitmix64(x::UInt64)::UInt64
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

@inline function spatial_hash_lane(x, p::Int32, n::Int32)::UInt64
    h = 0x243f6a8885a308d3
    @inbounds for i in Int32(1):n
        v = x[p, i]
        re = Float64(real(v))
        im = Float64(imag(v))
        qre = unsafe_trunc(Int64, round(clamp(re, -1.0e11, 1.0e11) * 1.0e5))
        qim = unsafe_trunc(Int64, round(clamp(im, -1.0e11, 1.0e11) * 1.0e5))
        h = splitmix64(h ⊻ reinterpret(UInt64, qre))
        h = splitmix64(h ⊻ reinterpret(UInt64, qim))
    end
    return h
end

@kernel function gpu_monodromy_hash_claim_kernel!(
        table,
        dup_of,
        @Const(x),
        @Const(status),
        n::Int32,
        mask::UInt64,
    )
    p = Int32(@index(Global))
    @inbounds begin
        dup_of[p] = Int32(0)
        status[p] == ST_CONVERGED || return nothing
        b = Int32(spatial_hash_lane(x, p, n) & mask) + Int32(1)
        table[b] = p
    end
end

@kernel function gpu_monodromy_hash_dedup_kernel!(
        dup_of,
        @Const(table),
        @Const(x),
        @Const(status),
        n::Int32,
        N::Int32,
        mask::UInt64,
    )
    p = Int32(@index(Global))
    @inbounds begin
        status[p] == ST_CONVERGED || return nothing
        b = Int32(spatial_hash_lane(x, p, n) & mask) + Int32(1)
        owner = table[b]
        if owner >= Int32(1) && owner <= N && owner != p && status[owner] == ST_CONVERGED
            d2 = 0.0
            n2 = 0.0
            for i in Int32(1):n
                xo = x[owner, i]
                diff = x[p, i] - xo
                d2 += Float64(abs2(diff))
                n2 += Float64(abs2(xo))
            end
            if isfinite(d2) && d2 <= 1.0e-20 * max(1.0, n2)
                dup_of[p] = owner
            end
        end
    end
end
