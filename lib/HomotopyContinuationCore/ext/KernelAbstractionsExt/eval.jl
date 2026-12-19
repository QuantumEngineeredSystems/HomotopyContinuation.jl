@inline function gpu_pow_int(x::Complex{T}, p::Int32)::Complex{T} where {T}
    p == Int32(0) && return one(Complex{T})
    p == Int32(1) && return x
    p == Int32(2) && return x * x
    p == Int32(3) && return (x * x) * x
    if p == Int32(4)
        x2 = x * x
        return x2 * x2
    end
    neg = p < Int32(0)
    n = neg ? -p : p
    res = one(Complex{T})
    base = x
    while n > Int32(0)
        if (n & Int32(1)) != Int32(0)
            res *= base
        end
        n >>= 1
        if n > Int32(0)
            base *= base
        end
    end
    return neg ? op_inv(res) : res
end

@inline function zero_dual_vars!(tape_d, p::Int32, slp::DeviceSLP{T}) where {T}
    z = zero(Complex{T})
    voff = slp.var_offset
    @inbounds for i in Int32(1):slp.n
        tape_d[p, voff + i] = z
    end
    return nothing
end

@inline preload_homotopy_tapes!(
    tape, tape_res, tape_d, p::Int32, ::DeviceTotalDegreeHomotopy,
) = nothing

@inline preload_homotopy_tapes!(
    tape, tape_res, tape_d, p::Int32, ::DeviceStartTargetHomotopy,
) = nothing

@inline preload_homotopy_tapes!(
    tape, tape_res, tape_d, p::Int32, ::DeviceExtrinsicSubspaceHomotopy,
) = nothing

@inline preload_homotopy_tapes!(
    tape, tape_res, tape_d, p::Int32, ::DeviceIntrinsicSubspaceHomotopy,
) = nothing

@inline function preload_homotopy_tapes!(
        tape, tape_res, tape_d, p::Int32, H::AbstractDeviceHomotopy,
    )
    zero_dual_vars!(tape_d, p, H.target_eval)
    return nothing
end

@inline function load_slp_vars!(tape, x_in, p::Int32, slp::DeviceSLP)
    voff = slp.var_offset
    @inbounds for i in Int32(1):slp.n
        tape[p, voff + i] = x_in[p, i]
    end
    return nothing
end

@inline function load_params_linear!(
        tape, p::Int32, slp::DeviceSLP{T}, start_p, target_p, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = t * start_p[i] + t1 * target_p[i]
    end
    return nothing
end

@inline function load_params_linear_dual!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T}, start_p, target_p, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        sp = start_p[i]
        tp = target_p[i]
        tape_v[p, poff + i] = t * sp + t1 * tp
        tape_d[p, poff + i] = sp - tp
    end
    return nothing
end

@inline function load_params_sweep!(
        tape, p::Int32, slp::DeviceSLP{T}, start_p, target_ps, col::Int32, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = t * start_p[i] + t1 * target_ps[i, col]
    end
    return nothing
end

@inline function load_params_sweep_dual!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T}, start_p, target_ps, col::Int32, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        sp = start_p[i]
        tp = target_ps[i, col]
        tape_v[p, poff + i] = t * sp + t1 * tp
        tape_d[p, poff + i] = sp - tp
    end
    return nothing
end

# Coalesced SoA batch parameter loads: start_ps/target_ps have shape (N, np).
@inline function load_params_batch!(
        tape, p::Int32, slp::DeviceSLP{T}, start_ps, target_ps, row::Int32, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = t * start_ps[row, i] + t1 * target_ps[row, i]
    end
    return nothing
end

@inline function load_params_batch_dual!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T}, start_ps, target_ps, row::Int32, t::TC,
    ) where {T, TC <: Union{T, Complex{T}}}
    t1 = one(TC) - t
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        sp = start_ps[row, i]
        tp = target_ps[row, i]
        tape_v[p, poff + i] = t * sp + t1 * tp
        tape_d[p, poff + i] = sp - tp
    end
    return nothing
end

# Log-time toric parameters: p_j(τ) = start_p[j] * exp(-w_{j, cell} * τ), τ ∈ [τ0, 0].
@inline function load_params_toric_log!(
        tape, p::Int32, slp::DeviceSLP{T}, start_p, weights, cell::Int32, τ::T,
    ) where {T}
    poff = slp.param_offset
    τ_pos = τ > zero(T)
    @inbounds for i in Int32(1):slp.np
        w = weights[i, cell]
        c = start_p[i]
        if w == zero(T) || !τ_pos
            tape[p, poff + i] = c
        else
            tape[p, poff + i] = c * exp(-w * τ)
        end
    end
    return nothing
end

@inline function load_params_toric_log_dual!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T}, start_p, weights, cell::Int32, τ::T,
    ) where {T}
    poff = slp.param_offset
    z = zero(Complex{T})
    τ_pos = τ > zero(T)
    @inbounds for i in Int32(1):slp.np
        w = weights[i, cell]
        c = start_p[i]
        if w == zero(T)
            tape_v[p, poff + i] = c
            tape_d[p, poff + i] = z
        elseif !τ_pos
            tape_v[p, poff + i] = c
            tape_d[p, poff + i] = -(w * c)
        else
            ew = exp(-w * τ)
            val = c * ew
            tape_v[p, poff + i] = val
            tape_d[p, poff + i] = -(w * val)
        end
    end
    return nothing
end

@inline function run_slp_tape!(tape, p::Int32, slp::DeviceSLP{T, AlgebraicOps}) where {T}
    execute_runs_alg_soa!(tape, slp.constants, p, slp.args, slp.runs, slp.n_runs)
    return nothing
end

@inline function run_slp_tape!(tape, p::Int32, slp::DeviceSLP{T, AllOps}) where {T}
    execute_runs_soa!(tape, slp.constants, p, slp.args, slp.runs, slp.n_runs)
    return nothing
end

@inline function run_slp_dual_tape!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T, AlgebraicOps},
    ) where {T}
    execute_runs_alg_dual_soa!(
        tape_v, tape_d, slp.constants, p, slp.args, slp.runs, slp.n_runs,
    )
    return nothing
end

@inline function run_slp_dual_tape!(
        tape_v, tape_d, p::Int32, slp::DeviceSLP{T, AllOps},
    ) where {T}
    execute_runs_dual_soa!(
        tape_v, tape_d, slp.constants, p, slp.args, slp.runs, slp.n_runs,
    )
    return nothing
end

@inline function extract_slp_u!(u_out, tape, p::Int32, slp::DeviceSLP{T}) where {T}
    @inbounds begin
        if !slp.all_u_assigned
            for i in Int32(1):slp.m
                u_out[p, i] = zero(Complex{T})
            end
        end
        for idx in Int32(1):slp.n_u
            s = slp.u_slots[idx]
            u_out[p, slp.u_rows[idx]] = s < Int32(0) ? slp.constants[-s] : tape[p, s]
        end
    end
    return nothing
end

@inline function extract_slp_u_dual!(ht_out, tape_d, p::Int32, slp::DeviceSLP{T}) where {T}
    @inbounds begin
        if !slp.all_u_assigned
            for i in Int32(1):slp.m
                ht_out[p, i] = zero(Complex{T})
            end
        end
        for idx in Int32(1):slp.n_u
            s = slp.u_slots[idx]
            ht_out[p, slp.u_rows[idx]] = s < Int32(0) ? zero(Complex{T}) : tape_d[p, s]
        end
    end
    return nothing
end

@inline function extract_slp_J!(J_out, tape, p::Int32, slp::DeviceSLP{T}) where {T}
    @inbounds begin
        if !slp.all_U_assigned
            for j in Int32(1):slp.n, i in Int32(1):slp.m
                J_out[p, i, j] = zero(Complex{T})
            end
        end
        for idx in Int32(1):slp.n_U
            a = slp.U_assignments[idx]
            s = a.slot
            J_out[p, a.row, a.col] = s < Int32(0) ? slp.constants[-s] : tape[p, s]
        end
    end
    return nothing
end

@inline function append_linear_rows_soa!(
        u_out, J_out, x_in, p::Int32, rows::DeviceLinearRows{T},
        row_offset::Int32, n::Int32, write_jac::Bool,
    ) where {T}
    nrows = rows.nrows
    nrows == Int32(0) && return nothing
    @inbounds for r in Int32(1):nrows
        row = row_offset + r
        if write_jac
            for j in Int32(1):n
                J_out[p, row, j] = zero(Complex{T})
            end
        end
        acc = -rows.rhs[r]
        lo = rows.offsets[r]
        hi = rows.offsets[r + Int32(1)] - Int32(1)
        for idx in lo:hi
            v = rows.vars[idx]
            c = rows.coeffs[idx]
            acc += c * x_in[p, v]
            if write_jac
                J_out[p, row, v] = c
            end
        end
        u_out[p, row] = acc
    end
    return nothing
end

@inline function append_linear_rows_res_soa!(
        u_out, x_in, p::Int32, rows::DeviceLinearRows{T}, row_offset::Int32,
    ) where {T}
    nrows = rows.nrows
    nrows == Int32(0) && return nothing
    @inbounds for r in Int32(1):nrows
        row = row_offset + r
        acc = -rows.rhs[r]
        lo = rows.offsets[r]
        hi = rows.offsets[r + Int32(1)] - Int32(1)
        for idx in lo:hi
            acc += rows.coeffs[idx] * x_in[p, rows.vars[idx]]
        end
        u_out[p, row] = acc
    end
    return nothing
end

@inline function fold_randomized_soa!(
        r_out, J_out, u_full, J_full, A, perm, p::Int32, n::Int32, m_full::Int32,
    )
    extra = m_full - n
    @inbounds begin
        for i in Int32(1):n
            acc = u_full[p, perm[i]]
            for q in Int32(1):extra
                acc += A[i, q] * u_full[p, perm[n + q]]
            end
            r_out[p, i] = acc
        end
        for j in Int32(1):n, i in Int32(1):n
            acc = J_full[p, perm[i], j]
            for q in Int32(1):extra
                acc += A[i, q] * J_full[p, perm[n + q], j]
            end
            J_out[p, i, j] = acc
        end
    end
    return nothing
end

@inline function fold_randomized_res_soa!(
        r_out, u_full, A, perm, p::Int32, n::Int32, m_full::Int32,
    )
    extra = m_full - n
    @inbounds for i in Int32(1):n
        acc = u_full[p, perm[i]]
        for q in Int32(1):extra
            acc += A[i, q] * u_full[p, perm[n + q]]
        end
        r_out[p, i] = acc
    end
    return nothing
end

@inline function eval_target_jac_into!(
        r_dst, J_dst, u_work, J_work, tape, x_in, p::Int32,
        H::Union{DeviceTotalDegreeHomotopy{T}, DeviceStartTargetHomotopy{T}},
    ) where {T}
    slp = H.target_jac
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    if H.has_rand
        extract_slp_u!(u_work, tape, p, slp)
        extract_slp_J!(J_work, tape, p, slp)
        append_linear_rows_soa!(u_work, J_work, x_in, p, H.target_rows, slp.m, H.n, true)
        fold_randomized_soa!(r_dst, J_dst, u_work, J_work, H.rand_A, H.rand_perm, p, H.n, H.m_target_full)
    else
        extract_slp_u!(r_dst, tape, p, slp)
        extract_slp_J!(J_dst, tape, p, slp)
        append_linear_rows_soa!(r_dst, J_dst, x_in, p, H.target_rows, slp.m, H.n, true)
    end
    return nothing
end

# Load time-dependent parameters into `tape` once per continuation step (outside the
# Newton loop, since `t` or `τ` is constant across all Newton iterations of a step).
@inline prepare_step_params!(
    tape, p::Int32, item_idx::Int32, t::TC, ::DeviceTotalDegreeHomotopy{T},
) where {T, TC <: Union{T, Complex{T}}} = nothing

@inline prepare_step_params!(
    tape, p::Int32, item_idx::Int32, t::TC, ::DeviceStartTargetHomotopy{T},
) where {T, TC <: Union{T, Complex{T}}} = nothing

@inline prepare_step_params!(
    tape, p::Int32, item_idx::Int32, t::TC, ::DeviceExtrinsicSubspaceHomotopy{T},
) where {T, TC <: Union{T, Complex{T}}} = nothing

@inline prepare_step_params!(
    tape, p::Int32, item_idx::Int32, t::TC, ::DeviceIntrinsicSubspaceHomotopy{T},
) where {T, TC <: Union{T, Complex{T}}} = nothing

@inline function prepare_step_params!(
        tape, p::Int32, item_idx::Int32, t::TC, H::DeviceParameterHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_linear!(tape, p, H.target_jac, H.start_p, H.target_p, t)
    return nothing
end

@inline function prepare_step_params!(
        tape, p::Int32, item_idx::Int32, t::TC, H::DeviceParameterSweepHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    col = cld(item_idx, H.n_starts) - H.first_target + Int32(1)
    load_params_sweep!(tape, p, H.target_jac, H.start_p, H.target_ps, col, t)
    return nothing
end

@inline function prepare_step_params!(
        tape, p::Int32, item_idx::Int32, t::TC, H::DevicePolyhedralHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_linear!(tape, p, H.target_jac, H.start_p, H.target_p, t)
    return nothing
end

@inline function prepare_step_params!(
        tape, p::Int32, item_idx::Int32, t::TC, H::DeviceMonodromyHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_batch!(tape, p, H.target_jac, H.start_ps, H.target_ps, item_idx, t)
    return nothing
end

@inline function prepare_toric_step_params!(
        tape, p::Int32, cell::Int32, τ::T, H::DevicePolyhedralHomotopy{T},
    ) where {T}
    load_params_toric_log!(tape, p, H.target_jac, H.start_p, H.poly_w, cell, τ)
    return nothing
end

@inline function load_homotopy_params_dual!(
        tape_v, tape_d, p::Int32, item_idx::Int32, t::TC, H::DeviceParameterHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_linear_dual!(tape_v, tape_d, p, H.target_eval, H.start_p, H.target_p, t)
    return nothing
end

@inline function load_homotopy_params_dual!(
        tape_v, tape_d, p::Int32, item_idx::Int32, t::TC, H::DeviceParameterSweepHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    col = cld(item_idx, H.n_starts) - H.first_target + Int32(1)
    load_params_sweep_dual!(tape_v, tape_d, p, H.target_eval, H.start_p, H.target_ps, col, t)
    return nothing
end

@inline function load_homotopy_params_dual!(
        tape_v, tape_d, p::Int32, item_idx::Int32, t::TC, H::DevicePolyhedralHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_linear_dual!(tape_v, tape_d, p, H.target_eval, H.start_p, H.target_p, t)
    return nothing
end

@inline function load_homotopy_params_dual!(
        tape_v, tape_d, p::Int32, item_idx::Int32, t::TC, H::DeviceMonodromyHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    load_params_batch_dual!(tape_v, tape_d, p, H.target_eval, H.start_ps, H.target_ps, item_idx, t)
    return nothing
end

# Residual + Jacobian at (x_in, t) assuming `prepare_step_params!` was already called for `t`.
@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DeviceTotalDegreeHomotopy{T}, compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    n = H.n
    @inbounds begin
        eval_target_jac_into!(r_out, J_out, u_work, J_work, tape, x_in, p, H)
        t1 = one(TC) - t
        γt = H.γ * t
        for j in Int32(1):n, i in Int32(1):n
            J_out[p, i, j] = t1 * J_out[p, i, j]
        end
        for i in Int32(1):n
            xi = x_in[p, i]
            di = H.td_degrees[i]
            si = H.td_scales[i]
            xp_m1 = gpu_pow_int(xi, di - Int32(1))
            gi = si * (xp_m1 * xi - one(Complex{T}))
            fi = r_out[p, i]
            r_out[p, i] = γt * gi + t1 * fi
            if compute_ht
                ht_out[p, i] = H.γ * gi - fi
            end
            J_out[p, i, i] = J_out[p, i, i] + γt * (si * T(di) * xp_m1)
        end
    end
    return nothing
end

@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DeviceStartTargetHomotopy{T}, compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    n = H.n
    @inbounds begin
        eval_target_jac_into!(r_out, J_out, u_work, J_work, tape, x_in, p, H)
        sslp = H.start_jac
        load_slp_vars!(tape, x_in, p, sslp)
        run_slp_tape!(tape, p, sslp)
        extract_slp_u!(u_work, tape, p, sslp)
        extract_slp_J!(J_work, tape, p, sslp)
        m_hom = sslp.m
        t1 = one(TC) - t
        γt = H.γ * t
        for i in Int32(1):m_hom
            gi = u_work[p, i]
            fi = r_out[p, i]
            r_out[p, i] = γt * gi + t1 * fi
            if compute_ht
                ht_out[p, i] = H.γ * gi - fi
            end
        end
        for j in Int32(1):n, i in Int32(1):m_hom
            J_out[p, i, j] = γt * J_work[p, i, j] + t1 * J_out[p, i, j]
        end
        append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, m_hom, n, true)
        if compute_ht
            for i in (m_hom + Int32(1)):n
                ht_out[p, i] = zero(Complex{T})
            end
        end
    end
    return nothing
end

@inline function eval_param_homotopy_jac_common!(
        r_out, J_out, tape, x_in, p::Int32, H,
    )
    slp = H.target_jac
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    extract_slp_J!(J_out, tape, p, slp)
    append_linear_rows_soa!(r_out, J_out, x_in, p, H.target_rows, slp.m, H.n, true)
    m_hom = slp.m + H.target_rows.nrows
    append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, m_hom, H.n, true)
    return nothing
end

@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32,
        H::Union{
            DeviceParameterHomotopy{T},
            DeviceParameterSweepHomotopy{T},
            DeviceMonodromyHomotopy{T},
        },
        compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    eval_param_homotopy_jac_common!(r_out, J_out, tape, x_in, p, H)
    return nothing
end

@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DevicePolyhedralHomotopy{T}, compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    slp = H.target_jac
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    extract_slp_J!(J_out, tape, p, slp)
    return nothing
end

@inline gpu_sincos(x::T) where {T <: AbstractFloat} = sincos(x)
@inline function gpu_sincos(z::Complex{T}) where {T <: AbstractFloat}
    a, b = reim(z)
    sa, ca = sincos(a)
    sh = sinh(b)
    ch = cosh(b)
    return (Complex{T}(sa * ch, ca * sh), Complex{T}(ca * ch, -sa * sh))
end

@inline function append_linear_rows_from_tape_soa!(
        u_out, J_out, tape, voff::Int32, p::Int32, rows::DeviceLinearRows{T},
        row_offset::Int32, n_amb::Int32, write_jac::Bool,
    ) where {T}
    nrows = rows.nrows
    nrows == Int32(0) && return nothing
    @inbounds for r in Int32(1):nrows
        row = row_offset + r
        if write_jac
            for j in Int32(1):n_amb
                J_out[p, row, j] = zero(Complex{T})
            end
        end
        acc = -rows.rhs[r]
        lo = rows.offsets[r]
        hi = rows.offsets[r + Int32(1)] - Int32(1)
        for idx in lo:hi
            v = rows.vars[idx]
            c = rows.coeffs[idx]
            acc += c * tape[p, voff + v]
            if write_jac
                J_out[p, row, v] = c
            end
        end
        u_out[p, row] = acc
    end
    return nothing
end

@inline function load_intrinsic_x!(
        tape, x_in, t::TC, p::Int32, slp::DeviceSLP{T},
        H::DeviceIntrinsicSubspaceHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    voff = slp.var_offset
    n_amb = H.n_amb
    d = H.n
    @inbounds begin
        for i in Int32(1):n_amb
            tape[p, voff + i] = H.b0[i] + t * H.a_minus_b[i]
        end
        for j in Int32(1):d
            s, c = gpu_sincos(t * H.Θ[j])
            uj = x_in[p, j]
            for i in Int32(1):n_amb
                tape[p, voff + i] += (H.Q_cos[i, j] * c + H.Q[i, j] * s) * uj
            end
        end
    end
    return nothing
end

@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DeviceExtrinsicSubspaceHomotopy{T}, compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    slp = H.target_jac
    n = H.n
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    extract_slp_J!(J_out, tape, p, slp)
    append_linear_rows_soa!(r_out, J_out, x_in, p, H.target_rows, slp.m, n, true)
    row0 = slp.m + H.target_rows.nrows
    @inbounds begin
        if compute_ht
            for i in Int32(1):row0
                ht_out[p, i] = zero(Complex{T})
            end
        end
        for j in Int32(1):H.k
            row = row0 + j
            θ = H.Θ[j]
            s, c = gpu_sincos(t * θ)
            acc = -(H.b0[j] + t * H.a_minus_b[j])
            if compute_ht
                ċ = -s * θ
                ṡ = c * θ
                ht_acc = -H.a_minus_b[j]
                for i in Int32(1):n
                    qci = H.Q_cos[i, j]
                    qi = H.Q[i, j]
                    g = qci * c + qi * s
                    xi = x_in[p, i]
                    acc += g * xi
                    J_out[p, row, i] = g
                    ht_acc += (qci * ċ + qi * ṡ) * xi
                end
                ht_out[p, row] = ht_acc
            else
                for i in Int32(1):n
                    g = H.Q_cos[i, j] * c + H.Q[i, j] * s
                    acc += g * x_in[p, i]
                    J_out[p, row, i] = g
                end
            end
            r_out[p, row] = acc
        end
        m_hom = row0 + H.k
        append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, m_hom, n, true)
        if compute_ht
            for i in (m_hom + Int32(1)):n
                ht_out[p, i] = zero(Complex{T})
            end
        end
    end
    return nothing
end

@inline function eval_homotopy_jac_soa!(
        r_out, J_out, ht_out, u_work, J_work, tape, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DeviceIntrinsicSubspaceHomotopy{T}, compute_ht::Bool,
    ) where {T, TC <: Union{T, Complex{T}}}
    slp = H.target_jac
    d = H.n
    n_amb = H.n_amb
    load_intrinsic_x!(tape, x_in, t, p, slp, H)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    extract_slp_J!(J_work, tape, p, slp)
    append_linear_rows_from_tape_soa!(
        r_out, J_work, tape, slp.var_offset, p, H.target_rows, slp.m, n_amb, true,
    )
    @inbounds for j in Int32(1):d
        s, c = gpu_sincos(t * H.Θ[j])
        for row in Int32(1):d
            acc = zero(Complex{T})
            for i in Int32(1):n_amb
                acc += J_work[p, row, i] * (H.Q_cos[i, j] * c + H.Q[i, j] * s)
            end
            J_out[p, row, j] = acc
        end
    end
    return nothing
end

# Exact ∂H/∂t for parameter-driven homotopies via forward-mode dual SLP evaluation.
@inline eval_homotopy_param_ht_soa!(
    ht_out, tape_res, tape_d, x_in, t::TC, p::Int32, item_idx::Int32,
    ::Union{
        DeviceTotalDegreeHomotopy{T},
        DeviceStartTargetHomotopy{T},
        DeviceExtrinsicSubspaceHomotopy{T},
    },
) where {T, TC <: Union{T, Complex{T}}} = nothing

@inline function eval_homotopy_param_ht_soa!(
        ht_out, tape_res, tape_d, x_in, t::TC,
        p::Int32, item_idx::Int32, H::DeviceIntrinsicSubspaceHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    ev_slp = H.target_eval
    voff = ev_slp.var_offset
    n_amb = H.n_amb
    d = H.n
    @inbounds begin
        for i in Int32(1):n_amb
            tape_res[p, voff + i] = H.b0[i] + t * H.a_minus_b[i]
            tape_d[p, voff + i] = H.a_minus_b[i]
        end
        for j in Int32(1):d
            θ = H.Θ[j]
            s, c = gpu_sincos(t * θ)
            ċ = -s * θ
            ṡ = c * θ
            uj = x_in[p, j]
            for i in Int32(1):n_amb
                qci = H.Q_cos[i, j]
                qi = H.Q[i, j]
                tape_res[p, voff + i] += (qci * c + qi * s) * uj
                tape_d[p, voff + i] += (qci * ċ + qi * ṡ) * uj
            end
        end
    end
    run_slp_dual_tape!(tape_res, tape_d, p, ev_slp)
    extract_slp_u_dual!(ht_out, tape_d, p, ev_slp)
    rows = H.target_rows
    @inbounds for r in Int32(1):rows.nrows
        acc = zero(Complex{T})
        lo = rows.offsets[r]
        hi = rows.offsets[r + Int32(1)] - Int32(1)
        for idx in lo:hi
            acc += rows.coeffs[idx] * tape_d[p, voff + rows.vars[idx]]
        end
        ht_out[p, ev_slp.m + r] = acc
    end
    return nothing
end

@inline function eval_homotopy_param_ht_soa!(
        ht_out, tape_res, tape_d, x_in, t::TC,
        p::Int32, item_idx::Int32, H::AbstractDeviceHomotopy{T},
    ) where {T, TC <: Union{T, Complex{T}}}
    ev_slp = H.target_eval
    load_slp_vars!(tape_res, x_in, p, ev_slp)
    load_homotopy_params_dual!(tape_res, tape_d, p, item_idx, t, H)
    run_slp_dual_tape!(tape_res, tape_d, p, ev_slp)
    extract_slp_u_dual!(ht_out, tape_d, p, ev_slp)
    @inbounds for i in (ev_slp.m + Int32(1)):H.n
        ht_out[p, i] = zero(Complex{T})
    end
    return nothing
end

# Polyhedral Phase 1 (log-time ToricHomotopy) evaluators: parameters already loaded by
# `prepare_toric_step_params!` before the Newton loop.
@inline function eval_toric_jac_soa!(
        r_out, J_out, tape, x_in, p::Int32, H::DevicePolyhedralHomotopy{T},
    ) where {T}
    slp = H.target_jac
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    extract_slp_J!(J_out, tape, p, slp)
    return nothing
end

@inline function eval_toric_ht_soa!(
        ht_out, tape_res, tape_d, x_in, τ::T, p::Int32, cell::Int32,
        H::DevicePolyhedralHomotopy{T},
    ) where {T}
    ev_slp = H.target_eval
    load_slp_vars!(tape_res, x_in, p, ev_slp)
    load_params_toric_log_dual!(tape_res, tape_d, p, ev_slp, H.start_p, H.poly_w, cell, τ)
    run_slp_dual_tape!(tape_res, tape_d, p, ev_slp)
    extract_slp_u_dual!(ht_out, tape_d, p, ev_slp)
    return nothing
end

# Residual-only evaluation of target system H(x, 0) using `target_eval` SLP (any precision T).
@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::DeviceTotalDegreeHomotopy{T},
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    if H.has_rand
        extract_slp_u!(u_work, tape, p, slp)
        append_linear_rows_res_soa!(u_work, x_in, p, H.target_rows, slp.m)
        fold_randomized_res_soa!(r_out, u_work, H.rand_A, H.rand_perm, p, H.n, H.m_target_full)
    else
        extract_slp_u!(r_out, tape, p, slp)
        append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    end
    return nothing
end

@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::DeviceStartTargetHomotopy{T},
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    if H.has_rand
        extract_slp_u!(u_work, tape, p, slp)
        append_linear_rows_res_soa!(u_work, x_in, p, H.target_rows, slp.m)
        fold_randomized_res_soa!(r_out, u_work, H.rand_A, H.rand_perm, p, H.n, H.m_target_full)
    else
        extract_slp_u!(r_out, tape, p, slp)
        append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    end
    m_hom = H.start_jac.m
    append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, m_hom)
    return nothing
end

@inline function load_target_eval_params_t0!(
        tape, p::Int32, item_idx::Int32,
        H::Union{DeviceParameterHomotopy{T}, DevicePolyhedralHomotopy{T}},
    ) where {T}
    slp = H.target_eval
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = H.target_p[i]
    end
    return nothing
end

@inline function load_target_eval_params_t0!(
        tape, p::Int32, item_idx::Int32, H::DeviceParameterSweepHomotopy{T},
    ) where {T}
    slp = H.target_eval
    col = cld(item_idx, H.n_starts) - H.first_target + Int32(1)
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = H.target_ps[i, col]
    end
    return nothing
end

@inline function load_target_eval_params_t0!(
        tape, p::Int32, item_idx::Int32, H::DeviceMonodromyHomotopy{T},
    ) where {T}
    slp = H.target_eval
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape[p, poff + i] = H.target_ps[item_idx, i]
    end
    return nothing
end

@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::Union{
            DeviceParameterHomotopy{T},
            DeviceParameterSweepHomotopy{T},
            DeviceMonodromyHomotopy{T},
        },
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    load_target_eval_params_t0!(tape, p, item_idx, H)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    m_hom = slp.m + H.target_rows.nrows
    append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, m_hom)
    return nothing
end

@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::DevicePolyhedralHomotopy{T},
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    load_target_eval_params_t0!(tape, p, item_idx, H)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    return nothing
end

@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::DeviceExtrinsicSubspaceHomotopy{T},
    ) where {T}
    slp = H.target_eval
    n = H.n
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    row0 = slp.m + H.target_rows.nrows
    @inbounds for j in Int32(1):H.k
        acc = -H.b0[j]
        for i in Int32(1):n
            acc += H.Q_cos[i, j] * x_in[p, i]
        end
        r_out[p, row0 + j] = acc
    end
    append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, row0 + H.k)
    return nothing
end

@inline function eval_target_res_only_soa!(
        r_out, u_work, tape, x_in, p::Int32, item_idx::Int32,
        H::DeviceIntrinsicSubspaceHomotopy{T},
    ) where {T}
    slp = H.target_eval
    voff = slp.var_offset
    n_amb = H.n_amb
    d = H.n
    @inbounds begin
        for i in Int32(1):n_amb
            acc = H.b0[i]
            for j in Int32(1):d
                acc += H.Q_cos[i, j] * x_in[p, j]
            end
            tape[p, voff + i] = acc
        end
    end
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_from_tape_soa!(
        r_out, r_out, tape, voff, p, H.target_rows, slp.m, n_amb, false,
    )
    return nothing
end

# Load time-dependent parameters at `t` into `tape_res` for residual-only `target_eval`
# (used by mixed-precision Newton-IR).
@inline prepare_eval_step_params!(
    tape, p::Int32, item_idx::Int32, t::T, ::DeviceTotalDegreeHomotopy{T},
) where {T} = nothing

@inline prepare_eval_step_params!(
    tape, p::Int32, item_idx::Int32, t::T, ::DeviceStartTargetHomotopy{T},
) where {T} = nothing

@inline prepare_eval_step_params!(
    tape, p::Int32, item_idx::Int32, t::T, ::DeviceExtrinsicSubspaceHomotopy{T},
) where {T} = nothing

@inline prepare_eval_step_params!(
    tape, p::Int32, item_idx::Int32, t::T, ::DeviceIntrinsicSubspaceHomotopy{T},
) where {T} = nothing

@inline function prepare_eval_step_params!(
        tape, p::Int32, item_idx::Int32, t::T, H::DeviceParameterHomotopy{T},
    ) where {T}
    load_params_linear!(tape, p, H.target_eval, H.start_p, H.target_p, t)
    return nothing
end

@inline function prepare_eval_step_params!(
        tape, p::Int32, item_idx::Int32, t::T, H::DeviceParameterSweepHomotopy{T},
    ) where {T}
    col = cld(item_idx, H.n_starts) - H.first_target + Int32(1)
    load_params_sweep!(tape, p, H.target_eval, H.start_p, H.target_ps, col, t)
    return nothing
end

@inline function prepare_eval_step_params!(
        tape, p::Int32, item_idx::Int32, t::T, H::DevicePolyhedralHomotopy{T},
    ) where {T}
    load_params_linear!(tape, p, H.target_eval, H.start_p, H.target_p, t)
    return nothing
end

@inline function prepare_eval_step_params!(
        tape, p::Int32, item_idx::Int32, t::T, H::DeviceMonodromyHomotopy{T},
    ) where {T}
    load_params_batch!(tape, p, H.target_eval, H.start_ps, H.target_ps, item_idx, t)
    return nothing
end

# Residual-only evaluation of H(x_in, t) (plus optional `ht_out` when `compute_ht`) in
# precision `T` using `target_eval`, assuming `prepare_eval_step_params!` was called for `t`.
@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32, H::DeviceTotalDegreeHomotopy{T}, compute_ht::Bool,
    ) where {T}
    n = H.n
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    @inbounds begin
        if H.has_rand
            extract_slp_u!(u_work, tape, p, slp)
            append_linear_rows_res_soa!(u_work, x_in, p, H.target_rows, slp.m)
            fold_randomized_res_soa!(r_out, u_work, H.rand_A, H.rand_perm, p, n, H.m_target_full)
        else
            extract_slp_u!(r_out, tape, p, slp)
            append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
        end
        t1 = one(T) - t
        γt = H.γ * t
        for i in Int32(1):n
            xi = x_in[p, i]
            di = H.td_degrees[i]
            si = H.td_scales[i]
            gi = si * (gpu_pow_int(xi, di) - one(Complex{T}))
            fi = r_out[p, i]
            r_out[p, i] = γt * gi + t1 * fi
            if compute_ht
                ht_out[p, i] = H.γ * gi - fi
            end
        end
    end
    return nothing
end

@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32, H::DeviceStartTargetHomotopy{T}, compute_ht::Bool,
    ) where {T}
    n = H.n
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    @inbounds begin
        if H.has_rand
            extract_slp_u!(u_work, tape, p, slp)
            append_linear_rows_res_soa!(u_work, x_in, p, H.target_rows, slp.m)
            fold_randomized_res_soa!(r_out, u_work, H.rand_A, H.rand_perm, p, n, H.m_target_full)
        else
            extract_slp_u!(r_out, tape, p, slp)
            append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
        end
        sslp = H.start_jac
        load_slp_vars!(tape, x_in, p, sslp)
        run_slp_tape!(tape, p, sslp)
        extract_slp_u!(u_work, tape, p, sslp)
        m_hom = sslp.m
        t1 = one(T) - t
        γt = H.γ * t
        for i in Int32(1):m_hom
            gi = u_work[p, i]
            fi = r_out[p, i]
            r_out[p, i] = γt * gi + t1 * fi
            if compute_ht
                ht_out[p, i] = H.γ * gi - fi
            end
        end
        append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, m_hom)
        if compute_ht
            for i in (m_hom + Int32(1)):n
                ht_out[p, i] = zero(Complex{T})
            end
        end
    end
    return nothing
end

@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32,
        H::Union{
            DeviceParameterHomotopy{T},
            DeviceParameterSweepHomotopy{T},
            DeviceMonodromyHomotopy{T},
        },
        compute_ht::Bool,
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    m_hom = slp.m + H.target_rows.nrows
    append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, m_hom)
    return nothing
end

@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32, H::DevicePolyhedralHomotopy{T}, compute_ht::Bool,
    ) where {T}
    slp = H.target_eval
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    return nothing
end

@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32, H::DeviceExtrinsicSubspaceHomotopy{T}, compute_ht::Bool,
    ) where {T}
    slp = H.target_eval
    n = H.n
    load_slp_vars!(tape, x_in, p, slp)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_res_soa!(r_out, x_in, p, H.target_rows, slp.m)
    row0 = slp.m + H.target_rows.nrows
    @inbounds begin
        if compute_ht
            for i in Int32(1):row0
                ht_out[p, i] = zero(Complex{T})
            end
        end
        for j in Int32(1):H.k
            row = row0 + j
            θ = H.Θ[j]
            s, c = gpu_sincos(t * θ)
            acc = -(H.b0[j] + t * H.a_minus_b[j])
            if compute_ht
                ċ = -s * θ
                ṡ = c * θ
                ht_acc = -H.a_minus_b[j]
                for i in Int32(1):n
                    qci = H.Q_cos[i, j]
                    qi = H.Q[i, j]
                    xi = x_in[p, i]
                    acc += (qci * c + qi * s) * xi
                    ht_acc += (qci * ċ + qi * ṡ) * xi
                end
                ht_out[p, row] = ht_acc
            else
                for i in Int32(1):n
                    acc += (H.Q_cos[i, j] * c + H.Q[i, j] * s) * x_in[p, i]
                end
            end
            r_out[p, row] = acc
        end
        m_hom = row0 + H.k
        append_linear_rows_res_soa!(r_out, x_in, p, H.homotopy_rows, m_hom)
        if compute_ht
            for i in (m_hom + Int32(1)):n
                ht_out[p, i] = zero(Complex{T})
            end
        end
    end
    return nothing
end

@inline function eval_homotopy_res_soa!(
        r_out, ht_out, u_work, tape, x_in, t::T,
        p::Int32, item_idx::Int32, H::DeviceIntrinsicSubspaceHomotopy{T}, compute_ht::Bool,
    ) where {T}
    slp = H.target_eval
    load_intrinsic_x!(tape, x_in, t, p, slp, H)
    run_slp_tape!(tape, p, slp)
    extract_slp_u!(r_out, tape, p, slp)
    append_linear_rows_from_tape_soa!(
        r_out, r_out, tape, slp.var_offset, p, H.target_rows, slp.m, H.n_amb, false,
    )
    return nothing
end

# Fused 3-segment monodromy loop evaluators (seg 1: p0->p1, seg 2: p1->p2, seg 3: p2->p0).
@inline function prepare_monodromy_seg_params!(
        tape, p::Int32, seg::Int32, t::T, H::DeviceMonodromyLoop{T},
    ) where {T}
    if seg == Int32(1)
        load_params_batch!(tape, p, H.target_jac, H.p0s, H.p1s, p, t)
    elseif seg == Int32(2)
        load_params_batch!(tape, p, H.target_jac, H.p1s, H.p2s, p, t)
    else
        load_params_batch!(tape, p, H.target_jac, H.p2s, H.p0s, p, t)
    end
    return nothing
end

@inline function eval_monodromy_seg_ht_soa!(
        ht_out, tape_res, tape_d, x_in, t::T, p::Int32, seg::Int32,
        H::DeviceMonodromyLoop{T},
    ) where {T}
    ev_slp = H.target_eval
    load_slp_vars!(tape_res, x_in, p, ev_slp)
    if seg == Int32(1)
        load_params_batch_dual!(tape_res, tape_d, p, ev_slp, H.p0s, H.p1s, p, t)
    elseif seg == Int32(2)
        load_params_batch_dual!(tape_res, tape_d, p, ev_slp, H.p1s, H.p2s, p, t)
    else
        load_params_batch_dual!(tape_res, tape_d, p, ev_slp, H.p2s, H.p0s, p, t)
    end
    run_slp_dual_tape!(tape_res, tape_d, p, ev_slp)
    extract_slp_u_dual!(ht_out, tape_d, p, ev_slp)
    @inbounds for i in (ev_slp.m + Int32(1)):H.n
        ht_out[p, i] = zero(Complex{T})
    end
    return nothing
end

# Dual Jacobian extraction for zero-recompile LVZ corank-1 deflation:
# evaluates `F(x)`, `J(x)`, and `H_v(x) = D_x(J(x) * v)` in a single dual pass over
# `H.target_jac` at `t = 0`.
@inline function extract_slp_J_dual!(H_out, tape_d, p::Int32, slp::DeviceSLP{T}) where {T}
    @inbounds begin
        for j in Int32(1):slp.n, i in Int32(1):slp.m
            H_out[p, i, j] = zero(Complex{T})
        end
        for idx in Int32(1):slp.n_U
            a = slp.U_assignments[idx]
            s = a.slot
            if s > Int32(0)
                H_out[p, a.row, a.col] = tape_d[p, s]
            end
        end
    end
    return nothing
end

@inline function zero_dual_params!(tape_d, p::Int32, slp::DeviceSLP{T}) where {T}
    z = zero(Complex{T})
    poff = slp.param_offset
    @inbounds for i in Int32(1):slp.np
        tape_d[p, poff + i] = z
    end
    return nothing
end

@inline function fold_randomized_mat_soa!(
        M_out, M_full, A, perm, p::Int32, n::Int32, m_full::Int32,
    )
    extra = m_full - n
    @inbounds for j in Int32(1):n, i in Int32(1):n
        acc = M_full[p, perm[i], j]
        for q in Int32(1):extra
            acc += A[i, q] * M_full[p, perm[n + q], j]
        end
        M_out[p, i, j] = acc
    end
    return nothing
end

@inline function eval_target_jac_dual_soa!(
        r_out, J_out, H_v_out, u_work, J_work, H_work, tape_v, tape_d, x_in, v_in,
        p::Int32, item_idx::Int32, H::DeviceExtrinsicSubspaceHomotopy{T},
    ) where {T}
    slp = H.target_jac
    n = H.n
    voff = slp.var_offset
    @inbounds for i in Int32(1):n
        tape_v[p, voff + i] = x_in[p, i]
        tape_d[p, voff + i] = v_in[p, i]
    end
    run_slp_dual_tape!(tape_v, tape_d, p, slp)
    extract_slp_u!(r_out, tape_v, p, slp)
    extract_slp_J!(J_out, tape_v, p, slp)
    extract_slp_J_dual!(H_v_out, tape_d, p, slp)
    append_linear_rows_soa!(r_out, J_out, x_in, p, H.target_rows, slp.m, n, true)
    row0 = slp.m + H.target_rows.nrows
    @inbounds for j in Int32(1):H.k
        row = row0 + j
        acc = -H.b0[j]
        for i in Int32(1):n
            g = H.Q_cos[i, j]
            acc += g * x_in[p, i]
            J_out[p, row, i] = g
        end
        r_out[p, row] = acc
    end
    append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, row0 + H.k, n, true)
    @inbounds for row in (slp.m + Int32(1)):n, j in Int32(1):n
        H_v_out[p, row, j] = zero(Complex{T})
    end
    return nothing
end

@inline function eval_target_jac_dual_soa!(
        r_out, J_out, H_v_out, u_work, J_work, H_work, tape_v, tape_d, x_in, v_in,
        p::Int32, item_idx::Int32, H::DeviceIntrinsicSubspaceHomotopy{T},
    ) where {T}
    slp = H.target_jac
    d = H.n
    n_amb = H.n_amb
    voff = slp.var_offset
    @inbounds for i in Int32(1):n_amb
        acc_x = H.b0[i]
        acc_v = zero(Complex{T})
        for j in Int32(1):d
            q = H.Q_cos[i, j]
            acc_x += q * x_in[p, j]
            acc_v += q * v_in[p, j]
        end
        tape_v[p, voff + i] = acc_x
        tape_d[p, voff + i] = acc_v
    end
    run_slp_dual_tape!(tape_v, tape_d, p, slp)
    extract_slp_u!(r_out, tape_v, p, slp)
    extract_slp_J!(J_work, tape_v, p, slp)
    extract_slp_J_dual!(H_work, tape_d, p, slp)
    append_linear_rows_from_tape_soa!(
        r_out, J_work, tape_v, voff, p, H.target_rows, slp.m, n_amb, true,
    )
    @inbounds for row in (slp.m + Int32(1)):d, i in Int32(1):n_amb
        H_work[p, row, i] = zero(Complex{T})
    end
    @inbounds for j in Int32(1):d, row in Int32(1):d
        acc_J = zero(Complex{T})
        acc_H = zero(Complex{T})
        for i in Int32(1):n_amb
            q = H.Q_cos[i, j]
            acc_J += J_work[p, row, i] * q
            acc_H += H_work[p, row, i] * q
        end
        J_out[p, row, j] = acc_J
        H_v_out[p, row, j] = acc_H
    end
    return nothing
end

@inline function eval_target_jac_dual_soa!(
        r_out, J_out, H_v_out, u_work, J_work, H_work, tape_v, tape_d, x_in, v_in,
        p::Int32, item_idx::Int32, H::AbstractDeviceHomotopy{T},
    ) where {T}
    slp = H.target_jac
    n = H.n
    prepare_step_params!(tape_v, p, item_idx, zero(T), H)
    zero_dual_params!(tape_d, p, slp)
    voff = slp.var_offset
    @inbounds for i in Int32(1):n
        tape_v[p, voff + i] = x_in[p, i]
        tape_d[p, voff + i] = v_in[p, i]
    end
    run_slp_dual_tape!(tape_v, tape_d, p, slp)

    if (H isa DeviceTotalDegreeHomotopy || H isa DeviceStartTargetHomotopy) && H.has_rand
        extract_slp_u!(u_work, tape_v, p, slp)
        extract_slp_J!(J_work, tape_v, p, slp)
        extract_slp_J_dual!(H_work, tape_d, p, slp)
        append_linear_rows_soa!(u_work, J_work, x_in, p, H.target_rows, slp.m, n, true)
        @inbounds for r in Int32(1):H.target_rows.nrows, j in Int32(1):n
            H_work[p, slp.m + r, j] = zero(Complex{T})
        end
        fold_randomized_soa!(r_out, J_out, u_work, J_work, H.rand_A, H.rand_perm, p, n, H.m_target_full)
        fold_randomized_mat_soa!(H_v_out, H_work, H.rand_A, H.rand_perm, p, n, H.m_target_full)
        if H isa DeviceStartTargetHomotopy
            m_hom = H.start_jac.m
            append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, m_hom, n, true)
            @inbounds for r in Int32(1):H.homotopy_rows.nrows, j in Int32(1):n
                H_v_out[p, m_hom + r, j] = zero(Complex{T})
            end
        end
    else
        extract_slp_u!(r_out, tape_v, p, slp)
        extract_slp_J!(J_out, tape_v, p, slp)
        extract_slp_J_dual!(H_v_out, tape_d, p, slp)
        if H isa DevicePolyhedralHomotopy
            return nothing
        end
        append_linear_rows_soa!(r_out, J_out, x_in, p, H.target_rows, slp.m, n, true)
        @inbounds for r in Int32(1):H.target_rows.nrows, j in Int32(1):n
            H_v_out[p, slp.m + r, j] = zero(Complex{T})
        end
        if !(H isa DeviceTotalDegreeHomotopy)
            m_hom = H isa DeviceStartTargetHomotopy ? H.start_jac.m : slp.m + H.target_rows.nrows
            append_linear_rows_soa!(r_out, J_out, x_in, p, H.homotopy_rows, m_hom, n, true)
            @inbounds for r in Int32(1):H.homotopy_rows.nrows, j in Int32(1):n
                H_v_out[p, m_hom + r, j] = zero(Complex{T})
            end
        end
    end
    return nothing
end
