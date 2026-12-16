# Bound each kernel launch to avoid OS/driver watchdog resets and allow active-path
# compaction between chunks. Use larger chunks once the active tail shrinks.
const LAUNCH_STEPS_LARGE = Int32(64)
const LAUNCH_STEPS_TAIL = Int32(128)
const TAIL_COMPACT_THRESHOLD = 1024

# Target ~512 MiB maximum per-batch workspace when the user leaves `batch_size` unbounded.
const DEFAULT_BATCH_BYTES = 512 * 1024 * 1024

function batch_buffer_dims(spec::HCN.GPUHomotopySpec)
    n = spec.n
    is_intr = spec.kind == HCN.GPUHomotopyKind.SUBSPACE_INTRINSIC
    m_work = max(n, spec.m_target_full, Int(spec.target_jac.n))
    need_work = spec.kind == HCN.GPUHomotopyKind.START_TARGET || !isempty(spec.rand_perm) || is_intr
    tape_jac_len = max(
        Int(spec.target_jac.tape_len),
        Int(spec.start_jac.tape_len),
        Int(spec.target_eval.tape_len),
    )
    tape_res_len = Int(spec.target_eval.tape_len)
    need_dual = Int(spec.target_eval.np) > 0 || is_intr
    return (n, m_work, tape_jac_len, tape_res_len, need_work, need_dual)
end

function default_batch_cap(
        ::Type{T}, n::Int, m_work::Int, tape_jac_len::Int, tape_res_len::Int,
        need_work::Bool, need_dual::Bool,
    )::Int where {T}
    csize = sizeof(Complex{T})
    rsize = sizeof(T)
    tape_total = max(tape_jac_len, 1) + (need_dual ? 2 * max(tape_res_len, 1) : 2)
    bytes_per_path = csize * (8 * n + n * n + tape_total) +
        rsize * (2 * n + 7) + sizeof(Int32) * (n + 5)
    if need_work
        bytes_per_path += csize * (m_work + m_work * n)
    end
    return max(1, div(DEFAULT_BATCH_BYTES, max(bytes_per_path, 1)))
end

function pack_starts_soa!(
        starts_soa::Matrix{Complex{T}},
        spec::HCN.GPUHomotopySpec,
        items::UnitRange{Int},
    )::Nothing where {T}
    n = spec.n
    is_sweep = spec.kind == HCN.GPUHomotopyKind.PARAMETER_SWEEP
    is_intr = spec.kind == HCN.GPUHomotopyKind.SUBSPACE_INTRINSIC
    has_sel = !isempty(spec.selected_idxs)
    if is_intr
        sub = spec.subspace
        γ1 = sub.γ1
        a0 = sub.a0
        n_amb = size(γ1, 1)
        @inbounds for (p, item) in enumerate(items)
            sidx = has_sel ? spec.selected_idxs[item] : item
            x0 = spec.starts[sidx]
            for j in 1:n
                acc = zero(ComplexF64)
                for i in 1:n_amb
                    acc += conj(γ1[i, j]) * (x0[i] - a0[i])
                end
                starts_soa[p, j] = Complex{T}(acc)
            end
        end
        return nothing
    end
    @inbounds for (p, item) in enumerate(items)
        sidx = if is_sweep
            fldmod1(item, spec.n_starts)[2]
        elseif has_sel
            spec.selected_idxs[item]
        else
            item
        end
        x0 = spec.starts[sidx]
        for i in 1:n
            starts_soa[p, i] = Complex{T}(x0[i])
        end
    end
    return nothing
end

function pack_item_ids!(
        ids::Vector{Int32}, spec::HCN.GPUHomotopySpec, items::UnitRange{Int},
    )::Nothing
    map_sel = !isempty(spec.selected_idxs) && spec.kind == HCN.GPUHomotopyKind.POLYHEDRAL
    @inbounds for (p, item) in enumerate(items)
        ids[p] = map_sel ? Int32(spec.selected_idxs[item]) : Int32(item)
    end
    return nothing
end

backend_supports_float64(backend::Backend)::Bool =
    KernelAbstractions.KernelInterface.supports_float64(backend)

function launch_kernel!(kernel, args...; ndrange::Int, workgroupsize::Int)::Nothing
    kernel(args...; ndrange = ndrange, workgroupsize = workgroupsize)
    return nothing
end

function collect_active_from_status!(
        active_host::Vector{Int32}, st_host::Vector{Int32}, N::Int,
    )::Int
    w = 0
    @inbounds for p in 1:N
        if st_host[p] == ST_TRACKING
            w += 1
            active_host[w] = Int32(p)
        end
    end
    return w
end

function compact_active!(
        active_host::Vector{Int32}, st_host::Vector{Int32}, n_active::Int,
    )::Int
    w = 0
    @inbounds for i in 1:n_active
        p = active_host[i]
        if st_host[p] == ST_TRACKING
            w += 1
            active_host[w] = p
        end
    end
    return w
end

function launch_standard_chunk!(
        backend::Backend,
        active_dev,
        n_active::Int,
        item_ids_dev,
        buf::PathBatchBuffers,
        dev_H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
        wg::Int,
    )::Nothing where {T <: AbstractFloat}
    n = Int(dev_H.n)
    if 17 <= n <= 32
        p_wg = 2
        g = 16
        nd = cld(n_active, p_wg) * p_wg * g
        launch_kernel!(
            gpu_track_chunk_coop_kernel!(backend),
            Val(16), Val(2), Val(2048), Val(64),
            active_dev, Int32(n_active), item_ids_dev, buf, dev_H, params, chunk_steps;
            ndrange = nd, workgroupsize = p_wg * g,
        )
    elseif 33 <= n <= 45
        g = 32
        launch_kernel!(
            gpu_track_chunk_coop_kernel!(backend),
            Val(32), Val(1), Val(2048), Val(64),
            active_dev, Int32(n_active), item_ids_dev, buf, dev_H, params, chunk_steps;
            ndrange = n_active * g, workgroupsize = g,
        )
    elseif T === Float32 && 46 <= n <= 64
        g = 32
        launch_kernel!(
            gpu_track_chunk_coop_kernel!(backend),
            Val(32), Val(1), Val(4096), Val(64),
            active_dev, Int32(n_active), item_ids_dev, buf, dev_H, params, chunk_steps;
            ndrange = n_active * g, workgroupsize = g,
        )
    elseif 8 <= n <= 16 && n_active <= 512
        p_wg = 8
        g = 8
        nd = cld(n_active, p_wg) * p_wg * g
        launch_kernel!(
            gpu_track_chunk_coop_kernel!(backend),
            Val(8), Val(8), Val(2048), Val(128),
            active_dev, Int32(n_active), item_ids_dev, buf, dev_H, params, chunk_steps;
            ndrange = nd, workgroupsize = p_wg * g,
        )
    else
        launch_kernel!(
            gpu_track_chunk_kernel!(backend),
            active_dev, item_ids_dev, buf, dev_H, params, chunk_steps;
            ndrange = n_active, workgroupsize = wg,
        )
    end
    return nothing
end

function run_chunk_loop!(
        backend::Backend,
        k_chunk,
        buf::PathBatchBuffers,
        item_ids_dev,
        dev_H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        st_host::Vector{Int32},
        active_host::Vector{Int32},
        active_dev,
        N::Int,
        wg::Int,
        status_synced::Bool = false,
        use_coop::Bool = false,
    )::Nothing where {T <: AbstractFloat}
    if !status_synced
        synchronize(backend)
        copyto!(st_host, 1, buf.status, 1, N)
    end
    n_active = collect_active_from_status!(active_host, st_host, N)
    max_chunks = cld(Int(params.max_steps), Int(LAUNCH_STEPS_LARGE)) + 1
    for _ in 1:max_chunks
        n_active == 0 && break
        copyto!(active_dev, 1, active_host, 1, n_active)
        chunk_steps = n_active > TAIL_COMPACT_THRESHOLD ? LAUNCH_STEPS_LARGE : LAUNCH_STEPS_TAIL
        if use_coop
            launch_standard_chunk!(
                backend, active_dev, n_active, item_ids_dev, buf, dev_H, params, chunk_steps, wg,
            )
        else
            launch_kernel!(
                k_chunk, active_dev, item_ids_dev, buf, dev_H, params, chunk_steps;
                ndrange = n_active, workgroupsize = wg,
            )
        end
        synchronize(backend)
        copyto!(st_host, 1, buf.status, 1, N)
        n_active = compact_active!(active_host, st_host, n_active)
    end
    return nothing
end

function run_fp64_polish_inplace!(
        backend::Backend,
        buf::PathBatchBuffers,
        item_ids_dev,
        st_host::Vector{Int32},
        active_host::Vector{Int32},
        active_dev,
        dev_H_f64::AbstractDeviceHomotopy{Float64},
        params_f64::DeviceTrackerParams{Float64},
        N::Int,
        wg::Int,
        max_cond::Float64 = 1.0e6,
    )::Nothing
    np = 0
    @inbounds for p in 1:N
        if st_host[p] == ST_NEEDS_POLISH
            np += 1
            active_host[np] = Int32(p)
        end
    end
    np == 0 && return nothing
    copyto!(active_dev, 1, active_host, 1, np)
    launch_kernel!(
        gpu_polish_fp64_inplace_kernel!(backend),
        active_dev, item_ids_dev, buf, dev_H_f64, params_f64, max_cond;
        ndrange = np, workgroupsize = wg,
    )
    synchronize(backend)
    copyto!(st_host, 1, buf.status, 1, N)
    return nothing
end

function run_phase_bulk!(
        backend::Backend,
        buf::PathBatchBuffers,
        item_ids_dev,
        st_host::Vector{Int32},
        active_host::Vector{Int32},
        active_dev,
        dev_H::DevicePolyhedralHomotopy{T},
        params::DeviceTrackerParams{T},
        N::Int,
        wg::Int,
    )::Nothing where {T <: AbstractFloat}
    launch_kernel!(
        gpu_toric_init_kernel!(backend), item_ids_dev, buf, dev_H, params;
        ndrange = N, workgroupsize = wg,
    )
    run_chunk_loop!(
        backend, gpu_toric_chunk_kernel!(backend), buf, item_ids_dev,
        dev_H, params, st_host, active_host, active_dev, N, wg,
    )
    launch_kernel!(
        gpu_continue_phase_init_kernel!(backend),
        item_ids_dev, buf, dev_H, params, ST_RETRY_CPU;
        ndrange = N, workgroupsize = wg,
    )
    run_chunk_loop!(
        backend, gpu_track_chunk_kernel!(backend), buf, item_ids_dev,
        dev_H, params, st_host, active_host, active_dev, N, wg, false, true,
    )
    return nothing
end

function run_phase_bulk!(
        backend::Backend,
        buf::PathBatchBuffers,
        item_ids_dev,
        st_host::Vector{Int32},
        active_host::Vector{Int32},
        active_dev,
        dev_H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        N::Int,
        wg::Int,
    )::Nothing where {T <: AbstractFloat}
    launch_kernel!(
        gpu_init_kernel!(backend), item_ids_dev, buf, dev_H, params;
        ndrange = N, workgroupsize = wg,
    )
    run_chunk_loop!(
        backend, gpu_track_chunk_kernel!(backend), buf, item_ids_dev,
        dev_H, params, st_host, active_host, active_dev, N, wg, false, true,
    )
    return nothing
end

function download_packed_outcomes!(
        outcomes_host::Vector{PathOutcome{T}},
        outcomes_dev,
        backend::Backend,
        buf::PathBatchBuffers,
        N::Int,
        wg::Int,
    )::Nothing where {T <: AbstractFloat}
    launch_kernel!(
        gpu_pack_outcomes_kernel!(backend), outcomes_dev, buf, T;
        ndrange = N, workgroupsize = wg,
    )
    synchronize(backend)
    copyto!(outcomes_host, 1, outcomes_dev, 1, N)
    return nothing
end

function unpack_outcomes_f64(outcomes::Vector{PathOutcome{T}}, N::Int) where {T <: AbstractFloat}
    t_host = Vector{Float64}(undef, N)
    ω_host = Vector{Float64}(undef, N)
    μ_host = Vector{Float64}(undef, N)
    res_host = Vector{Float64}(undef, N)
    cond_host = Vector{Float64}(undef, N)
    acc_host = Vector{Int32}(undef, N)
    rej_host = Vector{Int32}(undef, N)
    st_out = Vector{Int32}(undef, N)
    wind_out = Vector{Int32}(undef, N)
    @inbounds for p in 1:N
        o = outcomes[p]
        t_host[p] = Float64(o.t)
        ω_host[p] = Float64(o.ω)
        μ_host[p] = Float64(o.μ)
        res_host[p] = Float64(o.residual)
        cond_host[p] = Float64(o.cond_est)
        acc_host[p] = o.acc
        rej_host[p] = o.rej
        st_out[p] = o.status
        wind_out[p] = o.winding
    end
    return (t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function download_f64_batch(
        backend::Backend, buf::PathBatchBuffers, outcomes_dev,
        outcomes_host::Vector{PathOutcome{Float64}}, x_host::Matrix{ComplexF64},
        N::Int, wg::Int,
    )
    download_packed_outcomes!(outcomes_host, outcomes_dev, backend, buf, N, wg)
    copyto!(x_host, buf.x)
    xs = size(x_host, 1) == N ? copy(x_host) : x_host[1:N, :]
    t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out =
        unpack_outcomes_f64(outcomes_host, N)
    return (xs, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function download_f64_batch_fresh(
        backend::Backend, buf::PathBatchBuffers, N::Int, wg::Int,
    )
    outcomes_dev = allocate(backend, PathOutcome{Float64}, N)
    outcomes_host = Vector{PathOutcome{Float64}}(undef, N)
    download_packed_outcomes!(outcomes_host, outcomes_dev, backend, buf, N, wg)
    x_full = adapt(Array, buf.x)
    xs = size(x_full, 1) == N ? x_full : x_full[1:N, :]
    t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out =
        unpack_outcomes_f64(outcomes_host, N)
    return (xs, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function download_f32_batch_full(
        backend::Backend, buf32::PathBatchBuffers, outcomes_dev,
        outcomes_host::Vector{PathOutcome{Float32}}, x_host::Matrix{ComplexF32},
        N::Int, wg::Int,
    )
    download_packed_outcomes!(outcomes_host, outcomes_dev, backend, buf32, N, wg)
    copyto!(x_host, buf32.x)
    n = size(x_host, 2)
    xs_f64 = Matrix{ComplexF64}(undef, N, n)
    @inbounds for j in 1:n, p in 1:N
        xs_f64[p, j] = ComplexF64(x_host[p, j])
    end
    t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out =
        unpack_outcomes_f64(outcomes_host, N)
    return (xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function download_f32_batch_scalars(
        backend::Backend, buf32::PathBatchBuffers, outcomes_dev,
        outcomes_host::Vector{PathOutcome{Float32}}, N::Int, n::Int, wg::Int,
    )
    download_packed_outcomes!(outcomes_host, outcomes_dev, backend, buf32, N, wg)
    xs_f64 = Matrix{ComplexF64}(undef, N, n)
    t_host = Vector{Float64}(undef, N)
    ω_host = Vector{Float64}(undef, N)
    μ_host = fill(NaN, N)
    res_host = fill(NaN, N)
    cond_host = fill(NaN, N)
    acc_host = Vector{Int32}(undef, N)
    rej_host = Vector{Int32}(undef, N)
    st_out = Vector{Int32}(undef, N)
    wind_out = fill(Int32(1), N)
    @inbounds for p in 1:N
        o = outcomes_host[p]
        t_host[p] = Float64(o.t)
        ω_host[p] = Float64(o.ω)
        acc_host[p] = o.acc
        rej_host[p] = o.rej
        st_out[p] = o.status
    end
    return (xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

# Compacted extended-precision IR polish: `(TE, TL)` is `(DoubleF64, Float64)` on FP64
# GPUs or `(DoubleF32, Float32)` on FP32-only backends. Allocates nothing when no path
# remains in `ST_NEEDS_POLISH`.
function run_extended_polish_batch!(
        ::Type{TE},
        ::Type{TL},
        maker::MK,
        backend::Backend,
        x_src_dev,
        xs_f64::Matrix{ComplexF64},
        μ_host::Vector{Float64},
        res_host::Vector{Float64},
        cond_host::Vector{Float64},
        st_host::Vector{Int32},
        item_ids_host::Vector{Int32},
        spec::HCN.GPUHomotopySpec,
        dev_H_lo::AbstractDeviceHomotopy{TL},
        params::DeviceTrackerParams{Float64},
        wg::Int,
        max_cond::Float64,
    )::Nothing where {TE <: AbstractFloat, TL <: AbstractFloat, MK}
    all_algebraic_spec(spec) || return nothing
    N, n = size(xs_f64)
    ext_ids = Int32[]
    ext_item_ids = Int32[]
    @inbounds for p in 1:N
        if st_host[p] == ST_NEEDS_POLISH
            push!(ext_ids, Int32(p))
            push!(ext_item_ids, item_ids_host[p])
        end
    end
    n_ext = length(ext_ids)
    n_ext == 0 && return nothing

    _, m_work, tape_jac_len, tape_res_len, need_work, _ = batch_buffer_dims(spec)
    tape_eval_len = max(tape_res_len, 1)
    ebuf = allocate_extended_polish_buffers(
        backend, TE, TL, n_ext, n, m_work, tape_jac_len, tape_eval_len, need_work,
    )
    dev_H_ext = adapt(backend, maker(TE, AlgebraicOps, spec))
    ext_ids_dev = adapt(backend, ext_ids)
    ext_item_ids_dev = adapt(backend, ext_item_ids)

    launch_kernel!(
        gpu_gather_to_extended_kernel!(backend), ext_ids_dev, x_src_dev, ebuf, Int32(n), TE;
        ndrange = n_ext, workgroupsize = wg,
    )
    launch_kernel!(
        gpu_polish_extended_kernel!(backend),
        ext_item_ids_dev, ebuf, dev_H_ext, dev_H_lo,
        params.max_residual, params.singular_accuracy, params.singular_cond, max_cond;
        ndrange = n_ext, workgroupsize = wg,
    )
    synchronize(backend)
    ex_out = adapt(Array, ebuf.x_ext)
    eacc = adapt(Array, ebuf.accuracy)
    eres = adapt(Array, ebuf.residual)
    econd = adapt(Array, ebuf.cond_est)
    est = adapt(Array, ebuf.status)
    @inbounds for (k, p) in enumerate(ext_ids)
        if est[k] == ST_CONVERGED
            for j in 1:n
                v = ex_out[k, j]
                xs_f64[p, j] = ComplexF64(Float64(real(v)), Float64(imag(v)))
            end
            μ_host[p] = eacc[k]
            res_host[p] = eres[k]
            cond_host[p] = econd[k]
            st_host[p] = ST_CONVERGED
        end
    end
    return nothing
end

# Compacted on-device Cauchy circle endgame + LVZ corank-1 deflation for paths that
# paused inside the endgame region (`0 < t <= endgame_start`). Allocates nothing when
# no path requires singular endgame handling.
function run_endgame_stage!(
        backend::Backend,
        x_src_dev,
        t_src_dev,
        xs_f64::Matrix{ComplexF64},
        t_host::Vector{Float64},
        μ_host::Vector{Float64},
        res_host::Vector{Float64},
        cond_host::Vector{Float64},
        st_host::Vector{Int32},
        wind_host::Vector{Int32},
        item_ids_host::Vector{Int32},
        spec::HCN.GPUHomotopySpec,
        dev_H64::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64},
        wg::Int,
    )::Nothing
    eg_start = params.endgame_start
    eg_start > 0.0 || return nothing
    N, n = size(xs_f64)
    eg_ids = Int32[]
    eg_item_ids = Int32[]
    @inbounds for p in 1:N
        if st_host[p] == ST_HANDOFF && t_host[p] > 1.0e-12 && t_host[p] <= eg_start
            push!(eg_ids, Int32(p))
            push!(eg_item_ids, item_ids_host[p])
        end
    end
    n_eg = length(eg_ids)
    n_eg == 0 && return nothing

    _, m_work, tape_jac_len, tape_res_len, need_work, _ = batch_buffer_dims(spec)
    ebuf = allocate_endgame_buffers(
        backend, n_eg, n, m_work, tape_jac_len, tape_res_len, need_work,
    )
    eg_ids_dev = adapt(backend, eg_ids)
    eg_item_ids_dev = adapt(backend, eg_item_ids)
    can_lvz = n <= MAX_LVZ_VARS

    launch_kernel!(
        gpu_gather_endgame_kernel!(backend), eg_ids_dev, x_src_dev, t_src_dev, ebuf, Int32(n);
        ndrange = n_eg, workgroupsize = wg,
    )
    launch_kernel!(
        gpu_cauchy_endgame_kernel!(backend),
        eg_item_ids_dev, ebuf, dev_H64,
        params.max_residual, params.singular_accuracy, can_lvz;
        ndrange = n_eg, workgroupsize = wg,
    )
    synchronize(backend)
    ex_out = adapt(Array, ebuf.x)
    eacc = adapt(Array, ebuf.accuracy)
    eres = adapt(Array, ebuf.residual)
    econd = adapt(Array, ebuf.cond_est)
    ewind = adapt(Array, ebuf.winding)
    est = adapt(Array, ebuf.status)
    @inbounds for (k, p) in enumerate(eg_ids)
        if est[k] == ST_SINGULAR_CONVERGED
            for j in 1:n
                xs_f64[p, j] = ex_out[k, j]
            end
            t_host[p] = 0.0
            μ_host[p] = eacc[k]
            res_host[p] = eres[k]
            cond_host[p] = econd[k]
            wind_host[p] = ewind[k]
            st_host[p] = ST_SINGULAR_CONVERGED
        end
    end
    return nothing
end

function run_gpu_batch_f64!(
        ws::ReusableBatchWorkspace{Float64},
        maker::MK,
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        dev_H::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64},
        items::UnitRange{Int},
        wg::Int,
    ) where {MK}
    N = length(items)
    pack_starts_soa!(ws.starts_host, spec, items)
    pack_item_ids!(ws.item_ids_host, spec, items)

    copyto!(ws.buf.x, ws.starts_host)
    copyto!(ws.item_ids_dev, 1, ws.item_ids_host, 1, N)

    run_phase_bulk!(
        backend, ws.buf, ws.item_ids_dev, ws.st_host, ws.active_host, ws.active_dev,
        dev_H, params, N, wg,
    )
    run_fp64_polish_inplace!(
        backend, ws.buf, ws.item_ids_dev, ws.st_host, ws.active_host, ws.active_dev,
        dev_H, params, N, wg,
    )
    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = download_f64_batch(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
    )
    if params.extended_precision
        run_extended_polish_batch!(
            DoubleF64, Float64, maker, backend, ws.buf.x,
            xs, μs, residuals, conds, statuses, ws.item_ids_host,
            spec, dev_H, params, wg, 1.0e12,
        )
    end
    run_endgame_stage!(
        backend, ws.buf.x, ws.buf.t,
        xs, ts, μs, residuals, conds, statuses, windings, ws.item_ids_host,
        spec, dev_H, params, wg,
    )
    return (xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings)
end

function run_f32_escalation_and_polish!(
        backend::Backend,
        buf32::BUF,
        item_ids_host::Vector{Int32},
        xs_f64::Matrix{ComplexF64},
        t_host::Vector{Float64},
        ω_host::Vector{Float64},
        μ_host::Vector{Float64},
        res_host::Vector{Float64},
        cond_host::Vector{Float64},
        acc_host::Vector{Int32},
        rej_host::Vector{Int32},
        st_host::Vector{Int32},
        spec::HCN.GPUHomotopySpec,
        dev_H_f64::AbstractDeviceHomotopy{Float64},
        params_f64::DeviceTrackerParams{Float64},
        wg::Int,
        allow_escalate::BitVector,
    )::Nothing where {BUF <: PathBatchBuffers}
    N, n = size(xs_f64)
    _, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)

    # Stage 2: on-device FP32 -> FP64 escalation for ST_HANDOFF paths at t > 0.
    esc_ids = Int32[]
    esc_item_ids = Int32[]
    polish_ids = Int32[]
    polish_item_ids = Int32[]
    @inbounds for p in 1:N
        st = st_host[p]
        if st == ST_HANDOFF
            if t_host[p] > 0.0 && allow_escalate[p]
                push!(esc_ids, Int32(p))
                push!(esc_item_ids, item_ids_host[p])
            else
                st_host[p] = ST_RETRY_CPU
            end
        elseif st == ST_NEEDS_POLISH
            push!(polish_ids, Int32(p))
            push!(polish_item_ids, item_ids_host[p])
        end
    end

    n_esc = length(esc_ids)
    if n_esc > 0
        buf64 = allocate_batch_buffers(
            backend, Float64, n_esc, n, m_work, tape_jac_len, tape_res_len,
            need_work, need_dual,
        )
        esc_ids_dev = adapt(backend, esc_ids)
        esc_item_ids_dev = adapt(backend, esc_item_ids)
        launch_kernel!(
            gpu_escalate_f32_to_f64_kernel!(backend),
            esc_ids_dev, esc_item_ids_dev, buf32, buf64, dev_H_f64, params_f64;
            ndrange = n_esc, workgroupsize = wg,
        )
        st64 = Vector{Int32}(undef, n_esc)
        act64_host = Vector{Int32}(undef, n_esc)
        act64_dev = allocate(backend, Int32, n_esc)
        run_chunk_loop!(
            backend, gpu_track_chunk_kernel!(backend), buf64, esc_item_ids_dev,
            dev_H_f64, params_f64, st64, act64_host, act64_dev, n_esc, wg, false, true,
        )
        run_fp64_polish_inplace!(
            backend, buf64, esc_item_ids_dev, st64, act64_host, act64_dev,
            dev_H_f64, params_f64, n_esc, wg, 1.0e4,
        )
        x64, t64, ω64, μ64, res64, cond64, acc64, rej64, st64_out, _ =
            download_f64_batch_fresh(backend, buf64, n_esc, wg)
        @inbounds for (k, p) in enumerate(esc_ids)
            for j in 1:n
                xs_f64[p, j] = x64[k, j]
            end
            t_host[p] = t64[k]
            ω_host[p] = ω64[k]
            μ_host[p] = μ64[k]
            res_host[p] = res64[k]
            cond_host[p] = cond64[k]
            acc_host[p] = acc64[k]
            rej_host[p] = rej64[k]
            # Any FP32-originated path that still needs CPU endgame or extended precision
            # re-tracks cleanly from the start rather than inheriting a Float32 state.
            st_host[p] = st64_out[k] == ST_CONVERGED ? ST_CONVERGED : ST_RETRY_CPU
        end
    end

    # Stage 3: on-device gather + ComplexF64 polish for Stage 1 ST_NEEDS_POLISH endpoints.
    np = length(polish_ids)
    if np > 0
        pbuf = allocate_polish_buffers(backend, np, n, m_work, tape_jac_len, need_work)
        pids_dev = adapt(backend, polish_ids)
        pitem_ids_dev = adapt(backend, polish_item_ids)
        launch_kernel!(
            gpu_gather_f32_to_polish_kernel!(backend), pids_dev, buf32, pbuf, Int32(n);
            ndrange = np, workgroupsize = wg,
        )
        launch_kernel!(
            gpu_polish_fp64_kernel!(backend), pitem_ids_dev, pbuf, dev_H_f64, params_f64;
            ndrange = np, workgroupsize = wg,
        )
        synchronize(backend)
        px_out = adapt(Array, pbuf.x)
        pacc = adapt(Array, pbuf.accuracy)
        pres = adapt(Array, pbuf.residual)
        pcond = adapt(Array, pbuf.cond_est)
        pst = adapt(Array, pbuf.status)
        @inbounds for (k, p) in enumerate(polish_ids)
            if pst[k] == ST_CONVERGED
                for j in 1:n
                    xs_f64[p, j] = px_out[k, j]
                end
                μ_host[p] = pacc[k]
                res_host[p] = pres[k]
                cond_host[p] = pcond[k]
                st_host[p] = ST_CONVERGED
            else
                # Reject ill-conditioned or unpolished Float32 endpoints rather than
                # refining a potentially path-jumped Float32 point at t = 0.
                st_host[p] = ST_RETRY_CPU
            end
        end
    end
    return nothing
end

run_f32_polyhedral_retries!(
    ::Backend, ::HCN.GPUHomotopySpec, ::UnitRange{Int}, ::Vector{Int32},
    ::Matrix{ComplexF64}, ::Vector{Float64}, ::Vector{Float64}, ::Vector{Float64},
    ::Vector{Float64}, ::Vector{Float64}, ::Vector{Int32}, ::Vector{Int32},
    ::Vector{Int32}, ::AbstractDeviceHomotopy{Float64}, ::DeviceTrackerParams{Float64},
    ::Int,
)::Nothing = nothing

function run_f32_polyhedral_retries!(
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        items::UnitRange{Int},
        item_ids_host::Vector{Int32},
        xs_f64::Matrix{ComplexF64},
        t_host::Vector{Float64},
        ω_host::Vector{Float64},
        μ_host::Vector{Float64},
        res_host::Vector{Float64},
        cond_host::Vector{Float64},
        acc_host::Vector{Int32},
        rej_host::Vector{Int32},
        st_host::Vector{Int32},
        dev_H_f64::DevicePolyhedralHomotopy{Float64},
        params_f64::DeviceTrackerParams{Float64},
        wg::Int,
    )::Nothing
    N, n = size(xs_f64)
    retry_pos = Int[]
    retry_items = Int[]
    retry_ids = Int32[]
    first_item = first(items)
    @inbounds for p in 1:N
        if st_host[p] == ST_RETRY_CPU
            push!(retry_pos, p)
            push!(retry_items, first_item + p - 1)
            push!(retry_ids, item_ids_host[p])
        end
    end
    nr = length(retry_pos)
    nr == 0 && return nothing

    _, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    starts_f64 = Matrix{ComplexF64}(undef, nr, n)
    has_sel = !isempty(spec.selected_idxs)
    @inbounds for (k, item) in enumerate(retry_items)
        sidx = has_sel ? spec.selected_idxs[item] : item
        x0 = spec.starts[sidx]
        for i in 1:n
            starts_f64[k, i] = x0[i]
        end
    end

    buf64 = allocate_batch_buffers(
        backend, Float64, nr, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    copyto!(buf64.x, starts_f64)
    rids_dev = adapt(backend, retry_ids)
    st64 = Vector{Int32}(undef, nr)
    act64_host = Vector{Int32}(undef, nr)
    act64_dev = allocate(backend, Int32, nr)

    run_phase_bulk!(
        backend, buf64, rids_dev, st64, act64_host, act64_dev,
        dev_H_f64, params_f64, nr, wg,
    )
    run_fp64_polish_inplace!(
        backend, buf64, rids_dev, st64, act64_host, act64_dev,
        dev_H_f64, params_f64, nr, wg,
    )
    x64, t64, ω64, μ64, res64, cond64, acc64, rej64, st64_out, _ =
        download_f64_batch_fresh(backend, buf64, nr, wg)
    @inbounds for (k, p) in enumerate(retry_pos)
        for j in 1:n
            xs_f64[p, j] = x64[k, j]
        end
        t_host[p] = t64[k]
        ω_host[p] = ω64[k]
        μ_host[p] = μ64[k]
        res_host[p] = res64[k]
        cond_host[p] = cond64[k]
        acc_host[p] = acc64[k]
        rej_host[p] = rej64[k]
        st_host[p] = st64_out[k]
    end
    return nothing
end

function finish_f32_batch(
        backend::Backend,
        maker::MK,
        dev_H_f32::AbstractDeviceHomotopy{Float32},
        ws::ReusableBatchWorkspace{Float32},
        items::UnitRange{Int},
        spec::HCN.GPUHomotopySpec,
        ::Tuple{},
        N::Int,
        n::Int,
        wg::Int,
    ) where {MK}
    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = download_f32_batch_full(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
    )
    # On FP32-only backends, polish endpoints on-device with DoubleF32+Float32 IR.
    params_f64 = make_device_params(Float64, spec.tracker_options, spec.endgame_options)
    run_extended_polish_batch!(
        DoubleF32, Float32, maker, backend, ws.buf.x,
        xs, μs, residuals, conds, statuses, ws.item_ids_host,
        spec, dev_H_f32, params_f64, wg, 1.0e5,
    )
    return (xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings)
end

function finish_f32_batch(
        backend::Backend,
        maker::MK,
        dev_H_f32::AbstractDeviceHomotopy{Float32},
        ws::ReusableBatchWorkspace{Float32},
        items::UnitRange{Int},
        spec::HCN.GPUHomotopySpec,
        polish::Tuple{DH64, DeviceTrackerParams{Float64}},
        N::Int,
        n::Int,
        wg::Int,
    ) where {MK, DH64 <: AbstractDeviceHomotopy{Float64}}
    dev_H_f64, params_f64 = polish
    # Skip downloading buf32.x to host: Stage 2 and Stage 3 read buf32.x on-device and
    # produce ComplexF64 endpoints directly (unpolished paths become ST_RETRY_CPU).
    xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out =
        download_f32_batch_scalars(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, N, n, wg,
    )
    run_f32_escalation_and_polish!(
        backend, ws.buf, ws.item_ids_host,
        xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out,
        spec, dev_H_f64, params_f64, wg, trues(N),
    )
    run_f32_polyhedral_retries!(
        backend, spec, items, ws.item_ids_host,
        xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out,
        dev_H_f64, params_f64, wg,
    )
    return (xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function run_gpu_batch_f32!(
        ws::ReusableBatchWorkspace{Float32},
        maker::MK,
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        dev_H::AbstractDeviceHomotopy{Float32},
        params::DeviceTrackerParams{Float32},
        polish::PF,
        items::UnitRange{Int},
        wg::Int,
    ) where {MK, PF}
    N = length(items)
    pack_starts_soa!(ws.starts_host, spec, items)
    pack_item_ids!(ws.item_ids_host, spec, items)

    copyto!(ws.buf.x, ws.starts_host)
    copyto!(ws.item_ids_dev, 1, ws.item_ids_host, 1, N)

    run_phase_bulk!(
        backend, ws.buf, ws.item_ids_dev, ws.st_host, ws.active_host, ws.active_dev,
        dev_H, params, N, wg,
    )
    return finish_f32_batch(backend, maker, dev_H, ws, items, spec, polish, N, spec.n, wg)
end

function run_gpu_batch!(
        ws::ReusableBatchWorkspace{Float64},
        maker::MK,
        backend::Backend,
        ::Type{Float64},
        spec::HCN.GPUHomotopySpec,
        dev_H::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64},
        ::Any,
        items::UnitRange{Int},
        wg::Int,
    ) where {MK}
    return run_gpu_batch_f64!(ws, maker, backend, spec, dev_H, params, items, wg)
end

function run_gpu_batch!(
        ws::ReusableBatchWorkspace{Float32},
        maker::MK,
        backend::Backend,
        ::Type{Float32},
        spec::HCN.GPUHomotopySpec,
        dev_H::AbstractDeviceHomotopy{Float32},
        params::DeviceTrackerParams{Float32},
        polish::PF,
        items::UnitRange{Int},
        wg::Int,
    ) where {MK, PF}
    return run_gpu_batch_f32!(ws, maker, backend, spec, dev_H, params, polish, items, wg)
end

function finish_batch_into!(
        slot::Vector{Vector{HCN.PathResult}},
        fallback::HCN.AbstractExecutor,
        pool::HCN.WorkerPool,
        work::W,
        batch_items::UnitRange{Int},
        xs::Matrix{ComplexF64},
        ts::Vector{Float64},
        ωs::Vector{Float64},
        μs::Vector{Float64},
        residuals::Vector{Float64},
        conds::Vector{Float64},
        accs::Vector{Int32},
        rejs::Vector{Int32},
        statuses::Vector{Int32},
        windings::Vector{Int32},
        subspace::HCN.GPUSubspaceData,
        report::P,
        stop::S,
    )::Nothing where {W <: HCN.PathWork{HCN.PathResult}, P, S}
    slot[1] = HCN.finish_gpu_batch!(
        fallback, pool, work, batch_items,
        xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
        report, stop, windings, subspace,
    )
    return nothing
end

function run_gpu_precision_loop(
        ::Type{T},
        maker::MK,
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        dev_H::DH,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
        polish::PF,
    )::Vector{HCN.PathResult} where {
        T <: AbstractFloat, MK, B <: Backend, DH <: AbstractDeviceHomotopy{T},
        W <: HCN.PathWork{HCN.PathResult}, P, S, PF,
    }
    backend = HCN.gpu_backend(exec)
    fallback = HCN.fallback_executor(exec)
    params = make_device_params(T, spec.tracker_options, spec.endgame_options)

    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        T, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    wg = HCN.workgroup_size(exec)

    ws = allocate_reusable_workspace(
        backend, T, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )

    out = HCN.PathResult[]
    sizehint!(out, length(idxs))
    lo = first(idxs)
    last_idx = last(idxs)

    # Overlap CPU finishing of batch k with GPU execution of batch k + 1 when no early
    # stop callback can cut the loop short.
    overlap = !HCN.has_early_stop(stop) && bsize < length(idxs) && Threads.nthreads() > 1
    if !overlap
        while lo <= last_idx
            hi = min(lo + bsize - 1, last_idx)
            batch_items = lo:hi
            xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = run_gpu_batch!(
                ws, maker, backend, T, spec, dev_H, params, polish, batch_items, wg,
            )
            batch_prs = HCN.finish_gpu_batch!(
                fallback, pool, work, batch_items,
                xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
                report, stop, windings, spec.subspace,
            )
            append!(out, batch_prs)
            length(batch_prs) < length(batch_items) && break
            lo = hi + 1
        end
        return out
    end

    pending_slot = Vector{Vector{HCN.PathResult}}(undef, 1)
    has_pending = false
    pending_task = @task nothing
    try
        while lo <= last_idx
            hi = min(lo + bsize - 1, last_idx)
            batch_items = lo:hi
            xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = run_gpu_batch!(
                ws, maker, backend, T, spec, dev_H, params, polish, batch_items, wg,
            )
            if has_pending
                wait(pending_task)
                append!(out, pending_slot[1])
                has_pending = false
            end
            if hi < last_idx
                pending_task = Threads.@spawn finish_batch_into!(
                    pending_slot, fallback, pool, work, batch_items,
                    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings,
                    spec.subspace, report, stop,
                )
                has_pending = true
            else
                batch_prs = HCN.finish_gpu_batch!(
                    fallback, pool, work, batch_items,
                    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
                    report, stop, windings, spec.subspace,
                )
                append!(out, batch_prs)
            end
            lo = hi + 1
        end
        if has_pending
            wait(pending_task)
            append!(out, pending_slot[1])
            has_pending = false
        end
    catch
        if has_pending
            try
                wait(pending_task)
            catch
            end
        end
        rethrow()
    end
    return out
end

function run_gpu_for_maker(
        maker::MK,
        ::Type{T},
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        MK, T <: AbstractFloat, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    backend = HCN.gpu_backend(exec)
    dev_H = adapt(backend, maker(T, Ops, spec))
    if T === Float64
        return run_gpu_precision_loop(
            Float64, maker, exec, pool, work, spec, dev_H, idxs, report, stop, (),
        )
    elseif backend_supports_float64(backend)
        dev_H_f64 = adapt(backend, maker(Float64, Ops, spec))
        params_f64 = make_device_params(Float64, spec.tracker_options, spec.endgame_options)
        return run_gpu_precision_loop(
            Float32, maker, exec, pool, work, spec, dev_H, idxs, report, stop,
            (dev_H_f64, params_f64),
        )
    else
        return run_gpu_precision_loop(
            Float32, maker, exec, pool, work, spec, dev_H, idxs, report, stop, (),
        )
    end
end

# Mixed-precision Newton-IR driver: FP64 state & residual + FP32 Jacobian & LU.
function run_gpu_mixed_loop(
        maker::MK,
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        MK, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    backend = HCN.gpu_backend(exec)
    fallback = HCN.fallback_executor(exec)
    dev_H64 = adapt(backend, maker(Float64, Ops, spec))
    dev_H32 = adapt(backend, maker(Float32, Ops, spec))
    params = make_device_params(Float64, spec.tracker_options, spec.endgame_options)

    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        Float64, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    wg = HCN.workgroup_size(exec)

    mbuf = allocate_mixed_batch_buffers(
        backend, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    item_ids_dev = allocate(backend, Int32, bsize)
    active_dev = allocate(backend, Int32, bsize)
    outcomes_dev = allocate(backend, PathOutcome{Float64}, bsize)
    starts_host = Matrix{ComplexF64}(undef, bsize, n)
    x_host = Matrix{ComplexF64}(undef, bsize, n)
    outcomes_host = Vector{PathOutcome{Float64}}(undef, bsize)
    item_ids_host = Vector{Int32}(undef, bsize)
    st_host = Vector{Int32}(undef, bsize)
    active_host = Vector{Int32}(undef, bsize)

    k_init = gpu_mixed_init_kernel!(backend)
    k_chunk = gpu_mixed_chunk_kernel!(backend)
    k_polish = gpu_polish_mixed_inplace_kernel!(backend)
    k_pack = gpu_pack_mixed_outcomes_kernel!(backend)

    out = HCN.PathResult[]
    sizehint!(out, length(idxs))
    lo = first(idxs)
    last_idx = last(idxs)
    max_chunks = cld(Int(params.max_steps), Int(LAUNCH_STEPS_LARGE)) + 1

    while lo <= last_idx
        hi = min(lo + bsize - 1, last_idx)
        batch_items = lo:hi
        N = length(batch_items)
        pack_starts_soa!(starts_host, spec, batch_items)
        pack_item_ids!(item_ids_host, spec, batch_items)
        copyto!(mbuf.x, starts_host)
        copyto!(item_ids_dev, 1, item_ids_host, 1, N)

        launch_kernel!(
            k_init, item_ids_dev, mbuf, dev_H64, dev_H32, params, true, ST_HANDOFF;
            ndrange = N, workgroupsize = wg,
        )
        synchronize(backend)
        copyto!(st_host, 1, mbuf.status, 1, N)
        n_active = collect_active_from_status!(active_host, st_host, N)
        for _ in 1:max_chunks
            n_active == 0 && break
            copyto!(active_dev, 1, active_host, 1, n_active)
            chunk_steps = n_active > TAIL_COMPACT_THRESHOLD ? LAUNCH_STEPS_LARGE : LAUNCH_STEPS_TAIL
            launch_kernel!(
                k_chunk, active_dev, item_ids_dev, mbuf, dev_H64, dev_H32, params, chunk_steps;
                ndrange = n_active, workgroupsize = wg,
            )
            synchronize(backend)
            copyto!(st_host, 1, mbuf.status, 1, N)
            n_active = compact_active!(active_host, st_host, n_active)
        end

        np = 0
        @inbounds for p in 1:N
            if st_host[p] == ST_NEEDS_POLISH
                np += 1
                active_host[np] = Int32(p)
            end
        end
        if np > 0
            copyto!(active_dev, 1, active_host, 1, np)
            launch_kernel!(
                k_polish, active_dev, item_ids_dev, mbuf, dev_H64, dev_H32, params, 1.0e4;
                ndrange = np, workgroupsize = wg,
            )
        end
        launch_kernel!(k_pack, outcomes_dev, mbuf; ndrange = N, workgroupsize = wg)
        synchronize(backend)
        copyto!(outcomes_host, 1, outcomes_dev, 1, N)
        copyto!(x_host, mbuf.x)
        xs = size(x_host, 1) == N ? copy(x_host) : x_host[1:N, :]
        ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings =
            unpack_outcomes_f64(outcomes_host, N)

        if params.extended_precision
            run_extended_polish_batch!(
                DoubleF64, Float64, maker, backend, mbuf.x,
                xs, μs, residuals, conds, statuses, item_ids_host,
                spec, dev_H64, params, wg, 1.0e12,
            )
        end

        batch_prs = HCN.finish_gpu_batch!(
            fallback, pool, work, batch_items,
            xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
            report, stop, windings, spec.subspace,
        )
        append!(out, batch_prs)
        length(batch_prs) < N && break
        lo = hi + 1
    end
    return out
end

function run_gpu_mixed_ops(
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    kind = spec.kind
    if kind == HCN.GPUHomotopyKind.TOTAL_DEGREE
        return run_gpu_mixed_loop(
            make_host_total_degree, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.START_TARGET
        return run_gpu_mixed_loop(
            make_host_start_target, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.PARAMETER
        return run_gpu_mixed_loop(
            make_host_parameter, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.PARAMETER_SWEEP
        return run_gpu_mixed_loop(
            make_host_parameter_sweep, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.SUBSPACE_EXTRINSIC
        return run_gpu_mixed_loop(
            make_host_subspace_extrinsic, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.SUBSPACE_INTRINSIC
        return run_gpu_mixed_loop(
            make_host_subspace_intrinsic, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    else
        # Polyhedral Phase 1 log-time toric homotopy requires FP64 Jacobians; run full FP64+DF64.
        return run_gpu_for_maker(
            make_host_polyhedral, Float64, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    end
end

function run_gpu_mixed(
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    if all_algebraic_spec(spec)
        return run_gpu_mixed_ops(AlgebraicOps, exec, pool, work, spec, idxs, report, stop)
    else
        return run_gpu_mixed_ops(AllOps, exec, pool, work, spec, idxs, report, stop)
    end
end

function run_gpu_precision_ops(
        ::Type{T},
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        T <: AbstractFloat, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    kind = spec.kind
    if kind == HCN.GPUHomotopyKind.TOTAL_DEGREE
        return run_gpu_for_maker(
            make_host_total_degree, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.START_TARGET
        return run_gpu_for_maker(
            make_host_start_target, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.PARAMETER
        return run_gpu_for_maker(
            make_host_parameter, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.PARAMETER_SWEEP
        return run_gpu_for_maker(
            make_host_parameter_sweep, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.SUBSPACE_EXTRINSIC
        return run_gpu_for_maker(
            make_host_subspace_extrinsic, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    elseif kind == HCN.GPUHomotopyKind.SUBSPACE_INTRINSIC
        return run_gpu_for_maker(
            make_host_subspace_intrinsic, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    else
        return run_gpu_for_maker(
            make_host_polyhedral, T, Ops, exec, pool, work, spec, idxs, report, stop,
        )
    end
end

@inline function all_algebraic_spec(spec::HCN.GPUHomotopySpec)::Bool
    return spec.target_jac.algebraic && spec.target_eval.algebraic && spec.start_jac.algebraic
end

function run_gpu_precision(
        ::Type{T},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        T <: AbstractFloat, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    if all_algebraic_spec(spec)
        return run_gpu_precision_ops(T, AlgebraicOps, exec, pool, work, spec, idxs, report, stop)
    else
        return run_gpu_precision_ops(T, AllOps, exec, pool, work, spec, idxs, report, stop)
    end
end

function check_gpu_precision_supported(exec::HCN.GPUExecutor{B})::Nothing where {B <: Backend}
    backend = HCN.gpu_backend(exec)
    prec = HCN.gpu_precision(exec)
    if (prec == HCN.GPUPrecision.FLOAT64 || prec == HCN.GPUPrecision.MIXED) &&
            !backend_supports_float64(backend)
        throw(
            ArgumentError(
                string(
                    "backend ", nameof(typeof(backend)),
                    " does not support Float64. Use `GPUExecutor(backend; precision = GPUPrecision.FLOAT32)` instead.",
                ),
            ),
        )
    end
    return nothing
end

function HCN.map_paths(
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    fallback = HCN.fallback_executor(exec)
    length(idxs) < HCN.min_gpu_paths(exec) &&
        return HCN.map_paths(fallback, pool, work, idxs, report, stop)
    spec = HCN.gpu_homotopy_spec(work)
    spec.kind == HCN.GPUHomotopyKind.UNSUPPORTED &&
        return HCN.map_paths(fallback, pool, work, idxs, report, stop)

    check_gpu_precision_supported(exec)
    prec = HCN.gpu_precision(exec)
    if prec == HCN.GPUPrecision.FLOAT64
        return run_gpu_precision(Float64, exec, pool, work, spec, idxs, report, stop)
    elseif prec == HCN.GPUPrecision.MIXED
        return run_gpu_mixed(exec, pool, work, spec, idxs, report, stop)
    else
        return run_gpu_precision(Float32, exec, pool, work, spec, idxs, report, stop)
    end
end

function HCN.map_paths(
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    ) where {B <: Backend, R, W <: HCN.PathWork{R}, P, S}
    return HCN.map_paths(HCN.fallback_executor(exec), pool, work, idxs, report, stop)
end

# Vector-parameter monodromy wave tracker with double-buffered device workspaces.
struct GPULoopTrackers{
        B <: Backend,
        F <: HCN.AbstractExecutor,
        T <: AbstractFloat,
        DH <: DeviceMonodromyHomotopy{T},
        PF,
        WS <: ReusableBatchWorkspace{T},
    }
    exec::HCN.GPUExecutor{B, F}
    spec::HCN.GPUHomotopySpec
    dev_H::DH
    params::DeviceTrackerParams{T}
    polish::PF
    ws::WS
    ws_alt::WS
end

function HCN.gpu_monodromy_wave_target(trackers::GPULoopTrackers)::Int
    exec = trackers.exec
    return min(max(HCN.min_gpu_paths(exec), 2048), HCN.batch_size(exec))
end

function run_with_gpu_loop_trackers_ops(
        f::FN, ::Type{T}, ::Type{Ops}, exec::HCN.GPUExecutor{B, F}, spec::HCN.GPUHomotopySpec,
    ) where {FN, T <: AbstractFloat, Ops, B <: Backend, F <: HCN.AbstractExecutor}
    backend = HCN.gpu_backend(exec)
    dev_H = adapt(backend, make_host_monodromy(T, Ops, spec))
    params = make_device_params(T, spec.tracker_options, spec.endgame_options)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        T, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    init_cap = min(max(HCN.min_gpu_paths(exec), 1), HCN.batch_size(exec), mem_cap)
    ws = allocate_reusable_workspace(
        backend, T, init_cap, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    ws_alt = allocate_reusable_workspace(
        backend, T, 1, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    if T === Float64
        return f(GPULoopTrackers(exec, spec, dev_H, params, (), ws, ws_alt))
    elseif backend_supports_float64(backend)
        dev_H_f64 = adapt(backend, make_host_monodromy(Float64, Ops, spec))
        params_f64 = make_device_params(Float64, spec.tracker_options, spec.endgame_options)
        return f(GPULoopTrackers(exec, spec, dev_H, params, (dev_H_f64, params_f64), ws, ws_alt))
    else
        return f(GPULoopTrackers(exec, spec, dev_H, params, (), ws, ws_alt))
    end
end

function run_with_gpu_loop_trackers(
        f::FN, ::Type{T}, exec::HCN.GPUExecutor{B, F}, spec::HCN.GPUHomotopySpec,
    ) where {FN, T <: AbstractFloat, B <: Backend, F <: HCN.AbstractExecutor}
    if all_algebraic_spec(spec)
        return run_with_gpu_loop_trackers_ops(f, T, AlgebraicOps, exec, spec)
    else
        return run_with_gpu_loop_trackers_ops(f, T, AllOps, exec, spec)
    end
end

function HCN.with_queue_workers(
        f::FN, exec::HCN.GPUExecutor{B, F}, work::HCN.PathWork, ::Type{J},
    ) where {FN, B <: Backend, F <: HCN.AbstractExecutor, J}
    spec = HCN.gpu_homotopy_spec(work)
    if spec.kind != HCN.GPUHomotopyKind.MONODROMY_LOOP
        return HCN.with_queue_workers(f, HCN.fallback_executor(exec), work, J)
    end
    check_gpu_precision_supported(exec)
    prec = HCN.gpu_precision(exec)
    if prec == HCN.GPUPrecision.FLOAT64 || prec == HCN.GPUPrecision.MIXED
        return run_with_gpu_loop_trackers(f, Float64, exec, spec)
    else
        return run_with_gpu_loop_trackers(f, Float32, exec, spec)
    end
end

function finish_monodromy_f32_wave(
        backend::Backend,
        ws::WS,
        spec::HCN.GPUHomotopySpec,
        ::Tuple{},
        p2s::Matrix{ComplexF64},
        p0s::Matrix{ComplexF64},
        N::Int,
        n::Int,
        wg::Int,
        seg3_started::BitVector,
    ) where {WS <: ReusableBatchWorkspace{Float32}}
    xs, _, ωs, μs, residuals, conds, accs, rejs, statuses, _ = download_f32_batch_full(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
    )
    return (xs, ωs, μs, residuals, conds, accs, rejs, statuses, Int32[])
end

function finish_monodromy_f32_wave(
        backend::Backend,
        ws::WS,
        spec::HCN.GPUHomotopySpec,
        polish::Tuple{DH64, DeviceTrackerParams{Float64}},
        p2s::Matrix{ComplexF64},
        p0s::Matrix{ComplexF64},
        N::Int,
        n::Int,
        wg::Int,
        seg3_started::BitVector,
    ) where {WS <: ReusableBatchWorkspace{Float32}, DH64 <: DeviceMonodromyHomotopy{Float64}}
    dev_H_f64, params_f64 = polish
    xs, ts, ωs, μs, res_host, cond_host, accs, rejs, statuses, _ =
        download_f32_batch_scalars(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, N, n, wg,
    )
    H3_f64 = with_batch_params(dev_H_f64, adapt(backend, p2s), adapt(backend, p0s))
    run_f32_escalation_and_polish!(
        backend, ws.buf, ws.item_ids_host,
        xs, ts, ωs, μs, res_host, cond_host, accs, rejs, statuses,
        spec, H3_f64, params_f64, wg, seg3_started,
    )
    return (xs, ωs, μs, res_host, cond_host, accs, rejs, statuses, Int32[])
end

function run_monodromy_spatial_dedup!(
        backend::Backend,
        buf::BUF,
        N::Int,
        n::Int,
        wg::Int,
    )::Vector{Int32} where {BUF <: PathBatchBuffers}
    N >= 64 || return Int32[]
    table_len = nextpow(2, 4 * N)
    mask = UInt64(table_len - 1)
    table_dev = allocate(backend, Int32, table_len)
    fill!(table_dev, Int32(0))
    dup_of_dev = allocate(backend, Int32, N)
    launch_kernel!(
        gpu_monodromy_hash_claim_kernel!(backend),
        table_dev, dup_of_dev, buf.x, buf.status, Int32(n), mask;
        ndrange = N, workgroupsize = wg,
    )
    launch_kernel!(
        gpu_monodromy_hash_dedup_kernel!(backend),
        dup_of_dev, table_dev, buf.x, buf.status, Int32(n), Int32(N), mask;
        ndrange = N, workgroupsize = wg,
    )
    synchronize(backend)
    return adapt(Array, dup_of_dev)
end

const MONODROMY_CHUNK_STEPS = Int32(128)

function run_gpu_monodromy_wave(
        trackers::GPULoopTrackers{B, F, T},
        ws::WS,
        starts_x::Matrix{ComplexF64},
        p0s::Matrix{ComplexF64},
        p1s::Matrix{ComplexF64},
        p2s::Matrix{ComplexF64},
    ) where {B <: Backend, F <: HCN.AbstractExecutor, T <: AbstractFloat, WS <: ReusableBatchWorkspace{T}}
    exec = trackers.exec
    backend = HCN.gpu_backend(exec)
    spec = trackers.spec
    dev_H = trackers.dev_H
    params = trackers.params
    wg = HCN.workgroup_size(exec)

    N = size(starts_x, 1)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)

    ensure_workspace_capacity!(
        ws, backend, N, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )

    @inbounds for j in 1:n, p in 1:N
        ws.starts_host[p, j] = Complex{T}(starts_x[p, j])
    end
    @inbounds for p in 1:N
        ws.item_ids_host[p] = Int32(p)
    end
    copyto!(ws.buf.x, ws.starts_host)
    copyto!(ws.item_ids_dev, 1, ws.item_ids_host, 1, N)

    d_p0 = adapt(backend, T === Float64 ? p0s : convert_cmat(T, p0s))
    d_p1 = adapt(backend, T === Float64 ? p1s : convert_cmat(T, p1s))
    d_p2 = adapt(backend, T === Float64 ? p2s : convert_cmat(T, p2s))
    H_loop = with_loop_params(dev_H, d_p0, d_p1, d_p2)
    seg_dev = allocate(backend, Int32, N)

    launch_kernel!(
        gpu_monodromy_fused_init_kernel!(backend), seg_dev, ws.buf, H_loop, params;
        ndrange = N, workgroupsize = wg,
    )
    synchronize(backend)
    copyto!(ws.st_host, 1, ws.buf.status, 1, N)
    n_active = collect_active_from_status!(ws.active_host, ws.st_host, N)

    k_fused = gpu_monodromy_fused_chunk_kernel!(backend)
    max_chunks = cld(3 * Int(params.max_steps), Int(MONODROMY_CHUNK_STEPS)) + 2
    for _ in 1:max_chunks
        n_active == 0 && break
        copyto!(ws.active_dev, 1, ws.active_host, 1, n_active)
        launch_kernel!(
            k_fused, ws.active_dev, seg_dev, ws.buf, H_loop, params, MONODROMY_CHUNK_STEPS;
            ndrange = n_active, workgroupsize = wg,
        )
        synchronize(backend)
        copyto!(ws.st_host, 1, ws.buf.status, 1, N)
        n_active = compact_active!(ws.active_host, ws.st_host, n_active)
    end

    if T === Float64
        dup_of = run_monodromy_spatial_dedup!(backend, ws.buf, N, n, wg)
        xs, _, ωs, μs, residuals, conds, accs, rejs, statuses, _ = download_f64_batch(
            backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
        )
        return (xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of)
    else
        seg_host = adapt(Array, seg_dev)
        seg3_started = BitVector(undef, N)
        @inbounds for p in 1:N
            seg3_started[p] = seg_host[p] == Int32(3)
        end
        return finish_monodromy_f32_wave(
            backend, ws, spec, trackers.polish, p2s, p0s, N, n, wg, seg3_started,
        )
    end
end

const MonodromyWaveResult = Tuple{
    Matrix{ComplexF64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64},
    Vector{Int32}, Vector{Int32}, Vector{Int32}, Vector{Int32},
}

function run_monodromy_wave_into!(
        slot::Vector{MonodromyWaveResult},
        trackers::GPULoopTrackers{B, F, T},
        ws::WS,
        starts_x::Matrix{ComplexF64},
        p0s::Matrix{ComplexF64},
        p1s::Matrix{ComplexF64},
        p2s::Matrix{ComplexF64},
    )::Nothing where {
        B <: Backend, F <: HCN.AbstractExecutor, T <: AbstractFloat, WS <: ReusableBatchWorkspace{T},
    }
    slot[1] = run_gpu_monodromy_wave(trackers, ws, starts_x, p0s, p1s, p2s)
    return nothing
end

function spawn_monodromy_wave!(
        slot::Vector{MonodromyWaveResult},
        trackers::GPULoopTrackers{B, F, T},
        ws::WS,
        starts_x::Matrix{ComplexF64},
        p0s::Matrix{ComplexF64},
        p1s::Matrix{ComplexF64},
        p2s::Matrix{ComplexF64},
    )::Task where {
        B <: Backend, F <: HCN.AbstractExecutor, T <: AbstractFloat, WS <: ReusableBatchWorkspace{T},
    }
    return Threads.@spawn run_monodromy_wave_into!(slot, trackers, ws, starts_x, p0s, p1s, p2s)
end

function HCN.map_queue!(
        trackers::GPULoopTrackers{B, F, T},
        pool::HCN.WorkerPool,
        work::W,
        jobs::Vector{J},
        admit::A,
    )::Nothing where {
        B <: Backend, F <: HCN.AbstractExecutor, T <: AbstractFloat,
        R, W <: HCN.PathWork{R}, J, A,
    }
    exec = trackers.exec
    fallback = HCN.fallback_executor(exec)
    spec = trackers.spec
    min_p = HCN.min_gpu_paths(exec)

    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        T, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, 4096)
    can_overlap = Threads.nthreads() > 1

    ws_cur = trackers.ws
    ws_alt = trackers.ws_alt
    prefetch_slot = Vector{MonodromyWaveResult}(undef, 1)
    has_prefetched = false
    prefetched_rng = 1:0
    prefetched_task = @task nothing

    k = 1
    try
        while k <= length(jobs)
            if has_prefetched
                rng = prefetched_rng
                hi = last(rng)
                wait(prefetched_task)
                xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of = prefetch_slot[1]
                has_prefetched = false
                ws_cur, ws_alt = ws_alt, ws_cur

                # Overlap CPU admission of `rng` with GPU execution of the next queued wave.
                next_lo = hi + 1
                if can_overlap && (length(jobs) - next_lo + 1) >= min_p
                    next_hi = min(next_lo + bsize - 1, length(jobs))
                    prefetched_rng = next_lo:next_hi
                    sx, p0s, p1s, p2s = HCN.pack_monodromy_wave(jobs, prefetched_rng, spec)
                    prefetched_task = spawn_monodromy_wave!(
                        prefetch_slot, trackers, ws_alt, sx, p0s, p1s, p2s,
                    )
                    has_prefetched = true
                end

                stopped = HCN.finish_gpu_monodromy_wave!(
                    fallback, pool, work, spec, jobs, rng, admit,
                    xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of,
                )
                if stopped
                    has_prefetched && wait(prefetched_task)
                    return nothing
                end
                k = hi + 1
                continue
            end

            n_avail = length(jobs) - k + 1
            hi = min(k + bsize - 1, length(jobs))
            rng = k:hi
            if n_avail >= min_p
                starts_x, p0s, p1s, p2s = HCN.pack_monodromy_wave(jobs, rng, spec)
                xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of =
                    run_gpu_monodromy_wave(trackers, ws_cur, starts_x, p0s, p1s, p2s)

                next_lo = hi + 1
                if can_overlap && (length(jobs) - next_lo + 1) >= min_p
                    next_hi = min(next_lo + bsize - 1, length(jobs))
                    prefetched_rng = next_lo:next_hi
                    sx2, p0_2, p1_2, p2_2 = HCN.pack_monodromy_wave(jobs, prefetched_rng, spec)
                    prefetched_task = spawn_monodromy_wave!(
                        prefetch_slot, trackers, ws_alt, sx2, p0_2, p1_2, p2_2,
                    )
                    has_prefetched = true
                end

                stopped = HCN.finish_gpu_monodromy_wave!(
                    fallback, pool, work, spec, jobs, rng, admit,
                    xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of,
                )
                if stopped
                    has_prefetched && wait(prefetched_task)
                    return nothing
                end
            else
                N = length(rng)
                stopped = HCN.finish_gpu_monodromy_wave!(
                    fallback, pool, work, spec, jobs, rng, admit,
                    Matrix{ComplexF64}(undef, N, n),
                    Float64[], Float64[], Float64[], Float64[], Int32[], Int32[],
                    fill(ST_RETRY_CPU, N), Int32[],
                )
                stopped && return nothing
            end
            k = hi + 1
        end
    catch
        if has_prefetched
            try
                wait(prefetched_task)
            catch
            end
        end
        rethrow()
    end
    return nothing
end
