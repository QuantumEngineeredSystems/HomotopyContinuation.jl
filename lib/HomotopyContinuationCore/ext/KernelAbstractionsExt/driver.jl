# Bound each kernel launch to avoid OS/driver watchdog resets and allow active-path
# compaction between chunks. Use larger chunks once the active tail shrinks.
const LAUNCH_STEPS_LARGE = Int32(64)
const LAUNCH_STEPS_TAIL = Int32(128)
const TAIL_COMPACT_THRESHOLD = 1024

# Target ~512 MiB maximum per-batch workspace when the user leaves `batch_size` unbounded.
const DEFAULT_BATCH_BYTES = 512 * 1024 * 1024

gpu_slps(spec::HCN.GPUHomotopySpec) = (spec.tracking.target_jac, spec.tracking.target_eval)
gpu_slps(spec::HCN.GPUStartTargetSpec) =
    (spec.tracking.target_jac, spec.tracking.target_eval, spec.start_jac)

uses_work_buffer(::HCN.GPUHomotopySpec)::Bool = false
uses_work_buffer(spec::HCN.GPUTotalDegreeSpec)::Bool = !isempty(spec.rand_perm)
uses_work_buffer(::HCN.GPUStartTargetSpec)::Bool = true
uses_work_buffer(::HCN.GPUIntrinsicSubspaceSpec)::Bool = true

uses_dual_tape(spec::HCN.GPUHomotopySpec)::Bool = spec.tracking.target_eval.np > 0
uses_dual_tape(::HCN.GPUIntrinsicSubspaceSpec)::Bool = true

function batch_buffer_dims(spec::HCN.GPUHomotopySpec)
    tr = spec.tracking
    m_work = max(tr.n, tr.m_target_full, Int(tr.target_jac.n))
    tape_jac_len = maximum(s -> Int(s.tape_len), gpu_slps(spec))
    tape_res_len = Int(tr.target_eval.tape_len)
    return (tr.n, m_work, tape_jac_len, tape_res_len, uses_work_buffer(spec), uses_dual_tape(spec))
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

item_id(::HCN.GPUHomotopySpec, item::Int)::Int = item
item_id(spec::HCN.GPUPolyhedralSpec, item::Int)::Int =
    isempty(spec.selected_idxs) ? item : spec.selected_idxs[item]

endpoint_subspace_args(::HCN.GPUHomotopySpec)::Tuple{} = ()
endpoint_subspace_args(spec::HCN.GPUIntrinsicSubspaceSpec)::Tuple{HCN.GPUSubspaceData} =
    (spec.subspace,)

function pack_starts_soa!(
        starts_soa::Matrix{Complex{T}},
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        items::UnitRange{Int},
    )::Nothing where {T}
    n = spec.tracking.n
    x0_buf = Vector{ComplexF64}(undef, n)
    @inbounds for (p, item) in enumerate(items)
        HCN.fill_work_start!(x0_buf, work, item)
        for i in 1:n
            starts_soa[p, i] = Complex{T}(x0_buf[i])
        end
    end
    return nothing
end

function pack_starts_soa!(
        starts_soa::Matrix{Complex{T}},
        spec::HCN.GPUIntrinsicSubspaceSpec,
        work::HCN.PathWork,
        items::UnitRange{Int},
    )::Nothing where {T}
    n = spec.tracking.n
    γ1 = spec.subspace.γ1
    a0 = spec.subspace.a0
    n_amb = size(γ1, 1)
    x0_buf = Vector{ComplexF64}(undef, n_amb)
    @inbounds for (p, item) in enumerate(items)
        HCN.fill_work_start!(x0_buf, work, item)
        for j in 1:n
            acc = zero(ComplexF64)
            for i in 1:n_amb
                acc += conj(γ1[i, j]) * (x0_buf[i] - a0[i])
            end
            starts_soa[p, j] = Complex{T}(acc)
        end
    end
    return nothing
end

function pack_item_ids!(
        ids::Vector{Int32}, ::HCN.GPUHomotopySpec, items::UnitRange{Int},
    )::Nothing
    @inbounds for p in 1:length(items)
        ids[p] = Int32(p)
    end
    return nothing
end

function pack_item_ids!(
        ids::Vector{Int32},
        spec::Union{HCN.GPUPolyhedralSpec, HCN.GPUParameterSweepSpec},
        items::UnitRange{Int},
    )::Nothing
    @inbounds for (p, item) in enumerate(items)
        ids[p] = Int32(item_id(spec, item))
    end
    return nothing
end

HCN.is_gpu_backend(::Backend)::Bool = true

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

# KernelAbstractions has no local-memory query. Metal lacks Float64 and caps threadgroup
# memory at 32 KiB; among Float64 backends CUDA's 48 KiB static limit is the smallest.
local_memory_budget(backend::Backend)::Int =
    backend_supports_float64(backend) ? 48 * 1024 : 32 * 1024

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
    args = (backend, active_dev, n_active, item_ids_dev, buf, dev_H, params, chunk_steps)
    launched = if 17 <= n <= 32
        launch_coop_chunk!(Val(16), Val(2), Val(32), args...)
    elseif 33 <= n <= 45
        launch_coop_chunk!(Val(32), Val(1), Val(45), args...)
    elseif 46 <= n <= 64
        launch_coop_chunk!(Val(32), Val(1), Val(64), args...)
    elseif 8 <= n <= 16 && n_active <= 512
        launch_coop_chunk!(Val(8), Val(8), Val(16), args...)
    else
        false
    end
    launched || launch_kernel!(
        gpu_track_chunk_kernel!(backend),
        active_dev, item_ids_dev, buf, dev_H, params, chunk_steps;
        ndrange = n_active, workgroupsize = wg,
    )
    return nothing
end

# Launches `G` work-items per path and `P_WG` paths of at most `N_MAX` variables per
# workgroup, unless that tier's local memory exceeds the backend budget.
function launch_coop_chunk!(
        ::Val{G}, ::Val{P_WG}, ::Val{N_MAX},
        backend::Backend,
        active_dev,
        n_active::Int,
        item_ids_dev,
        buf::PathBatchBuffers,
        dev_H::AbstractDeviceHomotopy{T},
        params::DeviceTrackerParams{T},
        chunk_steps::Int32,
    )::Bool where {G, P_WG, N_MAX, T <: AbstractFloat}
    smem_cap = P_WG * N_MAX * N_MAX
    vec_cap = P_WG * N_MAX
    coop_local_memory_bytes(T, smem_cap, vec_cap, P_WG) <= local_memory_budget(backend) ||
        return false
    launch_kernel!(
        gpu_track_chunk_coop_kernel!(backend),
        Val(G), Val(P_WG), Val(smem_cap), Val(vec_cap),
        active_dev, Int32(n_active), item_ids_dev, buf, dev_H, params, chunk_steps;
        ndrange = cld(n_active, P_WG) * P_WG * G, workgroupsize = P_WG * G,
    )
    return true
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
        buf,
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
        backend::Backend, buf, outcomes_dev,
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

function download_f64_batch_fresh(backend::Backend, buf::PathBatchBuffers, N::Int, wg::Int)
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
        spec::HCN.GPUHomotopySpec,
        report::P,
        stop::S,
    )::Nothing where {W <: HCN.PathWork{HCN.PathResult}, P, S}
    slot[1] = HCN.finish_gpu_batch!(
        fallback, pool, work, batch_items,
        xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
        report, stop, windings, endpoint_subspace_args(spec)...,
    )
    return nothing
end

# Unified batch driver for FLOAT64, FLOAT32, and MIXED precision with double-buffered
# CPU finishing / GPU tracking overlap when no early-stop callback is present.
function run_gpu_batch_loop(
        ws::ReusableBatchWorkspace{T},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        dev_H::DH,
        params::DeviceTrackerParams{T},
        aux::AUX,
        idxs::UnitRange{Int},
        bsize::Int,
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {
        T <: AbstractFloat, B <: Backend, DH <: AbstractDeviceHomotopy{T},
        AUX, W <: HCN.PathWork{HCN.PathResult}, P, S,
    }
    backend = HCN.gpu_backend(exec)
    fallback = HCN.fallback_executor(exec)
    wg = HCN.workgroup_size(exec)

    out = HCN.PathResult[]
    sizehint!(out, length(idxs))
    dev_starts = prepare_device_product_starts(backend, T, spec, work)
    lo = first(idxs)
    last_idx = last(idxs)

    overlap = !HCN.has_early_stop(stop) && bsize < length(idxs) && Threads.nthreads() > 1
    if !overlap
        while lo <= last_idx
            hi = min(lo + bsize - 1, last_idx)
            batch_items = lo:hi
            xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = run_gpu_batch!(
                ws, backend, spec, work, dev_H, params, aux, batch_items, wg, dev_starts,
            )
            batch_prs = HCN.finish_gpu_batch!(
                fallback, pool, work, batch_items,
                xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
                report, stop, windings, endpoint_subspace_args(spec)...,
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
                ws, backend, spec, work, dev_H, params, aux, batch_items, wg, dev_starts,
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
                    spec, report, stop,
                )
                has_pending = true
            else
                batch_prs = HCN.finish_gpu_batch!(
                    fallback, pool, work, batch_items,
                    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
                    report, stop, windings, endpoint_subspace_args(spec)...,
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

function run_gpu_standard(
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
    backend = HCN.gpu_backend(exec)
    tr = spec.tracking
    dev_H = adapt(backend, device_homotopy(T, Ops, spec))
    params = make_device_params(T, tr.tracker_options, tr.endgame_options)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        T, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    ws = allocate_reusable_workspace(
        backend, T, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    if T === Float64
        return run_gpu_batch_loop(
            ws, exec, pool, work, spec, dev_H, params, (), idxs, bsize, report, stop,
        )
    elseif backend_supports_float64(backend)
        dev_H_f64 = adapt(backend, device_homotopy(Float64, Ops, spec))
        params_f64 = make_device_params(Float64, tr.tracker_options, tr.endgame_options)
        return run_gpu_batch_loop(
            ws, exec, pool, work, spec, dev_H, params, (dev_H_f64, params_f64),
            idxs, bsize, report, stop,
        )
    else
        return run_gpu_batch_loop(
            ws, exec, pool, work, spec, dev_H, params, (), idxs, bsize, report, stop,
        )
    end
end

function run_gpu_mixed(
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    backend = HCN.gpu_backend(exec)
    tr = spec.tracking
    dev_H64 = adapt(backend, device_homotopy(Float64, Ops, spec))
    dev_H32 = adapt(backend, device_homotopy(Float32, Ops, spec))
    params = make_device_params(Float64, tr.tracker_options, tr.endgame_options)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        Float64, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    ws = allocate_mixed_workspace(
        backend, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    return run_gpu_batch_loop(
        ws, exec, pool, work, spec, dev_H64, params, dev_H32, idxs, bsize, report, stop,
    )
end

# Polyhedral Phase 1 log-time toric homotopy requires FP64 Jacobians; run full FP64+DF64.
function run_gpu_mixed(
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUPolyhedralSpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    return run_gpu_standard(Float64, Ops, exec, pool, work, spec, idxs, report, stop)
end

all_algebraic_spec(spec::HCN.GPUHomotopySpec)::Bool = all(s -> s.algebraic, gpu_slps(spec))

function run_gpu_ops(
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    prec = HCN.gpu_precision(exec)
    if prec == HCN.GPUPrecision.FLOAT64
        return run_gpu_standard(Float64, Ops, exec, pool, work, spec, idxs, report, stop)
    elseif prec == HCN.GPUPrecision.MIXED
        return run_gpu_mixed(Ops, exec, pool, work, spec, idxs, report, stop)
    else
        return run_gpu_standard(Float32, Ops, exec, pool, work, spec, idxs, report, stop)
    end
end

function run_gpu_spec(
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    check_gpu_precision_supported(exec)
    if all_algebraic_spec(spec)
        return run_gpu_ops(AlgebraicOps, exec, pool, work, spec, idxs, report, stop)
    else
        return run_gpu_ops(AllOps, exec, pool, work, spec, idxs, report, stop)
    end
end

function run_gpu_spec(
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        ::HCN.GPUUnsupportedSpec,
        idxs::UnitRange{Int},
        report::P,
        stop::S,
    )::Vector{HCN.PathResult} where {B <: Backend, W <: HCN.PathWork{HCN.PathResult}, P, S}
    return HCN.map_paths(HCN.fallback_executor(exec), pool, work, idxs, report, stop)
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
    length(idxs) < HCN.min_gpu_paths(exec) &&
        return HCN.map_paths(HCN.fallback_executor(exec), pool, work, idxs, report, stop)
    return HCN.gpu_homotopy_spec(work) do spec
        run_gpu_spec(exec, pool, work, spec, idxs, report, stop)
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

function run_gpu_batch_loop_view!(
        f::F,
        make_state::G,
        ws::ReusableBatchWorkspace{T},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        dev_H::DH,
        params::DeviceTrackerParams{T},
        aux::AUX,
        idxs::UnitRange{Int},
        bsize::Int,
        item_offset::Int = 0,
    )::Nothing where {
        F, G, T <: AbstractFloat, B <: Backend, DH <: AbstractDeviceHomotopy{T},
        AUX, W <: HCN.PathWork{HCN.PathResult},
    }
    backend = HCN.gpu_backend(exec)
    wg = HCN.workgroup_size(exec)
    user_state = make_state()
    dev_starts = prepare_device_product_starts(backend, T, spec, work)
    lo = first(idxs)
    last_idx = last(idxs)
    while lo <= last_idx
        hi = min(lo + bsize - 1, last_idx)
        batch_items = lo:hi
        xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = run_gpu_batch!(
            ws, backend, spec, work, dev_H, params, aux, batch_items, wg, dev_starts,
        )
        HCN.finish_gpu_batch_view!(
            f, user_state, pool, work, batch_items,
            xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses,
            windings, item_offset, endpoint_subspace_args(spec)...,
        )
        lo = hi + 1
    end
    return nothing
end

function run_gpu_standard_view!(
        f::F,
        make_state::G,
        ::Type{T},
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        item_offset::Int = 0,
    )::Nothing where {F, G, T <: AbstractFloat, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}}
    backend = HCN.gpu_backend(exec)
    tr = spec.tracking
    dev_H = adapt(backend, device_homotopy(T, Ops, spec))
    params = make_device_params(T, tr.tracker_options, tr.endgame_options)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        T, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    ws = allocate_reusable_workspace(
        backend, T, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    if T === Float64
        run_gpu_batch_loop_view!(
            f, make_state, ws, exec, pool, work, spec, dev_H, params, (), idxs, bsize,
            item_offset,
        )
    elseif backend_supports_float64(backend)
        dev_H_f64 = adapt(backend, device_homotopy(Float64, Ops, spec))
        params_f64 = make_device_params(Float64, tr.tracker_options, tr.endgame_options)
        run_gpu_batch_loop_view!(
            f, make_state, ws, exec, pool, work, spec, dev_H, params,
            (dev_H_f64, params_f64), idxs, bsize, item_offset,
        )
    else
        run_gpu_batch_loop_view!(
            f, make_state, ws, exec, pool, work, spec, dev_H, params, (), idxs, bsize,
            item_offset,
        )
    end
    return nothing
end

function run_gpu_mixed_view!(
        f::F,
        make_state::G,
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        item_offset::Int = 0,
    )::Nothing where {F, G, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}}
    backend = HCN.gpu_backend(exec)
    tr = spec.tracking
    dev_H64 = adapt(backend, device_homotopy(Float64, Ops, spec))
    dev_H32 = adapt(backend, device_homotopy(Float32, Ops, spec))
    params = make_device_params(Float64, tr.tracker_options, tr.endgame_options)
    n, m_work, tape_jac_len, tape_res_len, need_work, need_dual = batch_buffer_dims(spec)
    mem_cap = default_batch_cap(
        Float64, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    bsize = min(HCN.batch_size(exec), mem_cap, length(idxs))
    ws = allocate_mixed_workspace(
        backend, bsize, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    run_gpu_batch_loop_view!(
        f, make_state, ws, exec, pool, work, spec, dev_H64, params, dev_H32, idxs, bsize,
        item_offset,
    )
    return nothing
end

function run_gpu_mixed_view!(
        f::F,
        make_state::G,
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUPolyhedralSpec,
        idxs::UnitRange{Int},
        item_offset::Int = 0,
    )::Nothing where {F, G, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}}
    run_gpu_standard_view!(
        f, make_state, Float64, Ops, exec, pool, work, spec, idxs, item_offset,
    )
    return nothing
end

function run_gpu_ops_view!(
        f::F,
        make_state::G,
        ::Type{Ops},
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        item_offset::Int = 0,
    )::Nothing where {F, G, Ops, B <: Backend, W <: HCN.PathWork{HCN.PathResult}}
    prec = HCN.gpu_precision(exec)
    if prec == HCN.GPUPrecision.FLOAT64
        run_gpu_standard_view!(
            f, make_state, Float64, Ops, exec, pool, work, spec, idxs, item_offset,
        )
    elseif prec == HCN.GPUPrecision.MIXED
        run_gpu_mixed_view!(f, make_state, Ops, exec, pool, work, spec, idxs, item_offset)
    else
        run_gpu_standard_view!(
            f, make_state, Float32, Ops, exec, pool, work, spec, idxs, item_offset,
        )
    end
    return nothing
end

function run_gpu_spec_view!(
        f::F,
        make_state::G,
        exec::HCN.GPUExecutor{B},
        pool::HCN.WorkerPool,
        work::W,
        spec::HCN.GPUHomotopySpec,
        idxs::UnitRange{Int},
        item_offset::Int = 0,
    )::Nothing where {F, G, B <: Backend, W <: HCN.PathWork{HCN.PathResult}}
    check_gpu_precision_supported(exec)
    if all_algebraic_spec(spec)
        run_gpu_ops_view!(
            f, make_state, AlgebraicOps, exec, pool, work, spec, idxs, item_offset,
        )
    else
        run_gpu_ops_view!(
            f, make_state, AllOps, exec, pool, work, spec, idxs, item_offset,
        )
    end
    return nothing
end

function HCN.replay_paths_view(
        f::F,
        make_state::G,
        ri::HCN.ResultIterator,
        range::UnitRange{Int},
        exec::HCN.GPUExecutor{B},
    )::Nothing where {F, G, B <: Backend}
    fallback = HCN.fallback_executor(exec)
    length(range) < HCN.min_gpu_paths(exec) &&
        return HCN.replay_paths_view(f, make_state, ri, range, fallback)
    plan, workers = ri.cache.plan, ri.cache.workers
    all_selected = count(ri.mask) == length(ri.mask)
    if all_selected
        HCN.gpu_homotopy_spec(plan) do spec
            if spec isa HCN.GPUUnsupportedSpec
                HCN.replay_paths_view(f, make_state, ri, range, fallback)
            else
                run_gpu_spec_view!(f, make_state, exec, workers, plan, spec, range, 0)
            end
        end
    else
        idxs = findall(ri.mask)[range]
        offset = first(range) - 1
        work = HCN.SelectedPaths(plan, idxs)
        HCN.gpu_homotopy_spec(work) do spec
            if spec isa HCN.GPUUnsupportedSpec
                HCN.replay_paths_view(f, make_state, ri, range, fallback)
            else
                run_gpu_spec_view!(
                    f, make_state, exec, workers, work, spec, 1:length(idxs), offset,
                )
            end
        end
    end
    return nothing
end
