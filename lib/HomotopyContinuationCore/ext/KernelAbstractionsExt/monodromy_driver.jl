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
    spec::HCN.GPUMonodromyLoopSpec
    dev_H::DH
    params::DeviceTrackerParams{T}
    polish::PF
    ws::WS
    ws_alt::WS
end

const MONODROMY_CHUNK_STEPS = Int32(128)

const MonodromyWaveResult = Tuple{
    Matrix{ComplexF64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64},
    Vector{Int32}, Vector{Int32}, Vector{Int32}, Vector{Int32},
}

function HCN.gpu_monodromy_wave_target(trackers::GPULoopTrackers)::Int
    exec = trackers.exec
    return min(max(HCN.min_gpu_paths(exec), 2048), HCN.batch_size(exec))
end

function run_with_gpu_loop_trackers_ops(
        f::FN, ::Type{T}, ::Type{Ops}, exec::HCN.GPUExecutor{B, F}, spec::HCN.GPUMonodromyLoopSpec,
    ) where {FN, T <: AbstractFloat, Ops, B <: Backend, F <: HCN.AbstractExecutor}
    backend = HCN.gpu_backend(exec)
    dev_H = adapt(backend, device_homotopy(T, Ops, spec))
    params = make_device_params(T, spec.tracking.tracker_options, spec.tracking.endgame_options)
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
        dev_H_f64 = adapt(backend, device_homotopy(Float64, Ops, spec))
        params_f64 = make_device_params(Float64, spec.tracking.tracker_options, spec.tracking.endgame_options)
        return f(GPULoopTrackers(exec, spec, dev_H, params, (dev_H_f64, params_f64), ws, ws_alt))
    else
        return f(GPULoopTrackers(exec, spec, dev_H, params, (), ws, ws_alt))
    end
end

function run_with_gpu_loop_trackers(
        f::FN, ::Type{T}, exec::HCN.GPUExecutor{B, F}, spec::HCN.GPUMonodromyLoopSpec,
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
    return HCN.gpu_homotopy_spec(work) do spec
        with_gpu_queue_workers(f, exec, work, J, spec)
    end
end

function with_gpu_queue_workers(
        f::FN, exec::HCN.GPUExecutor{B, F}, work::HCN.PathWork, ::Type{J},
        ::HCN.GPUHomotopySpec,
    ) where {FN, B <: Backend, F <: HCN.AbstractExecutor, J}
    return HCN.with_queue_workers(f, HCN.fallback_executor(exec), work, J)
end

function with_gpu_queue_workers(
        f::FN, exec::HCN.GPUExecutor{B, F}, ::HCN.PathWork, ::Type{J},
        spec::HCN.GPUMonodromyLoopSpec,
    ) where {FN, B <: Backend, F <: HCN.AbstractExecutor, J}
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
        backend::Backend, buf::PathBatchBuffers, N::Int, n::Int, wg::Int,
    )::Vector{Int32}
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
            if !has_prefetched && (length(jobs) - k + 1) < min_p
                hi = min(k + bsize - 1, length(jobs))
                rng = k:hi
                N = length(rng)
                stopped = HCN.finish_gpu_monodromy_wave!(
                    fallback, pool, work, spec, jobs, rng, admit,
                    Matrix{ComplexF64}(undef, N, n),
                    Float64[], Float64[], Float64[], Float64[], Int32[], Int32[],
                    fill(ST_RETRY_CPU, N), Int32[],
                )
                stopped && return nothing
                k = hi + 1
                continue
            end

            if has_prefetched
                rng = prefetched_rng
                wait(prefetched_task)
                xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of = prefetch_slot[1]
                has_prefetched = false
                ws_cur, ws_alt = ws_alt, ws_cur
            else
                hi = min(k + bsize - 1, length(jobs))
                rng = k:hi
                sx, p0s, p1s, p2s = HCN.pack_monodromy_wave(jobs, rng, spec)
                xs, ωs, μs, residuals, conds, accs, rejs, statuses, dup_of =
                    run_gpu_monodromy_wave(trackers, ws_cur, sx, p0s, p1s, p2s)
            end
            hi = last(rng)

            # Overlap CPU admission of `rng` with GPU execution of the next queued wave.
            next_lo = hi + 1
            if can_overlap && (length(jobs) - next_lo + 1) >= min_p
                next_hi = min(next_lo + bsize - 1, length(jobs))
                prefetched_rng = next_lo:next_hi
                sx_n, p0_n, p1_n, p2_n = HCN.pack_monodromy_wave(jobs, prefetched_rng, spec)
                prefetched_task = spawn_monodromy_wave!(
                    prefetch_slot, trackers, ws_alt, sx_n, p0_n, p1_n, p2_n,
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
