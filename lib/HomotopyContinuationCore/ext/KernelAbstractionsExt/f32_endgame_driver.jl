# Allocates nothing when no path remains in `ST_NEEDS_POLISH`.
function run_extended_polish_batch!(
        ::Type{TE},
        ::Type{TL},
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
        params::DeviceTrackerParams{TL},
        wg::Int,
        max_cond::TL,
    )::Nothing where {TE <: AbstractFloat, TL <: AbstractFloat}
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
    dev_H_ext = adapt(backend, device_homotopy(TE, AlgebraicOps, spec))
    ext_ids_dev = adapt(backend, ext_ids)
    ext_item_ids_dev = adapt(backend, ext_item_ids)

    launch_kernel!(
        gpu_gather_to_extended_kernel!(backend), ext_ids_dev, x_src_dev, ebuf, Int32(n), TE;
        ndrange = n_ext, workgroupsize = wg,
    )
    launch_kernel!(
        gpu_polish_extended_kernel!(backend),
        ext_item_ids_dev, ebuf, dev_H_ext, dev_H_lo, params, max_cond;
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
            μ_host[p] = max(eacc[k], eps(Float64))
            res_host[p] = eres[k]
            cond_host[p] = econd[k]
            st_host[p] = ST_CONVERGED
        end
    end
    return nothing
end

# Compacted on-device Cauchy circle endgame + LVZ corank-1 deflation for paths that
# paused inside the endgame region (`0 < t <= endgame_start`).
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
            st_host[p] =
                (st64_out[k] == ST_CONVERGED || st64_out[k] == ST_AT_INFINITY) ?
                st64_out[k] : ST_RETRY_CPU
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
                st_host[p] = ST_RETRY_CPU
            end
        end
    end
    return nothing
end

run_f32_polyhedral_retries!(
    ::Backend, ::HCN.GPUHomotopySpec, ::HCN.PathWork, ::UnitRange{Int}, ::Vector{Int32},
    ::Matrix{ComplexF64}, ::Vector{Float64}, ::Vector{Float64}, ::Vector{Float64},
    ::Vector{Float64}, ::Vector{Float64}, ::Vector{Int32}, ::Vector{Int32},
    ::Vector{Int32}, ::AbstractDeviceHomotopy{Float64}, ::DeviceTrackerParams{Float64},
    ::Int,
)::Nothing = nothing

function run_f32_polyhedral_retries!(
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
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
    @inbounds for (k, item) in enumerate(retry_items)
        x0 = HCN.work_start_solution(work, item)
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
        dev_H_f32::AbstractDeviceHomotopy{Float32},
        params_f32::DeviceTrackerParams{Float32},
        ws::ReusableBatchWorkspace{Float32},
        items::UnitRange{Int},
        spec::HCN.GPUHomotopySpec,
        ::HCN.PathWork,
        ::Tuple{},
        N::Int,
        n::Int,
        wg::Int,
    )
    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = download_f32_batch_full(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
    )
    run_extended_polish_batch!(
        DoubleF32, Float32, backend, ws.buf.x,
        xs, μs, residuals, conds, statuses, ws.item_ids_host,
        spec, dev_H_f32, params_f32, wg, 1.0f5,
    )
    return (xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings)
end

function finish_f32_batch(
        backend::Backend,
        ::AbstractDeviceHomotopy{Float32},
        ::DeviceTrackerParams{Float32},
        ws::ReusableBatchWorkspace{Float32},
        items::UnitRange{Int},
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        polish::Tuple{DH64, DeviceTrackerParams{Float64}},
        N::Int,
        n::Int,
        wg::Int,
    ) where {DH64 <: AbstractDeviceHomotopy{Float64}}
    dev_H_f64, params_f64 = polish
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
        backend, spec, work, items, ws.item_ids_host,
        xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out,
        dev_H_f64, params_f64, wg,
    )
    return (xs_f64, t_host, ω_host, μ_host, res_host, cond_host, acc_host, rej_host, st_out, wind_out)
end

function prepare_device_product_starts(
        backend::Backend,
        ::Type{T},
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
    ) where {T <: AbstractFloat}
    if work isa HCN.TrackingPlan{<:HCN.PathRoute, Vector{ComplexF64}, HCN.CartesianProductStarts} &&
            !(spec isa HCN.GPUIntrinsicSubspaceSpec)
        return adapt(backend, make_host_product_starts(T, work.starts))
    end
    return nothing
end

function load_batch_starts!(
        backend::Backend,
        ws::ReusableBatchWorkspace{T},
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        items::UnitRange{Int},
        wg::Int,
        dev_starts = nothing,
    )::Nothing where {T <: AbstractFloat}
    N = length(items)
    pack_item_ids!(ws.item_ids_host, spec, items)
    copyto!(ws.item_ids_dev, 1, ws.item_ids_host, 1, N)
    if dev_starts !== nothing
        launch_kernel!(
            gpu_product_init_kernel!(backend), ws.buf.x, dev_starts, Int64(first(items));
            ndrange = N, workgroupsize = wg,
        )
    else
        pack_starts_soa!(ws.starts_host, spec, work, items)
        copyto!(ws.buf.x, ws.starts_host)
    end
    return nothing
end

function run_gpu_batch!(
        ws::ReusableBatchWorkspace{Float64, BUF},
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        dev_H::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64},
        ::Tuple{},
        items::UnitRange{Int},
        wg::Int,
        dev_starts = nothing,
    ) where {BUF <: PathBatchBuffers}
    N = length(items)
    load_batch_starts!(backend, ws, spec, work, items, wg, dev_starts)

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
            DoubleF64, Float64, backend, ws.buf.x,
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

function run_gpu_batch!(
        ws::ReusableBatchWorkspace{Float32, BUF},
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        dev_H::AbstractDeviceHomotopy{Float32},
        params::DeviceTrackerParams{Float32},
        polish::PF,
        items::UnitRange{Int},
        wg::Int,
        dev_starts = nothing,
    ) where {BUF <: PathBatchBuffers, PF}
    N = length(items)
    load_batch_starts!(backend, ws, spec, work, items, wg, dev_starts)

    run_phase_bulk!(
        backend, ws.buf, ws.item_ids_dev, ws.st_host, ws.active_host, ws.active_dev,
        dev_H, params, N, wg,
    )
    return finish_f32_batch(backend, dev_H, params, ws, items, spec, work, polish, N, spec.tracking.n, wg)
end

function run_gpu_batch!(
        ws::ReusableBatchWorkspace{Float64, BUF},
        backend::Backend,
        spec::HCN.GPUHomotopySpec,
        work::HCN.PathWork,
        dev_H64::AbstractDeviceHomotopy{Float64},
        params::DeviceTrackerParams{Float64},
        dev_H32::AbstractDeviceHomotopy{Float32},
        items::UnitRange{Int},
        wg::Int,
        dev_starts = nothing,
    ) where {BUF <: MixedBatchBuffers}
    N = length(items)
    load_batch_starts!(backend, ws, spec, work, items, wg, dev_starts)

    launch_kernel!(
        gpu_mixed_init_kernel!(backend),
        ws.item_ids_dev, ws.buf, dev_H64, dev_H32, params, true, ST_HANDOFF;
        ndrange = N, workgroupsize = wg,
    )
    synchronize(backend)
    copyto!(ws.st_host, 1, ws.buf.status, 1, N)
    n_active = collect_active_from_status!(ws.active_host, ws.st_host, N)
    k_chunk = gpu_mixed_chunk_kernel!(backend)
    max_chunks = cld(Int(params.max_steps), Int(LAUNCH_STEPS_LARGE)) + 1
    for _ in 1:max_chunks
        n_active == 0 && break
        copyto!(ws.active_dev, 1, ws.active_host, 1, n_active)
        chunk_steps = n_active > TAIL_COMPACT_THRESHOLD ? LAUNCH_STEPS_LARGE : LAUNCH_STEPS_TAIL
        launch_kernel!(
            k_chunk, ws.active_dev, ws.item_ids_dev, ws.buf, dev_H64, dev_H32, params, chunk_steps;
            ndrange = n_active, workgroupsize = wg,
        )
        synchronize(backend)
        copyto!(ws.st_host, 1, ws.buf.status, 1, N)
        n_active = compact_active!(ws.active_host, ws.st_host, n_active)
    end

    np = 0
    @inbounds for p in 1:N
        if ws.st_host[p] == ST_NEEDS_POLISH
            np += 1
            ws.active_host[np] = Int32(p)
        end
    end
    if np > 0
        copyto!(ws.active_dev, 1, ws.active_host, 1, np)
        launch_kernel!(
            gpu_polish_mixed_inplace_kernel!(backend),
            ws.active_dev, ws.item_ids_dev, ws.buf, dev_H64, dev_H32, params, 1.0e4;
            ndrange = np, workgroupsize = wg,
        )
    end
    xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings = download_f64_batch(
        backend, ws.buf, ws.outcomes_dev, ws.outcomes_host, ws.x_host, N, wg,
    )
    if params.extended_precision
        run_extended_polish_batch!(
            DoubleF64, Float64, backend, ws.buf.x,
            xs, μs, residuals, conds, statuses, ws.item_ids_host,
            spec, dev_H64, params, wg, 1.0e12,
        )
    end
    return (xs, ts, ωs, μs, residuals, conds, accs, rejs, statuses, windings)
end
