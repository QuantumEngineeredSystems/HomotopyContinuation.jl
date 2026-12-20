function gpu_homotopy_spec(
        f::F, work::LoopWork{<:MonodromyBuilder{S, Vector{ComplexF64}}},
    ) where {F, S}
    b = work.builder
    return gpu_monodromy_spec(
        f, system_evaluator(b.system), b.chart, b.tracker_options, MONODROMY_ENDGAME,
    )
end

# Coalesced SoA layout: starts_x is (N, n) and p0s/p1s/p2s are (N, np) so adjacent GPU
# lanes read adjacent parameter entries when loading p[lane, i].
function pack_monodromy_wave(
        jobs::Vector{MonodromyJob{Vector{ComplexF64}}},
        rng::UnitRange{Int},
        spec::GPUMonodromyLoopSpec,
    )::Tuple{Matrix{ComplexF64}, Matrix{ComplexF64}, Matrix{ComplexF64}, Matrix{ComplexF64}}
    N = length(rng)
    n = spec.tracking.n
    np = Int(spec.tracking.target_jac.np)
    starts_x = Matrix{ComplexF64}(undef, N, n)
    p0s = Matrix{ComplexF64}(undef, N, np)
    p1s = Matrix{ComplexF64}(undef, N, np)
    p2s = Matrix{ComplexF64}(undef, N, np)
    has_chart = !isempty(spec.chart)
    xbuf = has_chart ? Vector{ComplexF64}(undef, n) : ComplexF64[]
    @inbounds for (k, jidx) in enumerate(rng)
        job = jobs[jidx]
        if has_chart
            copyto!(xbuf, job.x)
            on_chart!(xbuf, spec.chart)
            for i in 1:n
                starts_x[k, i] = xbuf[i]
            end
        else
            for i in 1:n
                starts_x[k, i] = job.x[i]
            end
        end
        lp = job.loop
        for i in 1:np
            p0s[k, i] = lp.p[i]
            p1s[k, i] = lp.p₁[i]
            p2s[k, i] = lp.p₂[i]
        end
    end
    return (starts_x, p0s, p1s, p2s)
end

struct GPUMonodromyFallbackWork{W <: PathWork{MonodromyJobResult}} <: PathWork{MonodromyJobResult}
    work::W
    jobs::Vector{MonodromyJob{Vector{ComplexF64}}}
    fallback_idxs::Vector{Int}
end

path_worker(fw::GPUMonodromyFallbackWork) = path_worker(fw.work)
(fw::GPUMonodromyFallbackWork)(ws, k::Int)::MonodromyJobResult =
    fw.work(ws, fw.jobs[fw.fallback_idxs[k]])

function finish_gpu_monodromy_wave!(
        fallback::AbstractExecutor,
        pool::WorkerPool,
        work::W,
        spec::GPUMonodromyLoopSpec,
        jobs::Vector{MonodromyJob{Vector{ComplexF64}}},
        rng::UnitRange{Int},
        admit::A,
        xs::Matrix{ComplexF64},
        ωs::Vector{Float64},
        μs::Vector{Float64},
        residuals::Vector{Float64},
        conds::Vector{Float64},
        accs::Vector{Int32},
        rejs::Vector{Int32},
        statuses::Vector{Int32},
        dup_of::Vector{Int32},
    )::Bool where {W <: PathWork{MonodromyJobResult}, A}
    N = length(rng)
    n = spec.tracking.n
    st_conv = Int32(GPUPathStatus.CONVERGED)
    fallback_local = Int[]
    fallback_global = Int[]
    @inbounds for (k, jidx) in enumerate(rng)
        ok = statuses[k] == st_conv
        if ok
            for i in 1:n
                if !isfinite(xs[k, i])
                    ok = false
                    break
                end
            end
        end
        if !ok
            push!(fallback_local, k)
            push!(fallback_global, jidx)
        end
    end

    fb_results = if isempty(fallback_global)
        MonodromyJobResult[]
    else
        fw = GPUMonodromyFallbackWork(work, jobs, fallback_global)
        map_paths(fallback, pool, fw, 1:length(fallback_global))
    end

    has_chart = !isempty(spec.chart)
    n_fb = length(fallback_local)
    use_fast_dup = admit isa LoopAdmission && admit.MS isa HeuristicMonodromySolver &&
        length(dup_of) == N
    local_slot = use_fast_dup ? zeros(Int, N) : Int[]

    return with_worker_state(pool, work) do ws
        fb_pos = 1
        @inbounds for (k, jidx) in enumerate(rng)
            is_fb = fb_pos <= n_fb && fallback_local[fb_pos] == k
            if !is_fb && use_fast_dup
                owner = Int(dup_of[k])
                if owner > 0 && local_slot[owner] != 0
                    slot = local_slot[owner]
                    local_slot[k] = slot
                    admit_known_duplicate!(admit, jidx, jobs[jidx], slot) && return true
                    continue
                end
            end
            res = if is_fb
                r = fb_results[fb_pos]
                fb_pos += 1
                r
            else
                job = jobs[jidx]
                x = Vector{ComplexF64}(undef, n)
                for i in 1:n
                    x[i] = xs[k, i]
                end
                has_chart && on_chart!(x, spec.chart)
                res_k = isempty(residuals) ? NaN : residuals[k]
                cond_k = isempty(conds) ? NaN : conds[k]
                # Device-polished ComplexF64 endpoints already verified residual and
                # condition at the base parameters, so CPU `track_start!` is redundant.
                is_val = isfinite(res_k) && res_k <= 1.0e-10 &&
                    isfinite(cond_k) && cond_k <= 1.0e6
                MonodromyJobResult(
                    job.id, job.loop_id, true, false,
                    x, μs[k], ωs[k], μs[k], res_k, cond_k,
                    Int(accs[k]), Int(rejs[k]), 0, false, is_val,
                    EMPTY_TRACE_COLUMNS,
                )
            end
            stopped = admit(ws, jidx, res)::Bool
            if use_fast_dup && !is_fb
                slot = admit.last_slot
                if slot > 0
                    local_slot[k] = slot
                    owner = Int(dup_of[k])
                    if owner > 0 && local_slot[owner] == 0
                        local_slot[owner] = slot
                    end
                end
            end
            stopped && return true
        end
        return false
    end
end
