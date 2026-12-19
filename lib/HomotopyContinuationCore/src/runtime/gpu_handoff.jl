"""
    gpu_start_point(start) -> Vector{ComplexF64}

Extract the coordinate vector from a start-solution entry of a [`TrackingPlan`](@ref).
"""
@inline gpu_start_point(x::Vector{ComplexF64})::Vector{ComplexF64} = x

@inline work_start_solution(plan::TrackingPlan, i::Int)::Vector{ComplexF64} =
    gpu_start_point(plan.starts[i])
@inline work_start_solution(w::SelectedPaths, k::Int)::Vector{ComplexF64} =
    gpu_start_point(w.plan.starts[w.idxs[k]])
@inline work_start_solution(w::SweepWork, f::Int)::Vector{ComplexF64} =
    gpu_start_point(w.plan.starts[fldmod1(f, w.npaths)[2]])

@inline work_path_number(::TrackingPlan, i::Int)::Int = i
@inline work_path_number(w::SelectedPaths, k::Int)::Int = w.idxs[k]
@inline work_path_number(w::SweepWork, f::Int)::Int = fldmod1(f, w.npaths)[2]

@inline work_projective_groups(plan::TrackingPlan)::Vector{Vector{Int}} =
    plan.projective_groups
@inline work_projective_groups(w::SelectedPaths)::Vector{Vector{Int}} =
    w.plan.projective_groups
@inline work_projective_groups(w::SweepWork)::Vector{Vector{Int}} = w.plan.projective_groups

"""
    extract_endgame_tracker(worker) -> EndgameTracker

Extract the [`EndgameTracker`](@ref) held by a worker state for CPU handoff from
[`GPUExecutor`](@ref).
"""
@inline extract_endgame_tracker(eg::EndgameTracker)::EndgameTracker = eg
@inline extract_endgame_tracker(ws::AmbientWorkerState)::EndgameTracker = ws.tracker
@inline extract_endgame_tracker(ws::SubspaceTracker)::EndgameTracker = ws.tracker
@inline extract_endgame_tracker(st::SweepState)::EndgameTracker =
    extract_endgame_tracker(st.worker)

@inline finalize_gpu_handoff_result(::Any, pr::PathResult)::PathResult = pr
@inline finalize_gpu_handoff_result(ws::SubspaceTracker, pr::PathResult)::PathResult =
    ws.coords == SubspaceCoords.INTRINSIC ? to_ambient(pr, ws.intrinsic) : pr

function subspace_endpoint_to_ambient(
        sub::GPUSubspaceData, u::Vector{ComplexF64}, t::Float64,
    )::Vector{ComplexF64}
    sub.intrinsic || return u
    n_amb, d = size(sub.Q_cos)
    x = Vector{ComplexF64}(undef, n_amb)
    if t == 0.0
        @inbounds for i in 1:n_amb
            acc = sub.b0[i]
            for j in 1:d
                acc += sub.Q_cos[i, j] * u[j]
            end
            x[i] = acc
        end
    else
        @inbounds for i in 1:n_amb
            x[i] = sub.b0[i] + t * sub.a_minus_b[i]
        end
        @inbounds for j in 1:d
            s, c = sincos(t * sub.Θ[j])
            uj = u[j]
            for i in 1:n_amb
                x[i] += (sub.Q_cos[i, j] * c + sub.Q[i, j] * s) * uj
            end
        end
    end
    return x
end

prepare_worker_for_item!(worker, ::TrackingPlan, ::Int)::Nothing = nothing
prepare_worker_for_item!(worker, ::SelectedPaths, ::Int)::Nothing = nothing
function prepare_worker_for_item!(state::SweepState, w::SweepWork, f::Int)::Nothing
    k = fld1(f, w.npaths)
    if state.targeted != k
        retarget!(state.worker, w.qs[k - w.first_target + 1])
        state.targeted = k
    end
    return nothing
end

function gpu_path_result(
        code::PathCode.T,
        x::Vector{ComplexF64},
        x₀::Vector{ComplexF64},
        t::Float64,
        ω::Float64,
        μ::Float64,
        res::Float64,
        cond_est::Float64,
        winding::Int,
        singular::Bool,
        acc::Int,
        rej::Int,
        eg_steps::Int,
        path_num::Int,
        proj::Vector{Vector{Int}},
    )::PathResult
    pr = PathResult(
        code, x, t, μ, ω, μ, res, cond_est, winding, singular,
        acc, rej, eg_steps, false, copy(x), t, path_num, copy(x₀),
        Float64[], 1, Vector{Int}[],
    )
    return with_projective_groups(pr, proj)
end

function finish_gpu_device_outcome(
        status::GPUPathStatus.T,
        subspace::GPUSubspaceData,
        x::Vector{ComplexF64},
        x₀::Vector{ComplexF64},
        t::Float64,
        ω::Float64,
        μ::Float64,
        res::Float64,
        cond_est::Float64,
        winding::Int,
        acc::Int,
        rej::Int,
        pnum::Int,
        proj::Vector{Vector{Int}},
    )::PathResult
    if status == GPUPathStatus.AT_INFINITY
        xa = subspace_endpoint_to_ambient(subspace, x, t)
        return gpu_path_result(
            PathCode.AT_INFINITY, xa, x₀, t, ω, μ, NaN, cond_est,
            0, false, acc, rej, 1, pnum, proj,
        )
    elseif status == GPUPathStatus.SINGULAR_CONVERGED
        xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
        return gpu_path_result(
            PathCode.SUCCESS, xa, x₀, 0.0, ω, μ, res, cond_est,
            max(winding, 2), true, acc, rej, 1, pnum, proj,
        )
    else
        xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
        return gpu_path_result(
            PathCode.SUCCESS, xa, x₀, 0.0, ω, μ, res, cond_est,
            1, false, acc, rej, 0, pnum, proj,
        )
    end
end

function finish_one_gpu_path(
        worker, work::PathWork{PathResult}, item::Int,
        x::Vector{ComplexF64}, t::Float64, ω::Float64, μ::Float64,
        res::Float64, cond_est::Float64, acc::Int, rej::Int,
        status::GPUPathStatus.T, winding::Int = 1,
        subspace::GPUSubspaceData = EMPTY_GPU_SUBSPACE,
    )::PathResult
    x₀ = work_start_solution(work, item)
    pnum = work_path_number(work, item)
    proj = work_projective_groups(work)

    if status == GPUPathStatus.AT_INFINITY ||
            (
            (status == GPUPathStatus.CONVERGED || status == GPUPathStatus.SINGULAR_CONVERGED) &&
                all(isfinite, x)
        )
        return finish_gpu_device_outcome(
            status, subspace, x, x₀, t, ω, μ, res, cond_est, winding, acc, rej, pnum, proj,
        )
    end

    prepare_worker_for_item!(worker, work, item)
    eg = extract_endgame_tracker(worker)

    if status == GPUPathStatus.NEEDS_POLISH && all(isfinite, x)
        tr = eg.tracker
        ts = tr.state
        reset_state!(eg.state)
        eg.state.target = complex(0.0)
        init!(eg.val)
        reinit!(ts.segment, complex(0.0), complex(0.0))
        copyto!(ts.x, x)
        init!(ts.norm, ts.x)
        init!(ts.jacobian)
        ts.code = TrackerCode.SUCCESS
        ts.accuracy = isfinite(μ) ? max(μ, eps()) : 1.0e-4
        ts.ω = isfinite(ω) && ω > 0.0 ? ω : 1.0
        ts.μ = ts.accuracy
        ts.accepted_steps = acc
        ts.rejected_steps = rej
        ts.ext_accepted_steps = 0
        ts.ext_rejected_steps = 0
        ts.used_extended_prec = false
        ts.extended_prec = false
        ts.keep_extended_prec = false
        eg.state.endpoint_linearized = false
        if ts.accuracy > 1.0e-13
            ts.accuracy = refine!(tr, ts.x, complex(0.0), ts.accuracy, 1.0e-14, 5)
            ts.μ = max(ts.accuracy, eps())
        end
        tracking_stopped!(eg)
        if eg.state.code == EndgameCode.SUCCESS &&
                eg.state.accuracy <= max(1.0e-10, eg.options.singular_accuracy)
            pr = PathResult(eg; path_number = pnum, start_solution = copy(x₀))
            return with_projective_groups(finalize_gpu_handoff_result(worker, pr), proj)
        end
        return work(worker, item)
    end

    if status == GPUPathStatus.HANDOFF && t > 0.0 && all(isfinite, x)
        code = track!(eg, x, complex(t) => complex(0.0), TrackSeed())
        if code == EndgameCode.SUCCESS || code == EndgameCode.AT_INFINITY ||
                code == EndgameCode.AT_ZERO
            pr = PathResult(eg; path_number = pnum, start_solution = copy(x₀))
            pr = update_path_result(
                pr;
                accepted_steps = accepted_steps(pr) + acc,
                rejected_steps = rejected_steps(pr) + rej,
            )
            return with_projective_groups(finalize_gpu_handoff_result(worker, pr), proj)
        end
    end

    return work(worker, item)
end

struct GPUFinishWork{W <: PathWork{PathResult}} <: PathWork{PathResult}
    work::W
    first_item::Int
    xs::Matrix{ComplexF64}
    ts::Vector{Float64}
    ωs::Vector{Float64}
    μs::Vector{Float64}
    residuals::Vector{Float64}
    conds::Vector{Float64}
    accs::Vector{Int32}
    rejs::Vector{Int32}
    statuses::Vector{Int32}
    windings::Vector{Int32}
    subspace::GPUSubspaceData
end

path_worker(fw::GPUFinishWork) = path_worker(fw.work)
builds_independent_workers(fw::GPUFinishWork)::Bool = builds_independent_workers(fw.work)

function (fw::GPUFinishWork)(worker, item::Int)::PathResult
    k = item - fw.first_item + 1
    n = size(fw.xs, 2)
    x = Vector{ComplexF64}(undef, n)
    @inbounds for i in 1:n
        x[i] = fw.xs[k, i]
    end
    st = GPUPathStatus.T(fw.statuses[k])
    w = isempty(fw.windings) ? 1 : Int(fw.windings[k])
    return finish_one_gpu_path(
        worker, fw.work, item, x,
        fw.ts[k], fw.ωs[k], fw.μs[k], fw.residuals[k], fw.conds[k],
        Int(fw.accs[k]), Int(fw.rejs[k]), st, w, fw.subspace,
    )
end

function all_gpu_finished(xs::Matrix{ComplexF64}, statuses::Vector{Int32})::Bool
    N, n = size(xs)
    st_conv = Int32(GPUPathStatus.CONVERGED)
    st_inf = Int32(GPUPathStatus.AT_INFINITY)
    st_sing = Int32(GPUPathStatus.SINGULAR_CONVERGED)
    @inbounds for k in 1:N
        st = statuses[k]
        if st == st_inf
            continue
        elseif st == st_conv || st == st_sing
            for i in 1:n
                isfinite(xs[k, i]) || return false
            end
        else
            return false
        end
    end
    return true
end

function finish_gpu_batch_fast!(
        work::PathWork{PathResult},
        items::UnitRange{Int},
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
        subspace::GPUSubspaceData,
        report::P,
        stop::S,
    )::Vector{PathResult} where {P, S}
    N = length(items)
    n = size(xs, 2)
    proj = work_projective_groups(work)
    out = Vector{PathResult}(undef, N)
    first_item = first(items)
    count_done = 0
    has_w = !isempty(windings)
    @inbounds for k in 1:N
        item = first_item + k - 1
        x = Vector{ComplexF64}(undef, n)
        for i in 1:n
            x[i] = xs[k, i]
        end
        x₀ = work_start_solution(work, item)
        pnum = work_path_number(work, item)
        w = has_w ? Int(windings[k]) : 1
        pr = finish_gpu_device_outcome(
            GPUPathStatus.T(statuses[k]), subspace, x, x₀,
            ts[k], ωs[k], μs[k], residuals[k], conds[k], w,
            Int(accs[k]), Int(rejs[k]), pnum, proj,
        )
        count_done = k
        out[k] = pr
        report(item, pr)
        stops_after(stop, pr) && break
    end
    count_done < N && resize!(out, count_done)
    return out
end

const EMPTY_INT32_VEC = Int32[]

"""
    finish_gpu_batch!(fallback, pool, work, items, xs, ts, ωs, μs, residuals, conds,
                      accs, rejs, statuses, report, stop[, windings, subspace]) -> Vector{PathResult}

Convert a batch of device path outcomes back into ordered [`PathResult`](@ref)s using
`fallback` and `pool`, preserving position-ordered `report` and `stop` semantics.
When every path in the batch completed on device, avoids constructing CPU trackers.
"""
function finish_gpu_batch!(
        fallback::AbstractExecutor,
        pool::WorkerPool,
        work::W,
        items::UnitRange{Int},
        xs::Matrix{ComplexF64},
        ts::Vector{Float64},
        ωs::Vector{Float64},
        μs::Vector{Float64},
        residuals::Vector{Float64},
        conds::Vector{Float64},
        accs::Vector{Int32},
        rejs::Vector{Int32},
        statuses::Vector{Int32},
        report::P,
        stop::S,
        windings::Vector{Int32} = EMPTY_INT32_VEC,
        subspace::GPUSubspaceData = EMPTY_GPU_SUBSPACE,
    )::Vector{PathResult} where {W <: PathWork{PathResult}, P, S}
    if all_gpu_finished(xs, statuses)
        return finish_gpu_batch_fast!(
            work, items, xs, ts, ωs, μs, residuals, conds, accs, rejs,
            statuses, windings, subspace, report, stop,
        )
    end
    fw = GPUFinishWork(
        work, first(items), xs, ts, ωs, μs, residuals, conds, accs, rejs,
        statuses, windings, subspace,
    )
    return map_paths(local_ntasks(fallback), pool, fw, items, report, stop)
end

"""
    gpu_monodromy_wave_target(trackers) -> Int

Target wave size (in paths) for speculative multi-loop monodromy generation on `trackers`.
Returns `0` for CPU trackers, which queue one loop per generation.
"""
gpu_monodromy_wave_target(::Any)::Int = 0

"""
    pack_monodromy_wave(jobs, rng::UnitRange{Int}, spec::GPUMonodromyLoopSpec)

Pack a contiguous wave `jobs[rng]` of vector-parameter monodromy loop jobs into flat
host matrices `(starts_x, p0s, p1s, p2s)` of shape `(N, n)` and `(N, np)` (coalesced
across lanes), normalized onto `spec.chart` when non-empty. Implemented by
`MonodromyHomotopy`.
"""
function pack_monodromy_wave end

"""
    finish_gpu_monodromy_wave!(fallback, pool, work, spec, jobs, rng, admit,
                               xs, ωs, μs, residuals, conds, accs, rejs, statuses,
                               dup_of) -> Bool

Convert a wave of device monodromy loop outcomes into monodromy results, re-tracking any
non-converged jobs on `fallback`, and feed all jobs in `rng` to `admit` in exact job order.
Entries of `dup_of` with `owner > 0` indicate intra-wave duplicates already verified on
device. Returns `true` when `admit` requests termination. Implemented by
`MonodromyHomotopy`.
"""
function finish_gpu_monodromy_wave! end

map_paths(::GPUExecutor, ::WorkerPool, ::PathWork, ::UnitRange{Int}, report, stop) =
    gpu_ext_missing()
with_queue_workers(::F, ::GPUExecutor, ::PathWork, ::Type) where {F} = gpu_ext_missing()
