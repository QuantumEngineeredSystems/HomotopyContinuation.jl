"""
    SelectedPaths(plan::TrackingPlan, idxs::Vector{Int})

Internal [`PathWork`](@ref) wrapper that tracks only the start indices `idxs` of `plan`
while preserving each path's original start-solution number.
"""
struct SelectedPaths{P <: TrackingPlan} <: PathWork{PathResult}
    plan::P
    idxs::Vector{Int}
end

path_worker(w::SelectedPaths) = path_worker(w.plan)

builds_independent_workers(w::SelectedPaths)::Bool = builds_independent_workers(w.plan)
work_modules(w::SelectedPaths) = work_modules(w.plan)

(w::SelectedPaths)(worker, k::Int)::PathResult = w.plan(worker, w.idxs[k])

function track_paths(cache::SolveCache, idxs::Vector{Int}, progress)::Result
    work = SelectedPaths(cache.plan, idxs)
    rep = path_report(progress)
    prs = if cache.early_stop === NEVER_STOP
        map_paths(cache.executor, cache.workers, work, 1:length(idxs), rep, NoStop())
    else
        map_paths(cache.executor, cache.workers, work, 1:length(idxs), rep, cache.early_stop)
    end
    # `tracked_paths` is what ran, which is what `statistics(r).failed` is derived from.
    return finalize_result(
        prs, length(prs), cache.plan.seed, cache.plan.excess_checkers, cache.executor,
    )
end

@noinline track_paths(cache::SolveCache, idxs::Vector{Int})::Result =
    track_paths(cache, idxs, NoProgress())
@noinline track_paths_with_progress(cache::SolveCache, idxs::Vector{Int})::Result =
    track_paths(cache, idxs, make_progress(length(idxs)))
