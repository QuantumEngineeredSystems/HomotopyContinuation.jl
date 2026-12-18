# The paths of a plan at `idxs`, each still numbered by its start solution.
struct SelectedPaths{P <: TrackingPlan} <: PathWork{PathResult}
    plan::P
    idxs::Vector{Int}
end

path_worker(w::SelectedPaths) = path_worker(w.plan)

builds_independent_workers(w::SelectedPaths)::Bool = builds_independent_workers(w.plan)
work_modules(w::SelectedPaths) = work_modules(w.plan)

(w::SelectedPaths)(worker, k::Int)::PathResult = w.plan(worker, w.idxs[k])

function track_paths(cache::SolveCache, idxs::Vector{Int}, progress)::Result
    prs = map_paths(
        cache.executor, cache.workers, SelectedPaths(cache.plan, idxs), 1:length(idxs),
        path_report(progress), cache.early_stop,
    )
    # `tracked_paths` is what ran, which is what `statistics(r).failed` is derived from.
    return finalize_result(
        prs, length(prs), cache.plan.seed, cache.plan.excess_checkers, cache.executor,
    )
end

@noinline track_paths(cache::SolveCache, idxs::Vector{Int})::Result =
    track_paths(cache, idxs, NoProgress())
@noinline track_paths_with_progress(cache::SolveCache, idxs::Vector{Int})::Result =
    track_paths(cache, idxs, make_progress(length(idxs)))
