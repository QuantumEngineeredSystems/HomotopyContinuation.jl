function retarget!(
        ws::AmbientWorkerState{ParameterHomotopy}, q::AbstractVector{<:Number},
    )::Nothing
    target_parameters!(ws.homotopy, q)
    return nothing
end

function retarget!(ws::SubspaceTracker, q::AffineSubspace)::Nothing
    if ws.coords == SubspaceCoords.INTRINSIC
        target_parameters!(ws.intrinsic, q)
    else
        target_parameters!(ws.extrinsic, q)
    end
    return nothing
end

# Target-major order, so a sweep with fewer targets than tasks still fills them.
mutable struct SweepState{W}
    const worker::W
    targeted::Int
end

struct SweepWork{P, Q} <: PathWork{PathResult}
    plan::P
    qs::Vector{Q}
    npaths::Int
    first_target::Int
end

path_worker(w::SweepWork) = SweepState(path_worker(w.plan), 0)

builds_independent_workers(w::SweepWork)::Bool = builds_independent_workers(w.plan)
work_modules(w::SweepWork) = work_modules(w.plan)

function (w::SweepWork)(state::SweepState, f::Int)::PathResult
    k, i = fldmod1(f, w.npaths)
    if state.targeted != k
        retarget!(state.worker, w.qs[k - w.first_target + 1])
        state.targeted = k
    end
    return w.plan(state.worker, i)
end


struct SweepTargetWork{P, Q} <: PathWork{Result}
    plan::P
    qs::Vector{Q}
    npaths::Int
    first_target::Int
end

path_worker(w::SweepTargetWork) = SweepState(path_worker(w.plan), 0)

builds_independent_workers(w::SweepTargetWork)::Bool = builds_independent_workers(w.plan)
work_modules(w::SweepTargetWork) = work_modules(w.plan)

function (w::SweepTargetWork)(state::SweepState, k::Int)::Result
    if state.targeted != k
        retarget!(state.worker, w.qs[k - w.first_target + 1])
        state.targeted = k
    end
    np = w.npaths
    prs = Vector{PathResult}(undef, np)
    @inbounds for i in 1:np
        prs[i] = w.plan(state.worker, i)
    end
    return finalize_result(prs, np, w.plan.seed, ExcessCheckers())
end


struct SweepReport{P}
    progress::P
    remaining::Vector{Threads.Atomic{Int}}
    npaths::Int
    atomic_tracked::Threads.Atomic{Int}
    atomic_solved::Threads.Atomic{Int}
    next_draw_ns::Threads.Atomic{UInt64}
    dt_ns::UInt64
    draw_lock::ReentrantLock
end

function SweepReport(progress::P, n_targets::Int, npaths::Int) where {P}
    dt_ns = progress_dt_ns(progress)
    return SweepReport{P}(
        progress,
        Threads.Atomic{Int}[Threads.Atomic{Int}(npaths) for _ in 1:n_targets],
        npaths,
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{UInt64}(time_ns() + dt_ns + UInt64(300_000_000)),
        dt_ns,
        ReentrantLock(),
    )
end

is_unordered_report(::SweepReport{ProgressBar}, ::NoStop)::Bool = true

function draw_atomic_sweep_progress!(
        r::SweepReport{ProgressBar}, nsolved::Int = r.atomic_solved[],
    )::Nothing
    update_many_progress!(r.progress, nsolved, r.atomic_tracked[], true)
    return nothing
end

function maybe_draw_sweep_progress!(r::SweepReport{ProgressBar}, nsolved::Int)::Nothing
    if time_ns() >= r.next_draw_ns[]
        if trylock(r.draw_lock)
            try
                c = min(r.atomic_solved[], r.progress.n - 1)
                c > r.progress.counter && draw_atomic_sweep_progress!(r, c)
                r.next_draw_ns[] = time_ns() + r.dt_ns
            finally
                unlock(r.draw_lock)
            end
        end
    end
    return nothing
end

function report_unordered!(r::SweepReport{ProgressBar}, f::Int, ::PathResult)::Nothing
    k = fld1(f, r.npaths)
    Threads.atomic_add!(r.atomic_tracked, 1)
    rem = Threads.atomic_sub!(r.remaining[k], 1) - 1
    nsolved = rem == 0 ? Threads.atomic_add!(r.atomic_solved, 1) + 1 : r.atomic_solved[]
    maybe_draw_sweep_progress!(r, nsolved)
    return nothing
end

function report_unordered!(r::SweepReport{ProgressBar}, ::Int, ::Result)::Nothing
    Threads.atomic_add!(r.atomic_tracked, r.npaths)
    nsolved = Threads.atomic_add!(r.atomic_solved, 1) + 1
    maybe_draw_sweep_progress!(r, nsolved)
    return nothing
end

function flush_report!(r::SweepReport{ProgressBar})::Nothing
    nsolved = r.atomic_solved[]
    nsolved > 0 && r.progress.counter < nsolved && draw_atomic_sweep_progress!(r)
    return nothing
end

function (r::SweepReport)(f::Int, ::PathResult)::Nothing
    k = fld1(f, r.npaths)
    ntracked = Threads.atomic_add!(r.atomic_tracked, 1) + 1
    rem = Threads.atomic_sub!(r.remaining[k], 1) - 1
    nsolved = rem == 0 ? Threads.atomic_add!(r.atomic_solved, 1) + 1 : r.atomic_solved[]
    update_many_progress!(r.progress, nsolved, ntracked)
    return nothing
end

function (r::SweepReport)(::Int, ::Result)::Nothing
    ntracked = Threads.atomic_add!(r.atomic_tracked, r.npaths) + r.npaths
    nsolved = Threads.atomic_add!(r.atomic_solved, 1) + 1
    update_many_progress!(r.progress, nsolved, ntracked)
    return nothing
end

# `SerialExecutor` transforms each target before the next, so it holds only transformed entries.
sweep_block(::SerialExecutor, ::Int)::Int = 1
sweep_block(exec::ThreadedExecutor, n_targets::Int)::Int =
    min(n_targets, max(4 * local_ntasks(exec), 64))
sweep_block(::AbstractExecutor, n_targets::Int)::Int = n_targets

function entry_vector(first_entry::T, n::Int)::Vector{T} where {T}
    out = Vector{T}(undef, n)
    out[1] = first_entry
    return out
end

function track_targets(
        cache::SolveCache, pool::WorkerPool{<:SweepState}, targets::Vector{Q},
        ks::UnitRange{Int}, report::P,
    )::Vector{Result} where {Q, P}
    np = length(cache.plan.starts)
    # Schedule whole targets per worker whenever enough targets exist to saturate the
    # executor: avoids retarget thrashing (including subspace geodesic SVDs) and runs
    # `finalize_result` clustering in parallel across workers. Fall back to path-level
    # scheduling when fewer targets than tasks remain so all workers stay utilized.
    use_target_level = cache.executor isa SerialExecutor ||
        (cache.executor isa ThreadedExecutor && (length(ks) >= local_ntasks(cache.executor) || np <= 1))
    if use_target_level
        work = SweepTargetWork(cache.plan, targets[ks], np, first(ks))
        return map_paths(cache.executor, pool, work, ks, report, NoStop())
    end
    work = SweepWork(cache.plan, targets[ks], np, first(ks))
    prs = map_paths(
        cache.executor, pool, work, ((first(ks) - 1) * np + 1):(last(ks) * np),
        report, NoStop(),
    )
    return [
        finalize_result(prs[((j - 1) * np + 1):(j * np)], np, cache.plan.seed, ExcessCheckers())
            for j in eachindex(ks)
    ]
end

function transform_entries!(
        out::Vector, results::Vector{Result}, ks::UnitRange{Int}, from::Int,
        targets::Vector, transform_result::TR,
    )::Nothing where {TR}
    for k in from:last(ks)
        out[k] = transform_result(results[k - first(ks) + 1], targets[k])
    end
    return nothing
end

function sweep_entries(
        cache::SolveCache, targets::Vector, transform_result::TR, report::P,
    ) where {TR, P}
    n = length(targets)
    grow!(cache.workers, cache.plan, 1)
    pool = WorkerPool([SweepState(cache.workers.states[1], 0)])
    block = sweep_block(cache.executor, n)
    ks = 1:min(block, n)
    results = track_targets(cache, pool, targets, ks, report)
    out = entry_vector(transform_result(results[1], targets[1]), n)
    transform_entries!(out, results, ks, 2, targets, transform_result)
    for lo in (last(ks) + 1):block:n
        ks = lo:min(lo + block - 1, n)
        results = track_targets(cache, pool, targets, ks, report)
        transform_entries!(out, results, ks, first(ks), targets, transform_result)
    end
    return out
end

function run_sweep(cache::SolveCache, alg::ParameterSweep, show_progress::Bool)
    targets = alg.targets
    # The sweep states borrow the cache's first worker state, under its lock.
    return @lock cache.workers.lock if show_progress
        sweep_entries(
            cache, targets, alg.transform_result,
            SweepReport(
                make_many_progress(length(targets)), length(targets),
                length(cache.plan.starts),
            ),
        )
    else
        sweep_entries(cache, targets, alg.transform_result, NoReport())
    end
end

# A separate route, because the sweep needs the concrete `ParameterHomotopy` to retarget.
struct ParameterRetargetRoute <: PathRoute
    system::System
    start_parameters::Vector{ComplexF64}
    target_parameters::Vector{ComplexF64}
    chart::AffineChart
end

worker_pool(::ParameterRetargetRoute)::WorkerPool{AmbientWorkerState{ParameterHomotopy}} =
    WorkerPool{AmbientWorkerState{ParameterHomotopy}}()

function path_worker(
        plan::TrackingPlan{ParameterRetargetRoute},
    )::AmbientWorkerState{ParameterHomotopy}
    r = plan.route
    H = ParameterHomotopy(
        system_evaluator(r.system), r.start_parameters => r.target_parameters,
    )
    tracked = isempty(r.chart) ? H : AffineChartHomotopy(H, r.chart)
    return AmbientWorkerState(
        H, endgame_tracker(tracked, plan.tracker_options, plan.endgame_options),
    )
end

function solve_cache(
        F::CloneableSystem, alg::ParameterSweep{Vector{ComplexF64}}, run::RunSettings{E},
    ) where {E <: AbstractExecutor}
    F isa SlicedSystem && throw(
        ArgumentError(
            "a parameter sweep does not take a `SlicedSystem`; sweep `system(S)` instead.",
        ),
    )
    F isa FixedParameterSystem && throw(
        ArgumentError(
            "a parameter sweep moves the parameters, which a " *
                "`FixedParameterSystem` has fixed; pass the parametric system.",
        ),
    )
    proj = projective_groups(F)
    if isempty(proj)
        check_square_or_overdetermined(F)
    else
        check_projective_determined(F, length(proj), "`ParameterSweep`")
    end
    np = nparameters(F)
    np > 0 || throw(
        ArgumentError(
            "a parameter sweep requires a parametric system, but the " *
                "system has no parameters.",
        ),
    )
    length(alg.start) == np || throw(
        ArgumentError(
            "The ends have $(length(alg.start)) parameter(s), but the system has $np.",
        ),
    )
    points = tracked_starts(alg)
    check_start_length(points, nvariables(F))
    chart = isempty(proj) ? AffineChart() :
        conditioned_chart(Random.MersenneTwister(run.seed), proj, nvariables(F), points)
    isempty(chart) || place_on_chart!(points, chart)
    route = ParameterRetargetRoute(as_system(F), alg.start, first(alg.targets), chart)
    return SolveCache(run, TrackingPlan(route, points, projective_groups(F, chart), alg.common, run), alg)
end

function solve_cache(
        F::CloneableSystem, alg::ParameterSweep{AffineSubspace{ComplexF64}},
        run::RunSettings{E},
    ) where {E <: AbstractExecutor}
    F isa SlicedSystem && throw(
        ArgumentError(
            "A `SlicedSystem` fixes its subspace, so it cannot be moved between " *
                "subspaces; sweep `system(S)` between the subspaces instead.",
        ),
    )
    G = as_system(F)
    L₁, L₀ = alg.start, first(alg.targets)
    points = tracked_starts(alg)
    chart, gamma = subspace_solve_setup(G, points, L₁, L₀, run.seed)
    groups = projective_groups(F, chart)
    return init_subspace(G, points, L₁, L₀, chart, gamma, groups, run, alg)
end

"""
    solve(F, alg::ParameterSweep; run...)

Track the start points of `alg` from its start end to every target, retargeting a
single homotopy per target. Unlike a [`Continuation`](@ref), which returns one
[`Result`](@ref), this returns a `Vector` with one entry per target, built by the
sweep's `transform_result`. See [`ParameterSweep`](@ref).
"""
solve(F::CloneableSystem, alg::ParameterSweep{Vector{ComplexF64}}, run::RunSettings) =
    run_sweep(solve_cache(F, alg, run), alg, run.show_progress)
solve(F::CloneableSystem, alg::ParameterSweep{AffineSubspace{ComplexF64}}, run::RunSettings) =
    run_sweep(solve_cache(F, alg, run), alg, run.show_progress)

"""
    StopOnNonRegular()

A [`map_paths`](@ref) stop criterion that stops as soon as any path fails or ends at a
singular endpoint (`!is_success(pr) || is_singular(pr)`).
"""
struct StopOnNonRegular end

stops_after(::StopOnNonRegular, pr::PathResult)::Bool = !is_success(pr) || is_singular(pr)

"""
    sweep_subspace_paths(F::System, points, start => targets, run::RunSettings;
                         coords = SubspaceCoords.AUTO,
                         tracker_options = TrackerOptions(),
                         endgame_options = EndgameOptions(),
                         stop) -> Vector{PathResult}

Track `points` of `V(F) ∩ start` to each subspace in `targets` in target-major order,
retargeting one [`SubspaceTracker`](@ref) per worker across targets. Returns a flat
`Vector{PathResult}` of length `length(targets) * length(points)` unless `stop` (which
defaults to never stopping) ends [`map_paths`](@ref) early. Does not mutate `points`.
"""
function sweep_subspace_paths(
        F::System,
        points::Vector{Vector{ComplexF64}},
        ends::Pair{AffineSubspace{ComplexF64}, Vector{AffineSubspace{ComplexF64}}},
        run::RunSettings;
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
        stop::S = NoStop(),
    )::Vector{PathResult} where {S}
    L_start, targets = first(ends), last(ends)
    isempty(targets) && return PathResult[]
    starts = Vector{ComplexF64}[copy(p) for p in points]
    chart, gamma = subspace_solve_setup(F, starts, L_start, targets[1], run.seed)
    proj = projective_groups(F)
    for k in 2:length(targets)
        check_subspace_pair(F, L_start, targets[k])
        for g in proj
            group_compatible_with_subspace(L_start, g) || continue
            group_compatible_with_subspace(targets[k], g) ==
                group_compatible_with_subspace(targets[1], g) || throw(
                ArgumentError(
                    "All target subspaces in `sweep_subspace_paths` must agree on " *
                        "projective-group compatibility.",
                ),
            )
        end
    end
    groups = projective_groups(F, chart)
    resolved = resolved_coords(coords, L_start)
    route = SubspaceRoute(F, L_start, targets[1], chart, gamma, resolved)
    plan = TrackingPlan(
        route, starts, groups, tracker_options, endgame_options,
        ExcessCheckers(), run.seed,
    )
    worker = path_worker(plan)
    np = length(starts)
    total = length(targets) * np
    work = SweepWork(plan, targets, np, 1)
    pool = WorkerPool([SweepState(worker, 1)])
    return run.show_progress ?
        sweep_subspace_paths_progress(run.executor, pool, work, total, stop) :
        map_paths(run.executor, pool, work, 1:total, NoReport(), stop)
end

@noinline function sweep_subspace_paths_progress(
        exec::E, pool::WorkerPool{SweepState{SubspaceTracker}},
        work::SweepWork{<:TrackingPlan{SubspaceRoute, Vector{ComplexF64}}, AffineSubspace{ComplexF64}},
        total::Int, stop::S,
    )::Vector{PathResult} where {E <: AbstractExecutor, S}
    return map_paths(exec, pool, work, 1:total, path_report(make_progress(total)), stop)
end
