function update_monodromy_progress!(
        progress,
        stats::MonodromyStatistics,
        queued::Int,
        solutions::Int,
        finish::Bool,
    )::Nothing
    return update_progress!(progress, solutions; finish) do
        make_showvalues(stats, queued, solutions)
    end
end

function generation_stop(
        MS::MonodromySolver, results::Vector{PathResult},
    )::MonodromyCode.T
    opts = MS.options
    stats = MS.statistics
    n = length(results)
    opts.loop_finished_callback(results) && return MonodromyCode.TERMINATED_CALLBACK
    record_trace!(MS, n)
    traced = n > 0 && stats.traced_solutions == n
    traced && stats.traced_residual < opts.trace_tol && return MonodromyCode.SUCCESS
    n >= opts.target_solutions_count && return MonodromyCode.SUCCESS
    if n >= opts.min_solutions
        fruitless = loops_no_change(stats, n)
        # A trace over every known point that fails by more than rounding indicates a
        # missing point, whatever the loops suggest.
        failing = traced &&
            stats.traced_residual > max(INCOMPLETE_TRACE_TOL, opts.trace_tol)
        !failing && opts.target_solutions_count == typemax(Int) &&
            fruitless >= fruitless_bound(stats) && return MonodromyCode.HEURISTIC_STOP
        # `INCOMPLETE` is provisional until the refined trace test confirms it.
        fruitless >= opts.max_loops_no_progress && return failing ?
            MonodromyCode.INCOMPLETE : MonodromyCode.MAX_LOOPS_NO_PROGRESS
    end
    nloops(MS) > 0 && opts.single_loop_per_start_solution && return MonodromyCode.SUCCESS
    return MonodromyCode.IN_PROGRESS
end

# The residual above which a trace test indicates a missing point rather than the
# rounding of a complete set; also the default `incomplete_tol` of `trace_test`.
const INCOMPLETE_TRACE_TOL = 1.0e-6

# A non-finite residual decides nothing, so it is not recorded.
function record_trace!(MS::MonodromySolver, n::Int)::Nothing
    trace_conclusive(MS, n) || return nothing
    residual = trace_residual(MS.trace, MS.trace_scale)
    isfinite(residual) || return nothing
    MS.statistics.traced_solutions = n
    MS.statistics.traced_residual = residual
    return nothing
end

# A second stream from the same seed: the seed vector differs from the one
# `MersenneTwister(seed)` builds, so the two never share draws.
tagged_rng(seed::UInt32, tag::UInt32)::Random.MersenneTwister =
    Random.MersenneTwister(UInt32[seed, tag])

# The in-run trace is taken on unrefined loop endpoints, so only the error-bounded
# `trace_test` of the returned points proves a point missing.
function confirm_incomplete!(
        F::System, L::AffineSubspace{ComplexF64}, results::Vector{PathResult},
        chart::AffineChart, trace_tol::Float64, tracker_options::TrackerOptions,
        stats::MonodromyStatistics, seed::UInt32, executor::AbstractExecutor,
        trace_vars::Int = nvariables(F),
    )::MonodromyCode.T
    opts, run = trace_test_settings(;
        trace_tol, tracker_options, executor, seed, show_progress = false,
    )
    verdict = trace_test_on_slice(
        F, L, map(solution, results), chart, tagged_rng(seed, 0x0000_0002), opts, run;
        trace_vars,
    )
    code = return_code(verdict)
    if code == TraceTestCode.COMPLETE
        stats.traced_solutions = length(results)
        stats.traced_residual = trace_residual(verdict)
        return MonodromyCode.SUCCESS
    end
    code == TraceTestCode.INCOMPLETE && return MonodromyCode.INCOMPLETE
    return MonodromyCode.MAX_LOOPS_NO_PROGRESS
end
confirm_incomplete!(
    F, L, results, chart, trace_tol::Float64, tracker_options::TrackerOptions,
    stats::MonodromyStatistics, seed::UInt32, ::AbstractExecutor, ::Int = 0,
) = MonodromyCode.MAX_LOOPS_NO_PROGRESS

collects_trace(::MonodromySolver{Vector{ComplexF64}}, ::Int)::Bool = false
collects_trace(MS::MonodromySolver{AffineSubspace{ComplexF64}}, loop_id::Int)::Bool =
    MS.options.stop_on_trace_test && nloops(MS) == loop_id

monodromy_job(
    MS::MonodromySolver, id::Int, loop_id::Int, results::Vector{PathResult},
) = MonodromyJob(
    id, loop_id, loop(MS, loop_id), results[id], collects_trace(MS, loop_id),
)

function record_loop_outcome!(MS::MonodromySolver, r::MonodromyJobResult)::Bool
    opts = MS.options
    stats = MS.statistics
    # Independent of success: the trace sums over the first two segments, which
    # can land while a later one fails.
    if !isempty(r.trace)
        accumulate_trace!(MS, r.trace)
    elseif collects_trace(MS, r.loop_id)
        count_trace_dropped!(MS)
    end

    if !r.succeeded || r.singular
        loop_failed!(stats)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, 0)
        return false
    end
    loop_tracked!(stats)
    return true
end

function enqueue_new_solution!(
        MS::MonodromySolver{P}, results::Vector{PathResult},
        jobs::Vector{MonodromyJob{P}}, r::MonodromyJobResult,
        rng::Random.MersenneTwister,
    )::Nothing where {P}
    opts = MS.options
    id = length(results)

    opts.single_loop_per_start_solution ||
        push!(jobs, monodromy_job(MS, id, r.loop_id, results))
    if opts.monodromy_options.reuse_loops == ReuseLoops.ALL
        for k in 1:nloops(MS)
            k != r.loop_id || continue
            push!(jobs, monodromy_job(MS, id, k, results))
        end
    elseif opts.monodromy_options.reuse_loops == ReuseLoops.RANDOM && nloops(MS) >= 2
        k = rand(rng, 2:nloops(MS))
        if k <= r.loop_id
            k -= 1
        end
        push!(jobs, monodromy_job(MS, id, k, results))
    end
    if opens_second_loop(MS)
        add_loop!(MS, rng, results)
        for i in eachindex(results)
            push!(jobs, monodromy_job(MS, i, nloops(MS), results))
        end
    end
    return nothing
end

function admit!(
        MS::MonodromySolver{P}, ws::MonodromyWorker{P}, results::Vector{PathResult},
        jobs::Vector{MonodromyJob{P}}, r::MonodromyJobResult,
        rng::Random.MersenneTwister,
    )::Int where {P}
    record_loop_outcome!(MS, r) || return 0
    slot, added = admit_endpoint!(MS, ws, results, r)
    added && enqueue_new_solution!(MS, results, jobs, r, rng)
    return slot
end

function admit!(
        MS::MonodromySolver{P}, ws::MonodromyWorker{P}, results::Vector{PathResult},
        jobs::Vector{MonodromyJob{P}}, r::MonodromyJobResult,
        prepared::Vector{Cand}, rng::Random.MersenneTwister,
    )::Int where {P, Cand}
    record_loop_outcome!(MS, r) || return 0
    slot, added = admit_endpoint!(MS, ws, results, r, prepared)
    added && enqueue_new_solution!(MS, results, jobs, r, rng)
    return slot
end

# Two chains run side by side from generation 1. A subspace run keeps one loop per
# generation, which its trace test sums over.
opens_second_loop(MS::MonodromySolver{Vector{ComplexF64}})::Bool =
    nloops(MS) == 1 && !MS.options.single_loop_per_start_solution
opens_second_loop(::MonodromySolver{AffineSubspace{ComplexF64}})::Bool = false

path_worker(work::LoopWork) = work.builder()

function (::LoopWork)(
        ws::MonodromyWorker{P}, job::MonodromyJob{P},
    )::MonodromyJobResult where {P}
    return track_loop!(ws, job)
end

struct PreparedWorker{W <: MonodromyWorker, CC}
    state::W
    prep_cache::CC
end

struct PreparedLoopResult{Cand}
    job_result::MonodromyJobResult
    candidates::Vector{Cand}
end

struct PreparedLoopWork{B, DS <: AbstractDuplicateStore, Cand} <:
    PathWork{PreparedLoopResult{Cand}}
    builder::B
    store::DS
end

function path_worker(w::PreparedLoopWork)
    return PreparedWorker(w.builder(), prepare_cache(w.store))
end

function (w::PreparedLoopWork{B, DS, Cand})(
        pws::PreparedWorker, job::MonodromyJob,
    )::PreparedLoopResult{Cand} where {B, DS, Cand}
    r = track_loop!(pws.state, job)
    if r.succeeded && !r.singular
        cand = prepare_candidate(w.store, solution(r), pws.prep_cache)::Cand
        return PreparedLoopResult{Cand}(r, Cand[cand])
    end
    return PreparedLoopResult{Cand}(r, Cand[])
end

mutable struct LoopAdmission{P, S <: MonodromySolver{P}, PR}
    const MS::S
    const results::Vector{PathResult}
    const jobs::Vector{MonodromyJob{P}}
    const rng::Random.MersenneTwister
    const t₀::Float64
    const progress::PR
    code::MonodromyCode.T
    last_slot::Int
end

function finish_admission!(a::LoopAdmission, k::Int)::Bool
    MS = a.MS
    opts = MS.options
    update_monodromy_progress!(
        a.progress, MS.statistics, length(a.jobs) - k, length(a.results), false,
    )
    # With permutations the generation runs to its end, so that every loop
    # records a full permutation.
    if length(a.results) >= opts.target_solutions_count && !opts.record_permutations
        a.code = MonodromyCode.SUCCESS
    elseif time() - a.t₀ > opts.monodromy_options.timeout
        a.code = MonodromyCode.TIMEOUT
    end
    return a.code != MonodromyCode.IN_PROGRESS
end

function (a::LoopAdmission{P})(
        ws::MonodromyWorker{P}, k::Int, r::MonodromyJobResult,
    )::Bool where {P}
    a.last_slot = admit!(a.MS, ws, a.results, a.jobs, r, a.rng)
    return finish_admission!(a, k)
end

function (a::LoopAdmission{P})(
        pws::PreparedWorker, k::Int, pr::PreparedLoopResult{Cand},
    )::Bool where {P, Cand}
    a.last_slot = admit!(
        a.MS, pws.state, a.results, a.jobs, pr.job_result, pr.candidates, a.rng,
    )
    return finish_admission!(a, k)
end

function admit_known_duplicate!(
        a::LoopAdmission{P}, k::Int, job::MonodromyJob{P}, slot::Int,
    )::Bool where {P}
    MS = a.MS
    opts = MS.options
    stats = MS.statistics
    loop_tracked!(stats)
    disable_sigint() do
        opts.record_permutations && add_permutation!(stats, job.loop_id, job.id, slot)
        count_track!(stats, job.loop_id, job.id, slot)
    end
    a.last_slot = slot
    update_monodromy_progress!(
        a.progress, stats, length(a.jobs) - k, length(a.results), false,
    )
    if time() - a.t₀ > opts.monodromy_options.timeout
        a.code = MonodromyCode.TIMEOUT
    end
    return a.code != MonodromyCode.IN_PROGRESS
end

function speculative_loop_count(
        MS::MonodromySolver, n_known::Int, target_wave::Int,
    )::Int
    target_wave > 0 || return 1
    opts = MS.options
    (opts.single_loop_per_start_solution || opts.record_permutations) && return 1
    collects_trace(MS, nloops(MS) + 1) && return 1
    # Only speculate while the solver is discovering new roots; drop back to one loop
    # per generation once progress stalls so fruitless stopping bounds stay exact.
    if nloops(MS) > 0 && loops_no_change(MS.statistics, n_known) > 0
        return 1
    end
    desired = cld(target_wave, max(n_known, 1))
    cap = if opts.monodromy_options.reuse_loops == ReuseLoops.ALL
        max(1, 4 - nloops(MS))
    else
        32
    end
    return clamp(desired, 1, cap)
end

function generation_max_jobs(MS::MonodromySolver, initial_jobs::Int)::Int
    opts = MS.options
    if opts.single_loop_per_start_solution && !opens_second_loop(MS) &&
            (nloops(MS) <= 1 || opts.monodromy_options.reuse_loops == ReuseLoops.NONE)
        return initial_jobs
    end
    return typemax(Int)
end

# Results are admitted in job order on one random stream, so the draws, the
# filing order and the stop do not depend on the executor.
function run_generations!(
        trackers::T, pool::WorkerPool, work::W, MS::MonodromySolver{P},
        results::Vector{PathResult}, seed::UInt32, progress::PR,
    )::MonodromyCode.T where {T, W <: PathWork, P, PR}
    rng = Random.MersenneTwister(seed)
    jobs = MonodromyJob{P}[]
    t₀ = time()
    retcode = MonodromyCode.IN_PROGRESS
    target_wave = gpu_monodromy_wave_target(trackers)
    while retcode == MonodromyCode.IN_PROGRESS
        loop_finished!(MS.statistics, length(results))
        retcode = generation_stop(MS, results)
        retcode == MonodromyCode.IN_PROGRESS || break

        n_add = speculative_loop_count(MS, length(results), target_wave)
        first_loop = nloops(MS) + 1
        for _ in 1:n_add
            add_loop!(MS, rng, results)
        end
        reset_trace!(MS)
        empty!(jobs)
        for loop_id in first_loop:nloops(MS)
            for i in eachindex(results)
                push!(jobs, monodromy_job(MS, i, loop_id, results))
            end
        end
        admission = LoopAdmission(
            MS, results, jobs, rng, t₀, progress, MonodromyCode.IN_PROGRESS, 0,
        )
        max_jobs = generation_max_jobs(MS, length(jobs))
        map_queue!(trackers, pool, work, jobs, admission, max_jobs)
        retcode = admission.code
    end
    update_monodromy_progress!(progress, MS.statistics, 0, length(results), true)
    return retcode
end

function monodromy_solve!(
        MS::MonodromySolver{P},
        F::S,
        X::AbstractVector{<:AbstractVector},
        p::P,
        alg::Monodromy,
        run::RunSettings{E},
    )::MonodromyResult{S, P} where {P, S, E <: AbstractExecutor}
    warning = !is_nested(run)
    show_progress(run) &&
        return monodromy_with_progress!(MS, F, X, p, seed(run), executor(run), warning)
    return monodromy_without_progress!(MS, F, X, p, seed(run), executor(run), warning)
end


function make_monodromy_progress(MS::MonodromySolver)
    desc = if MS.options.equivalence_classes
        "Solutions (modulo group action) found:"
    else
        "Solutions found:"
    end
    return make_progress(; desc, dt = 0.4, spinner = false)
end

@noinline function monodromy_without_progress!(
        MS::MonodromySolver{P}, F::S, X, p::P, seed::UInt32,
        executor::E, warning::Bool,
    )::MonodromyResult{S, P} where {P, S, E <: AbstractExecutor}
    return monodromy_solve_body!(MS, F, X, p, seed, NoProgress(), executor, warning)
end

@noinline function monodromy_with_progress!(
        MS::MonodromySolver{P}, F::S, X, p::P, seed::UInt32,
        executor::E, warning::Bool,
    )::MonodromyResult{S, P} where {P, S, E <: AbstractExecutor}
    return monodromy_solve_body!(
        MS, F, X, p, seed, make_monodromy_progress(MS), executor, warning,
    )
end


function run_monodromy_loop!(
        exec::E, MS::MonodromySolver{P}, results::Vector{PathResult}, seed::UInt32,
        progress::PR,
    )::MonodromyCode.T where {E <: AbstractExecutor, P, PR}
    return with_queue_workers(exec, MS.work, MonodromyJob{P}) do trackers
        run_generations!(trackers, MS.pool, MS.work, MS, results, seed, progress)
    end
end

function run_prepared_generations!(
        exec::ThreadedExecutor, MS::MonodromySolver{P, W},
        results::Vector{PathResult}, seed::UInt32, progress::PR,
        cache1::CC, ::Vector{Cand},
    )::MonodromyCode.T where {P, W <: MonodromyWorker{P}, PR, CC, Cand}
    store = MS.duplicate_store
    pool = WorkerPool(PreparedWorker{W, CC}[PreparedWorker(MS.work.builder(), cache1)])
    work = PreparedLoopWork{typeof(MS.work.builder), typeof(store), Cand}(
        MS.work.builder, store,
    )
    return run_generations!(exec, pool, work, MS, results, seed, progress)
end

function run_monodromy_loop!(
        exec::ThreadedExecutor, MS::MonodromySolver{P},
        results::Vector{PathResult}, seed::UInt32, progress::PR,
    )::MonodromyCode.T where {P, PR}
    if !(MS.duplicate_store isa HeuristicStore) && !MS.options.equivalence_classes &&
            ntasks(exec) > 1
        cache1 = prepare_cache(MS.duplicate_store)
        if !(cache1 isa NoPrepareCache)
            return run_prepared_generations!(
                exec, MS, results, seed, progress, cache1,
                empty_candidates(MS.duplicate_store),
            )
        end
    end
    return run_generations!(exec, MS.pool, MS.work, MS, results, seed, progress)
end

function monodromy_solve_body!(
        MS::MonodromySolver{P},
        F::S,
        X::AbstractVector{<:AbstractVector},
        p::P,
        seed::UInt32,
        progress,
        executor::E,
        warning::Bool,
    )::MonodromyResult{S, P} where {P, S, E <: AbstractExecutor}
    MS.statistics = MonodromyStatistics()
    empty!(MS.unique_points)
    reset_duplicate_store!(MS)
    reset_trace!(MS)
    reset_loops!(MS)
    results = check_start_solutions!(MS, X, executor)
    if isempty(results)
        if warning
            @warn "None of the provided solutions is a valid start solution (Newton's method did not converge)."
        end
        retcode = MonodromyCode.INVALID_STARTVALUE
    else
        try
            retcode = run_monodromy_loop!(executor, MS, results, seed, progress)
        catch e
            if !(
                    isa(e, InterruptException) ||
                        (isa(e, TaskFailedException) && isa(e.task.exception, InterruptException))
                )
                rethrow(e)
            end
            retcode = MonodromyCode.INTERRUPTED
        end
    end

    stats = MS.statistics
    chart = copy(MS.work.builder.chart)
    if retcode == MonodromyCode.INCOMPLETE
        retcode = confirm_incomplete!(
            MS.work.builder.system, p, results, chart, MS.options.trace_tol,
            MS.work.builder.tracker_options, stats, seed, executor, size(MS.trace, 1),
        )
    end
    traced = !isempty(results) && stats.traced_solutions == length(results)
    groups = projective_groups(F, chart)
    return MonodromyResult(
        retcode,
        PathResult[update_path_result(r; projective_groups = groups) for r in results],
        F,
        p,
        chart,
        MS.loops,
        (;
            tracked_loops = stats.tracked_loops[],
            generated_loops = stats.generated_loops[],
            tracking_failures = stats.tracking_failures[],
            certified_duplicates = stats.certified_duplicates[],
            certification_attempts = stats.certification_attempts[],
            discarded_uncertified = stats.uncertified_discards[],
            valid_starts = isempty(stats.solutions) ? length(results) :
                first(stats.solutions),
            trace_collected = traced,
            trace_paths = traced ? length(results) : MS.trace_paths,
            trace_dropped = traced ? 0 : MS.trace_dropped,
            seed,
            certified_check = !(MS.options.duplicate_check isa HeuristicDuplicates),
            fruitless_bound = fruitless_bound(stats),
        ),
        stats.permutations,
        MS.options.equivalence_classes,
        traced ? stats.traced_residual : 0.0,
        MS.options.trace_tol,
    )
end

"""
    solve(F, alg::Monodromy; run...)

Solve a polynomial system `F(x; p)` by monodromy: track loops in the parameter
space of `F` from the start solutions and base of `alg` to find new solutions.
With `Monodromy()`, which has neither, a start pair `(x₀, p₀)` is computed, which
needs the parameters to occur *linearly* in `F`; [`base_point`](@ref) returns
the parameters it drew.

With an [`AffineSubspace`](@ref) `L` as the base, the system `[F(x); L(x)] = 0` is
solved instead. To start from neither points nor `L`, compute a witness set with
`Witness(; solver = Monodromy(), dim)` of NumericalAlgebraicGeometry. See also [`Continuation`](@ref) for the `coords`
option.

The `executor` is a [`SerialExecutor`](@ref), `ThreadedExecutor` or
`DistributedExecutor`. Only the loop tracking is handed out; loop
generation, deduplication and the trace test always run in the calling process.
`ThreadedExecutor` is the default and the faster of the two on one
machine, since a loop costs about as much to hand to another process as to track.

See [`Monodromy`](@ref) for the options.
"""
function solve(
        F::S,
        alg::Monodromy{DC, MO, NoBase},
        run::RunSettings{E},
    )::MonodromyResult{S, Vector{ComplexF64}} where {
        S <: CloneableSystem, DC, MO, E <: AbstractExecutor,
    }
    check_monodromy_base(Vector{ComplexF64}, alg.coords, alg.options.group_actions)
    G = monodromy_system(F)
    nparameters(G) > 0 || throw(
        ArgumentError(
            "The system has no parameters, so there is no parameter space to " *
                "track loops in. To compute a witness set of a component by " *
                "monodromy, use `Witness(; solver = Monodromy(), dim)` of " *
                "NumericalAlgebraicGeometry.",
        ),
    )
    # A tagged stream, uncorrelated with the loop draws `monodromy_solve!` seeds from
    # `seed`.
    rng = tagged_rng(seed(run), 0x0000_0001)
    if G isa System
        ev = system_evaluator(G)
        start_pair = monodromy_start_pair(G, rng, ev)
        return monodromy_parameters(F, G, [start_pair.x], start_pair.p, alg, run, rng, ev)
    end
    start_pair = monodromy_start_pair(G, rng)
    return monodromy_parameters(F, G, [start_pair.x], start_pair.p, alg, run, rng)
end

function solve(
        F::S,
        alg::Monodromy{DC, MO, Vector{ComplexF64}},
        run::RunSettings{E},
    )::MonodromyResult{S, Vector{ComplexF64}} where {
        S <: CloneableSystem, DC, MO, E <: AbstractExecutor,
    }
    return monodromy_parameters(
        F, monodromy_system(F), alg.starts, alg.base, alg, run,
        tagged_rng(seed(run), 0x0000_0001),
    )
end

function solve(
        F::S,
        alg::Monodromy{DC, MO, AffineSubspace{ComplexF64}},
        run::RunSettings{E},
    )::MonodromyResult{S, AffineSubspace{ComplexF64}} where {
        S <: CloneableSystem, DC, MO, E <: AbstractExecutor,
    }
    return monodromy_subspace(
        F, monodromy_system(F), alg.starts, alg.base, alg, run,
        tagged_rng(seed(run), 0x0000_0001),
    )
end


function monodromy_parameters(
        F::FS, G::SystemLike, S::AbstractVector{<:AbstractVector}, p, alg::Monodromy,
        run::RunSettings{E}, rng::Random.AbstractRNG,
        ev::SystemEvaluator = system_evaluator(G),
    )::MonodromyResult{FS, Vector{ComplexF64}} where {
        FS, E <: AbstractExecutor,
    }
    cp = convert(Vector{ComplexF64}, p)
    np = nparameters(G)
    np > 0 || throw(
        ArgumentError(
            "The system has no parameters, so there is no parameter space to " *
                "track loops in. To compute a witness set of a component by " *
                "monodromy, use `Witness(; solver = Monodromy(), dim)` of " *
                "NumericalAlgebraicGeometry.",
        ),
    )
    length(cp) == np || throw(
        ArgumentError("The base parameter vector has length $(length(cp)), expected $np."),
    )
    n = nvariables(G)
    all(x -> length(x) == n, S) || throw(
        ArgumentError("Each start solution must have length $n."),
    )
    return with_monodromy_solver(
        G, cp, alg.options, algorithm_tracker_options(alg), rng, S, ev,
    ) do MS
        monodromy_solve!(MS, F, S, cp, alg, run)
    end
end

function monodromy_subspace(
        F::FS, G::SystemLike, S::AbstractVector{<:AbstractVector}, L, alg::Monodromy,
        run::RunSettings{E}, rng::Random.AbstractRNG,
    )::MonodromyResult{FS, AffineSubspace{ComplexF64}} where {
        FS, E <: AbstractExecutor,
    }
    check_parameter_free(F, "`Monodromy` over a subspace")
    cp = convert(AffineSubspace{ComplexF64}, L)
    n = nvariables(G)
    ambient_dim(cp) == n || throw(
        ArgumentError(
            "The subspace lives in dimension $(ambient_dim(cp)), expected $n.",
        ),
    )
    all(x -> length(x) == n, S) || throw(
        ArgumentError("Each start solution must have length $n."),
    )
    return with_monodromy_solver(
        G, cp, alg.options, algorithm_tracker_options(alg),
        alg.coords, rng, S,
    ) do MS
        monodromy_solve!(MS, F, S, cp, alg, run)
    end
end
