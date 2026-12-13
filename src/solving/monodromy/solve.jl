update_progress!(
    ::NoProgress, stats::MonodromyStatistics, queued::Int, solutions::Int, finish::Bool,
) = nothing
function update_progress!(
        progress::ProgressSpinner,
        stats::MonodromyStatistics,
        queued::Int,
        solutions::Int,
        finish::Bool,
    )
    if finish
        ProgressMeter.update!(progress, solutions)
        showvalues = make_showvalues(stats, queued, solutions)
        ProgressMeter.finish!(progress; showvalues = showvalues)
    else
        # ProgressMeter infers these as `Float64` and `Real`; narrowing keeps
        # arithmetic dispatch out of monodromy's compiled code.
        tlast = progress.tlast::Float64
        dt = progress.dt::Float64
        time() > tlast + dt || return nothing
        showvalues = make_showvalues(stats, queued, solutions)
        ProgressMeter.update!(progress, solutions; showvalues = showvalues)
    end
    return nothing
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

# The in-run trace is taken on unrefined loop endpoints, so only the error-bounded
# `trace_test` of the returned points proves a point missing.
function confirm_incomplete!(
        F::System, L::AffineSubspace{ComplexF64}, results::Vector{PathResult},
        chart::Vector{ComplexF64}, trace_tol::Float64, tracker_options::TrackerOptions,
        stats::MonodromyStatistics, seed::UInt32, trace_vars::Int = nvariables(F),
    )::MonodromyCode.T
    opts, run = trace_test_settings(;
        trace_tol, tracker_options, executor = SerialExecutor(), seed, show_progress = false,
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
    stats::MonodromyStatistics, seed::UInt32, ::Int = 0,
) = MonodromyCode.MAX_LOOPS_NO_PROGRESS

collects_trace(::MonodromySolver{Vector{ComplexF64}}, ::Int)::Bool = false
collects_trace(MS::MonodromySolver{AffineSubspace{ComplexF64}}, loop_id::Int)::Bool =
    MS.options.stop_on_trace_test && nloops(MS) == loop_id

monodromy_job(
    MS::MonodromySolver, id::Int, loop_id::Int, results::Vector{PathResult},
) = MonodromyJob(
    id, loop_id, loop(MS, loop_id), results[id], collects_trace(MS, loop_id),
)

function admit!(
        MS::MonodromySolver{P}, ws::MonodromyWorkerState{P}, results::Vector{PathResult},
        jobs::Vector{MonodromyJob{P}}, r::MonodromyJobResult,
        rng::Random.MersenneTwister,
    )::Nothing where {P}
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
        return nothing
    end
    loop_tracked!(stats)

    candidate = certify_candidate(MS, r)
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    got_added = disable_sigint() do
        slot, added = add_tracked_result!(MS, ws, results, r, candidate)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        slot != 0 && count_track!(stats, r.loop_id, r.id, slot)
        added
    end
    got_added || return nothing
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

# Two chains run side by side from generation 1. A subspace run keeps one loop per
# generation, which its trace test sums over.
opens_second_loop(MS::MonodromySolver{Vector{ComplexF64}})::Bool =
    nloops(MS) == 1 && !MS.options.single_loop_per_start_solution
opens_second_loop(::MonodromySolver{AffineSubspace{ComplexF64}})::Bool = false

path_worker(work::LoopWork) = work.builder()

function (::LoopWork)(
        ws::MonodromyWorkerState{P}, job::MonodromyJob{P},
    )::MonodromyJobResult where {P}
    return track_loop!(ws, job)
end

mutable struct LoopAdmission{P, S <: MonodromySolver{P}, PR}
    const MS::S
    const results::Vector{PathResult}
    const jobs::Vector{MonodromyJob{P}}
    const rng::Random.MersenneTwister
    const t₀::Float64
    const progress::PR
    code::MonodromyCode.T
end

function (a::LoopAdmission{P})(
        ws::MonodromyWorkerState{P}, k::Int, r::MonodromyJobResult,
    )::Bool where {P}
    MS = a.MS
    opts = MS.options
    admit!(MS, ws, a.results, a.jobs, r, a.rng)
    update_progress!(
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

"""
    with_loop_trackers(f, exec, work::PathWork, ::Type{J})

`f(trackers)` with the trackers that [`map_queue!`](@ref) runs queues of jobs of
type `J` on for the executor `exec`: the executor itself for `SerialExecutor` and
`ThreadedExecutor`. An executor that tracks elsewhere extends this function to set up its
processes for the duration of `f`.
"""
with_loop_trackers(f::F, exec::Union{SerialExecutor, ThreadedExecutor}, ::PathWork, ::Type) where {F} =
    f(exec)

function with_loop_trackers(f, exec::DistributedExecutor, work, J)
    Base.@nospecialize f exec work J
    return distributed_ext_missing()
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
        trackers::T, MS::MonodromySolver{P}, results::Vector{PathResult}, seed::UInt32,
        progress::PR,
    )::MonodromyCode.T where {T, P, PR}
    rng = Random.MersenneTwister(seed)
    jobs = MonodromyJob{P}[]
    t₀ = time()
    retcode = MonodromyCode.IN_PROGRESS
    while retcode == MonodromyCode.IN_PROGRESS
        loop_finished!(MS.statistics, length(results))
        retcode = generation_stop(MS, results)
        retcode == MonodromyCode.IN_PROGRESS || break

        add_loop!(MS, rng, results)
        reset_trace!(MS)
        empty!(jobs)
        for i in eachindex(results)
            push!(jobs, monodromy_job(MS, i, nloops(MS), results))
        end
        admission = LoopAdmission(
            MS, results, jobs, rng, t₀, progress, MonodromyCode.IN_PROGRESS,
        )
        max_jobs = generation_max_jobs(MS, length(jobs))
        map_queue!(trackers, MS.pool, MS.work, jobs, admission, max_jobs)
        retcode = admission.code
    end
    update_progress!(progress, MS.statistics, 0, length(results), true)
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
    run.show_progress &&
        return monodromy_with_progress!(MS, F, X, p, run.seed, run.executor, warning)
    return monodromy_without_progress!(MS, F, X, p, run.seed, run.executor, warning)
end


function make_monodromy_progress(MS::MonodromySolver)::ProgressSpinner
    desc = if MS.options.equivalence_classes
        "Solutions (modulo group action) found:"
    else
        "Solutions found:"
    end
    return make_progress_spinner(desc, 0.4, false)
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
    return with_loop_trackers(exec, MS.work, MonodromyJob{P}) do trackers
        run_generations!(trackers, MS, results, seed, progress)
    end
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
    reset_certified!(MS)
    reset_trace!(MS)
    reset_loops!(MS)
    results = check_start_solutions!(MS, X)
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
            MS.work.builder.tracker_options, stats, seed, size(MS.trace, 1),
        )
    end
    traced = !isempty(results) && stats.traced_solutions == length(results)
    groups = projective_groups(F, chart)
    return MonodromyResult(
        retcode,
        PathResult[with_projective_groups(r, groups) for r in results],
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
            certified_check = MS.options.duplicate_check isa CertifiedDuplicates,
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

The `executor` is a [`SerialExecutor`](@ref), [`ThreadedExecutor`](@ref) or
[`DistributedExecutor`](@ref). Only the loop tracking is handed out; loop
generation, deduplication and the trace test always run in the calling process.
[`ThreadedExecutor`](@ref) is the default and the faster of the two on one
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
    rng = tagged_rng(run.seed, 0x0000_0001)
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
        tagged_rng(run.seed, 0x0000_0001),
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
        tagged_rng(run.seed, 0x0000_0001),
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
    cp = as_complex_subspace(L)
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
        mH, nH = MS.pool.states[1].homotopy_size
        mH < nH && throw(
            ArgumentError(
                "The homotopy for the subspace intersection is underdetermined " *
                    "($mH equations for $nH unknowns). The subspace has dimension " *
                    "$(dim(cp)), so the component dimension it implies is likely " *
                    "overstated for this system.",
            ),
        )
        monodromy_solve!(MS, F, S, cp, alg, run)
    end
end
