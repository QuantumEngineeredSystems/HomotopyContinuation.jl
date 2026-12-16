"""
    PathWork{R}

A unit of tracking work whose items each produce a result of type `R`. A work `w`
is callable as `w(state, item) -> R` on a worker state that only one task uses at
a time. A work is plain data, so it can be sent to another process, where a worker
state is built from it.
"""
abstract type PathWork{R} end

"""
    path_worker(work::PathWork)

A new worker state for `work`, the state `work(state, item)` runs on, built once
per task or process. The one method a work implements beside its call.
"""
function path_worker end

# A worker state shares nothing mutable with another; a work whose workers do
# returns `false`.
builds_independent_workers(::PathWork)::Bool = true

"""
    work_modules(work::PathWork) -> Tuple{Vararg{Module}}

Modules that must be loaded on a worker process before `work` can run there.
Defaults to `(parentmodule(typeof(work)),)`. Composite works override this to
include the modules of their wrapped work or route.
"""
work_modules(work::PathWork)::Tuple{Module} = (parentmodule(typeof(work)),)

"""
    WorkerPool(work::PathWork)

The worker states of one executor, starting with one state built from `work`. A
[`map_paths`](@ref) or [`map_queue!`](@ref) call builds further states as it needs
them and reuses them in later calls with the same work. Concurrent calls on one
pool run one after the other.
"""
struct WorkerPool{S}
    states::Vector{S}
    lock::ReentrantLock
end

WorkerPool(states::Vector{S}) where {S} = WorkerPool{S}(states, ReentrantLock())
WorkerPool{S}() where {S} = WorkerPool(S[])
WorkerPool(work::PathWork) = WorkerPool([path_worker(work)])

"""
    with_worker_state(f, pool::WorkerPool, work::PathWork)

`f(state)` on the first worker state of `pool`, built from `work` if the pool has
none, with every other use of the pool excluded until `f` returns.
"""
function with_worker_state(f::F, pool::WorkerPool, work::PathWork) where {F}
    return @lock pool.lock begin
        grow!(pool, work, 1)
        f(pool.states[1])
    end
end

function pool_ntasks(ntasks::Int, work::PathWork, n::Int)::Int
    builds_independent_workers(work) || return 1
    return max(min(ntasks, n), 1)
end

# A failed build leaves no undefined slot behind.
function grow!(pool::WorkerPool, work::PathWork, want::Int)::Nothing
    have = length(pool.states)
    have >= want && return nothing
    resize!(pool.states, want)
    try
        if want == have + 1
            pool.states[want] = path_worker(work)
        else
            tasks = Task[Threads.@spawn(build_state!(pool, work, t)) for t in (have + 1):want]
            wait_tasks(tasks)
        end
    catch
        resize!(pool.states, have)
        rethrow()
    end
    return nothing
end

function build_state!(pool::WorkerPool, work::PathWork, t::Int)::Nothing
    pool.states[t] = path_worker(work)
    return nothing
end

# Every task finishes before the call returns, so none still holds a pool state.
# An interrupt calls `cancel()` and is rethrown once every task has finished.
function wait_all(cancel::F, tasks::Vector{Task})::Nothing where {F}
    interrupted = false
    for t in tasks
        while !istaskdone(t)
            try
                wait(t)
            catch e
                e isa InterruptException || break
                interrupted = true
                cancel()
            end
        end
    end
    interrupted && throw(InterruptException())
    return nothing
end

function wait_tasks(tasks::Vector{Task})::Nothing
    wait_all(Returns(nothing), tasks)
    for t in tasks
        istaskfailed(t) && throw(TaskFailedException(t))
    end
    return nothing
end

# `report(i, r)` sees each admitted result once, never concurrently; `stop(r)` is pure.

struct NoReport end

(::NoReport)(::Int, _)::Nothing = nothing

mutable struct PathReport{P}
    const progress::P
    const stats::ProgressStats
    tracked::Int
    const atomic_tracked::Threads.Atomic{Int}
    const atomic_nonsingular::Threads.Atomic{Int}
    const atomic_singular::Threads.Atomic{Int}
    const atomic_nonsingular_real::Threads.Atomic{Int}
    const atomic_singular_real::Threads.Atomic{Int}
    const next_draw_ns::Threads.Atomic{UInt64}
    const dt_ns::UInt64
    const draw_lock::ReentrantLock
end

function progress_dt_ns(progress::ProgressBar)::UInt64
    return round(UInt64, clamp(progress.core.dt, 0.0, 1.0e9) * 1.0e9)
end
progress_dt_ns(::Any)::UInt64 = UInt64(200_000_000)

function PathReport(progress::P) where {P}
    dt_ns = progress_dt_ns(progress)
    return PathReport{P}(
        progress,
        ProgressStats(),
        0,
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{UInt64}(time_ns() + dt_ns + UInt64(300_000_000)),
        dt_ns,
        ReentrantLock(),
    )
end

function (r::PathReport)(::Int, pr::PathResult)::Nothing
    r.tracked += 1
    update_progress!(r.progress, r.tracked, r.stats, pr)
    return nothing
end

struct StepReport{P}
    progress::P
    base::Int
    count::Threads.Atomic{Int}
    next_draw_ns::Threads.Atomic{UInt64}
    dt_ns::UInt64
    draw_lock::ReentrantLock
end

function StepReport(progress::P) where {P}
    dt_ns = progress_dt_ns(progress)
    base = progress isa ProgressBar ? progress.counter : 0
    return StepReport{P}(
        progress,
        base,
        Threads.Atomic{Int}(0),
        Threads.Atomic{UInt64}(time_ns() + dt_ns + UInt64(300_000_000)),
        dt_ns,
        ReentrantLock(),
    )
end

(r::StepReport{NoProgress})(::Int, _)::Nothing = nothing
function (r::StepReport)(::Int, _)::Nothing
    Threads.atomic_add!(r.count, 1)
    next_progress!(r.progress)
    return nothing
end

path_report(::NoProgress)::NoReport = NoReport()
path_report(progress::ProgressBar)::PathReport{ProgressBar} = PathReport(progress)

struct NoStop end

(::NoStop)(_)::Bool = false

"""
    has_early_stop(stop) -> Bool

Return `true` when `stop` may terminate a [`map_paths`](@ref) call early before all
items finish.
"""
has_early_stop(::NoStop)::Bool = false
has_early_stop(_)::Bool = true

"""
    stops_after(stop, r) -> Bool

Whether the result `r` ends a [`map_paths`](@ref) call under the criterion `stop`:
the results at the positions before and at `r` are returned and none after.
"""
stops_after(::NoStop, _)::Bool = false
stops_after(::NoStop, ::PathResult)::Bool = false
stops_after(stop::EarlyStop, r::PathResult)::Bool = is_success(r) && stop.f(r)
stops_after(stop::S, r::PathResult) where {S} = is_success(r) && stop(r)::Bool

# Unordered atomic progress reporting is used only when `stop === NoStop()` (every
# path is guaranteed to belong to the returned vector unless an error occurs) and
# `report` is one of the internal display reporters. Custom callbacks or early-stop
# runs keep the strict-order `PathLedger`.
is_unordered_report(::NoReport, ::NoStop)::Bool = true
is_unordered_report(::StepReport{NoProgress}, ::NoStop)::Bool = true
is_unordered_report(::PathReport{ProgressBar}, ::NoStop)::Bool = true
is_unordered_report(::StepReport{ProgressBar}, ::NoStop)::Bool = true
is_unordered_report(_, _)::Bool = false

report_unordered!(::NoReport, ::Int, _)::Nothing = nothing
report_unordered!(::StepReport{NoProgress}, ::Int, _)::Nothing = nothing

function draw_atomic_path_progress!(
        r::PathReport{ProgressBar}, count::Int = r.atomic_tracked[],
    )::Nothing
    update_progress!(
        r.progress, count,
        r.atomic_nonsingular[],
        r.atomic_singular[],
        r.atomic_nonsingular_real[],
        r.atomic_singular_real[],
    )
    return nothing
end

function report_unordered!(r::PathReport{ProgressBar}, ::Int, pr::PathResult)::Nothing
    if is_success(pr)
        rl = is_real(pr)
        if counts_as_singular(pr)
            Threads.atomic_add!(r.atomic_singular, 1)
            rl && Threads.atomic_add!(r.atomic_singular_real, 1)
        else
            Threads.atomic_add!(r.atomic_nonsingular, 1)
            rl && Threads.atomic_add!(r.atomic_nonsingular_real, 1)
        end
    end
    Threads.atomic_add!(r.atomic_tracked, 1)
    if time_ns() >= r.next_draw_ns[]
        if trylock(r.draw_lock)
            try
                # Cap in-loop draws below `r.progress.n` so `flush_report!` performs the
                # single authoritative final draw after all worker atomics have settled.
                c = min(r.atomic_tracked[], r.progress.n - 1)
                c > r.progress.counter && draw_atomic_path_progress!(r, c)
                r.next_draw_ns[] = time_ns() + r.dt_ns
            finally
                unlock(r.draw_lock)
            end
        end
    end
    return nothing
end

function report_unordered!(r::StepReport{ProgressBar}, ::Int, _)::Nothing
    Threads.atomic_add!(r.count, 1)
    if time_ns() >= r.next_draw_ns[]
        if trylock(r.draw_lock)
            try
                c = min(r.base + r.count[], r.progress.n - 1)
                c > r.progress.counter && update_progress!(r.progress, c)
                r.next_draw_ns[] = time_ns() + r.dt_ns
            finally
                unlock(r.draw_lock)
            end
        end
    end
    return nothing
end

flush_report!(_)::Nothing = nothing
function flush_report!(r::PathReport{ProgressBar})::Nothing
    ntracked = r.atomic_tracked[]
    ntracked > 0 && r.progress.counter < ntracked && draw_atomic_path_progress!(r)
    return nothing
end
function flush_report!(r::StepReport{ProgressBar})::Nothing
    c = r.count[]
    target = r.base + c
    c > 0 && r.progress.counter < target && update_progress!(r.progress, target)
    return nothing
end

# Results are reported in position order, so a path above the final stop is never
# reported.
mutable struct PathLedger
    const lock::ReentrantLock
    const done::BitVector
    reported::Int
    failed_at::Int
    const failed::Vector{Task}
end

PathLedger(n::Int, done_len::Int = n) = PathLedger(ReentrantLock(), falses(done_len), 0, n + 1, Task[])

function report_done!(
        report::P, ledger::PathLedger, results::Vector{R}, idxs::UnitRange{Int}, k::Int,
        stop_at::Threads.Atomic{Int}, stop::S,
    )::Nothing where {P, R, S}
    if is_unordered_report(report, stop)
        report_unordered!(report, idxs[k], results[k])
        return nothing
    end
    @lock ledger.lock begin
        ledger.done[k] = true
        while ledger.reported < min(stop_at[], length(results)) &&
                ledger.done[ledger.reported + 1]
            ledger.reported += 1
            try
                report(idxs[ledger.reported], results[ledger.reported])
            catch
                # The failure belongs to the reported position, whichever task delivered it.
                record_failure!(ledger, ledger.reported)
                Threads.atomic_min!(stop_at, ledger.reported)
                rethrow()
            end
        end
    end
    return nothing
end

function record_failure!(ledger::PathLedger, k::Int)::Nothing
    @lock ledger.lock begin
        if k < ledger.failed_at
            ledger.failed_at = k
            empty!(ledger.failed)
            push!(ledger.failed, current_task())
        end
    end
    return nothing
end

"""
    map_paths(exec::AbstractExecutor, pool::WorkerPool, work::PathWork{R}, idxs::UnitRange{Int};
              progress = NoProgress(), report, stop) -> Vector{R}
    map_paths(exec, pool::WorkerPool, work::PathWork{R}, idxs::UnitRange{Int}, report, stop) -> Vector{R}
    map_paths(ntasks::Int, pool, work, idxs, report = no report, stop = never) -> Vector{R}

The results of `work` at the items `idxs`, in order, computed with the states of
`pool` on the executor `exec` or on `ntasks` local tasks. `report(i, r)` sees each
returned result once, in position order and never concurrently; by default each
result advances `progress` via [`next_progress!`](@ref). If
[`stops_after`](@ref)`(stop, r)` holds for a result, the returned vector ends at
the first such position. The returned results are the same for every executor and
task count; a failure is rethrown only if the computation in position order
reaches it. An executor extends the six-argument form to distribute the items.
"""
function map_paths end

function map_paths(
        exec::AbstractExecutor, pool::WorkerPool, work::W, idxs::UnitRange{Int};
        progress = NoProgress(), report = StepReport(progress), stop = NoStop(),
    ) where {W <: PathWork}
    return map_paths(exec, pool, work, idxs, report, stop)
end

# Indices are claimed in increasing order, so the computed prefix `idxs[1:k]` up to
# the first stop is the same for every executor and task count.
map_paths(::SerialExecutor, pool::WorkerPool, work::W, idxs::UnitRange{Int}, report::P, stop::S) where {W, P, S} =
    map_paths(1, pool, work, idxs, report, stop)
map_paths(exec::ThreadedExecutor, pool::WorkerPool, work::W, idxs::UnitRange{Int}, report::P, stop::S) where {W, P, S} =
    map_paths(exec.ntasks, pool, work, idxs, report, stop)

function map_paths(::DistributedExecutor, pool, work, idxs, report, stop)
    Base.@nospecialize pool work idxs report stop
    return distributed_ext_missing()
end

function map_paths(
        ntasks::Int, pool::WorkerPool, work::W, idxs::UnitRange{Int},
        report::P = NoReport(), stop::S = NoStop(),
    ) where {R, W <: PathWork{R}, P, S}
    n = length(idxs)
    results = Vector{R}(undef, n)
    n == 0 && return results
    return @lock pool.lock map_locked!(results, ntasks, pool, work, idxs, report, stop)
end

function compact_states!(
        states::Vector{S}, have::Int, built::Vector{Bool},
    )::Nothing where {S}
    n = length(states)
    @inbounds for i in (have + 1):n
        built[i] || @goto compact
    end
    return nothing
    @label compact
    w = have
    @inbounds for i in (have + 1):n
        if built[i]
            w += 1
            w != i && (states[w] = states[i])
        end
    end
    resize!(states, w)
    return nothing
end

# Avoid OpenBLAS multi-thread oversubscription when multiple Julia tasks track in parallel.
# Reference-counted under a lock so concurrent or nested `map_paths`/`map_queue!` calls never
# toggle `openblas_set_num_threads` while another tracked pool is actively executing BLAS calls.
mutable struct BLASThreadGuard
    const lock::ReentrantLock
    active::Int
    saved_threads::Int
end

const BLAS_THREAD_GUARD = BLASThreadGuard(ReentrantLock(), 0, 1)

function acquire_single_threaded_blas()::Nothing
    @lock BLAS_THREAD_GUARD.lock begin
        if BLAS_THREAD_GUARD.active == 0
            prev = LA.BLAS.get_num_threads()
            BLAS_THREAD_GUARD.saved_threads = prev
            prev != 1 && LA.BLAS.set_num_threads(1)
        end
        BLAS_THREAD_GUARD.active += 1
    end
    return nothing
end

function release_single_threaded_blas()::Nothing
    @lock BLAS_THREAD_GUARD.lock begin
        BLAS_THREAD_GUARD.active -= 1
        if BLAS_THREAD_GUARD.active == 0
            saved = BLAS_THREAD_GUARD.saved_threads
            saved != 1 && LA.BLAS.set_num_threads(saved)
        end
    end
    return nothing
end

function map_locked!(
        results::Vector{R}, ntasks::Int, pool::WorkerPool, work::W, idxs::UnitRange{Int},
        report::P, stop::S,
    )::Vector{R} where {R, W, P, S}
    n = length(idxs)
    nt = pool_ntasks(ntasks, work, n)
    if nt == 1
        grow!(pool, work, 1)
        return map_inline!(results, pool.states[1], work, idxs, report, stop)
    end

    acquire_single_threaded_blas()
    try
        have = length(pool.states)
        built = fill(false, nt)
        if have < nt
            resize!(pool.states, nt)
        end
        counter = Threads.Atomic{Int}(0)
        stop_at = Threads.Atomic{Int}(n + 1)
        unordered = is_unordered_report(report, stop)
        ledger = PathLedger(n, unordered ? 0 : n)
        tasks = Task[
            Threads.@spawn(
                claim_paths!(
                    results, pool, built, t, t > have, work, idxs, report, stop, counter,
                    stop_at, ledger,
                )
            ) for t in 1:nt
        ]
        try
            wait_all(() -> Threads.atomic_xchg!(stop_at, 0), tasks)
        finally
            have < nt && compact_states!(pool.states, have, built)
        end
        # A failure above the stop position is one the inline loop never reaches.
        ledger.failed_at <= min(stop_at[], n) && throw(TaskFailedException(only(ledger.failed)))
        unordered && flush_report!(report)
        return resize!(results, min(stop_at[], n))
    finally
        release_single_threaded_blas()
    end
end

function map_inline!(
        results::Vector{R}, state::T, work::W, idxs::UnitRange{Int}, report::P, stop::S,
    )::Vector{R} where {R, T, W, P, S}
    for k in eachindex(results, idxs)
        r = work(state, idxs[k])
        results[k] = r
        report(idxs[k], r)
        stops_after(stop, r) && return resize!(results, k)
    end
    return results
end

# `stop_at` only decreases, so a position claimed below its final value is computed.
# A failing position lowers `stop_at` to itself and the positions below still run; a
# failed worker build fails at position `0` and leaves its slot for `compact_states!`.
function claim_paths!(
        results::Vector{R}, pool::WorkerPool{T}, built::Vector{Bool}, t::Int, build::Bool,
        work::W, idxs::UnitRange{Int}, report::P, stop::S,
        counter::Threads.Atomic{Int}, stop_at::Threads.Atomic{Int}, ledger::PathLedger,
    )::Nothing where {R, T, W, P, S}
    k = 0
    try
        state = if build
            st = path_worker(work)::T
            pool.states[t] = st
            built[t] = true
            st
        else
            pool.states[t]
        end
        while true
            k = Threads.atomic_add!(counter, 1) + 1
            k >= stop_at[] && break
            r = work(state, idxs[k])
            results[k] = r
            stops_after(stop, r) && Threads.atomic_min!(stop_at, k)
            report_done!(report, ledger, results, idxs, k, stop_at, stop)
        end
    catch
        record_failure!(ledger, k)
        Threads.atomic_min!(stop_at, k)
        rethrow()
    end
    return nothing
end

"""
    map_queue!(workers, pool::WorkerPool, work::PathWork{R}, jobs::Vector{J}, admit,
               max_jobs::Int = typemax(Int))

Run `work` on each job of the queue `jobs` and hand every result in job order to
`admit(state, k, r)`, which may append to `jobs` and returns `true` to stop the
queue. `workers` is an executor or a task count, or what
[`with_queue_workers`](@ref) passes to its function, and `max_jobs` bounds the
total number of jobs the queue can reach. The admissions, and so the jobs and
the stop, are the same for every executor and task count.
"""
function map_queue! end

# Positions are claimed in increasing order and a task waits while an admission may
# still append, so jobs, admissions and the stop are the same for every executor.
map_queue!(
    ::SerialExecutor, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
    max_jobs::Int = typemax(Int),
) where {W, J, A} = map_queue!(1, pool, work, jobs, admit, max_jobs)
map_queue!(
    exec::ThreadedExecutor, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
    max_jobs::Int = typemax(Int),
) where {W, J, A} = map_queue!(exec.ntasks, pool, work, jobs, admit, max_jobs)
map_queue!(
    trackers, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A, ::Int,
) where {W, J, A} = map_queue!(trackers, pool, work, jobs, admit)

# Every field is guarded by `cond`.
mutable struct QueueLedger{R}
    const cond::Threads.Condition
    const pending::Dict{Int, R}
    const tasks::Vector{Task}
    const max_nt::Int
    const have::Int
    spawned::Int
    busy::Int
    claimed::Int
    admitted::Int
    stop_at::Int
    failed_at::Int
    const failed::Vector{Task}
end

QueueLedger{R}(max_nt::Int, have::Int) where {R} = QueueLedger{R}(
    Threads.Condition(), Dict{Int, R}(), Task[], max_nt, have, 0, 0, 0, 0,
    typemax(Int), typemax(Int), Task[],
)

function map_queue!(
        ntasks::Int, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
        max_jobs::Int = typemax(Int),
    )::Nothing where {R, W <: PathWork{R}, J, A}
    return @lock pool.lock queue_locked!(ntasks, pool, work, jobs, admit, max_jobs)
end

function wait_queue!(ledger::QueueLedger)::Nothing
    interrupted = false
    idx = 1
    while true
        done = @lock ledger.cond idx > length(ledger.tasks)
        done && break
        t = @lock ledger.cond ledger.tasks[idx]
        while !istaskdone(t)
            try
                wait(t)
            catch e
                e isa InterruptException || break
                interrupted = true
                stop_queue!(ledger, 0)
            end
        end
        idx += 1
    end
    interrupted && throw(InterruptException())
    return nothing
end

function queue_locked!(
        ntasks::Int, pool::WorkerPool, work::W, jobs::Vector{J}, admit::A,
        max_jobs::Int,
    )::Nothing where {R, W <: PathWork{R}, J, A}
    isempty(jobs) && return nothing
    max_nt = pool_ntasks(ntasks, work, max_jobs)
    if max_nt == 1
        grow!(pool, work, 1)
        return queue_inline!(pool.states[1], work, jobs, admit)
    end

    acquire_single_threaded_blas()
    try
        have = length(pool.states)
        built = fill(false, max_nt)
        have < max_nt && resize!(pool.states, max_nt)
        initial_nt = min(max_nt, length(jobs))
        ledger = QueueLedger{R}(max_nt, have)
        @lock ledger.cond begin
            ledger.spawned = initial_nt
            for t in 1:initial_nt
                push!(
                    ledger.tasks,
                    Threads.@spawn(
                        claim_jobs!(ledger, pool, built, t, t > have, 0, work, jobs, admit)
                    ),
                )
            end
        end
        try
            wait_queue!(ledger)
        finally
            have < max_nt && compact_states!(pool.states, have, built)
        end
        # A failure above the stop position is one the inline loop never reaches.
        !isempty(ledger.failed) && ledger.failed_at <= ledger.stop_at &&
            throw(TaskFailedException(only(ledger.failed)))
    finally
        release_single_threaded_blas()
    end
    return nothing
end

function queue_inline!(
        state::T, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {T, W, J, A}
    k = 0
    while k < length(jobs)
        k += 1
        admit(state, k, work(state, jobs[k]))::Bool && break
    end
    return nothing
end

function stop_queue!(ledger::QueueLedger, k::Int)::Nothing
    @lock ledger.cond begin
        ledger.stop_at = min(ledger.stop_at, k)
        notify(ledger.cond)
    end
    return nothing
end

# Called with `ledger.cond` held.
function fail_queue!(ledger::QueueLedger, k::Int)::Nothing
    if k < ledger.failed_at
        ledger.failed_at = k
        empty!(ledger.failed)
        push!(ledger.failed, current_task())
    end
    ledger.stop_at = min(ledger.stop_at, k)
    notify(ledger.cond)
    return nothing
end

function claim_jobs!(
        ledger::QueueLedger{R}, pool::WorkerPool{T}, built::Vector{Bool}, t::Int,
        build::Bool, build_fail_k::Int, work::W, jobs::Vector{J}, admit::A,
    )::Nothing where {R, T, W, J, A}
    k = build_fail_k
    taken = false
    try
        state = if build
            st = path_worker(work)::T
            pool.states[t] = st
            built[t] = true
            st
        else
            pool.states[t]
        end
        while true
            k = typemax(Int)
            job = @lock ledger.cond begin
                while ledger.claimed < ledger.stop_at - 1 &&
                        ledger.claimed == length(jobs) && ledger.admitted < length(jobs)
                    wait(ledger.cond)
                end
                (ledger.claimed >= ledger.stop_at - 1 || ledger.claimed == length(jobs)) &&
                    return nothing
                ledger.claimed += 1
                ledger.busy += 1
                taken = true
                k = ledger.claimed
                jobs[k]
            end
            r = work(state, job)
            @lock ledger.cond begin
                ledger.busy -= 1
                taken = false
                delivered_k = k
                k = typemax(Int)
                deliver!(ledger, pool, built, state, work, jobs, admit, delivered_k, r)
            end
        end
    catch
        @lock ledger.cond begin
            taken && (ledger.busy -= 1)
            fail_queue!(ledger, k)
        end
        rethrow()
    end
    return nothing
end

# Called with `ledger.cond` held.
function deliver!(
        ledger::QueueLedger{R}, pool::WorkerPool, built::Vector{Bool}, state::T, work::W,
        jobs::Vector{J}, admit::A, k::Int, r::R,
    )::Nothing where {R, T, W, J, A}
    if k == ledger.admitted + 1 && k <= ledger.stop_at
        ledger.admitted = k
        stop = try
            admit(state, k, r)::Bool
        catch
            fail_queue!(ledger, k)
            rethrow()
        end
        stop && (ledger.stop_at = min(ledger.stop_at, k))
    elseif k <= ledger.stop_at
        ledger.pending[k] = r
    end
    while ledger.admitted < ledger.stop_at
        a = ledger.admitted + 1
        haskey(ledger.pending, a) || break
        r_a = pop!(ledger.pending, a)
        ledger.admitted = a
        stop = try
            admit(state, a, r_a)::Bool
        catch
            fail_queue!(ledger, a)
            rethrow()
        end
        stop && (ledger.stop_at = min(ledger.stop_at, a))
    end
    if ledger.admitted >= ledger.stop_at && !isempty(ledger.pending)
        empty!(ledger.pending)
    end
    unclaimed = max(min(ledger.stop_at - 1, length(jobs)) - ledger.claimed, 0)
    idle = ledger.spawned - ledger.busy
    spawned_now = 0
    if unclaimed > idle && ledger.spawned < ledger.max_nt
        old_nt = ledger.spawned
        want = min(ledger.max_nt, old_nt + (unclaimed - idle))
        ledger.spawned = want
        spawned_now = want - old_nt
        fail_k = ledger.admitted + 1
        for t in (old_nt + 1):want
            push!(
                ledger.tasks,
                Threads.@spawn(
                    claim_jobs!(
                        ledger, pool, built, t, t > ledger.have, fail_k, work, jobs, admit,
                    )
                ),
            )
        end
    end
    # This task claims one job itself and each newly spawned task claims one, so
    # sleeping waiters are needed only for any remaining unclaimed jobs.
    need_waiters = unclaimed - 1 - spawned_now
    if ledger.admitted >= min(ledger.stop_at, length(jobs))
        notify(ledger.cond)
    elseif need_waiters == 1
        notify(ledger.cond; all = false)
    elseif need_waiters > 1
        notify(ledger.cond)
    end
    return nothing
end

"""
    with_queue_workers(f, exec, work::PathWork, ::Type{J})

`f(workers)` with the worker handle that [`map_queue!`](@ref) runs queues of jobs of
type `J` on for the executor `exec`: the executor itself for `SerialExecutor` and
`ThreadedExecutor`. An executor that runs elsewhere extends this function to set up its
processes for the duration of `f`.
"""
with_queue_workers(f::F, exec::Union{SerialExecutor, ThreadedExecutor}, ::PathWork, ::Type) where {F} =
    f(exec)

function with_queue_workers(f, exec::DistributedExecutor, work, J)
    Base.@nospecialize f exec work J
    return distributed_ext_missing()
end
