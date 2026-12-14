"""
    AbstractExecutor

Supertype of the executors that decide where paths are tracked:
[`SerialExecutor`](@ref), [`ThreadedExecutor`](@ref) and
[`DistributedExecutor`](@ref). Every executor returns the same results for one
seeded problem. An executor is a run keyword, `executor`, never part of an
algorithm.
"""
abstract type AbstractExecutor end

"""
    SerialExecutor()

Execute path tracking sequentially in a single task.
Useful for debugging and reproducibility.
"""
struct SerialExecutor <: AbstractExecutor end

"""
    ThreadedExecutor(; ntasks = Threads.nthreads())

Execute path tracking in parallel on `ntasks` tasks.
Each task gets its own worker state, built from the work unit.

`ntasks` is between `1` and `Threads.nthreads()`. Path tracking is CPU-bound, so
extra tasks would waste memory (each holds a full worker state) with no
throughput gain.
"""
struct ThreadedExecutor <: AbstractExecutor
    ntasks::Int
    function ThreadedExecutor(; ntasks::Int = Threads.nthreads())
        check_option(
            1 <= ntasks <= Threads.nthreads(), :ntasks, ntasks,
            "between 1 and Threads.nthreads() = $(Threads.nthreads())",
        )
        return new(ntasks)
    end
end

# Only `ThreadedExecutor` states a local task count; any other executor distributes
# elsewhere.
"""
    local_ntasks(exec::AbstractExecutor) -> Int

Number of local Julia tasks `exec` permits on the current process.
"""
local_ntasks(::SerialExecutor)::Int = 1
local_ntasks(exec::ThreadedExecutor)::Int = exec.ntasks
local_ntasks(::AbstractExecutor)::Int = Threads.nthreads()

"""
    DistributedExecutor(worker_ids = Int[]; ntasks = typemax(Int), batch_size = typemax(Int))

Execute path tracking across several Julia processes, each process internally
threaded. Requires `Distributed`:

```julia
using Distributed
addprocs(4)
@everywhere using HomotopyContinuation
solve(F, TotalDegree(); executor = DistributedExecutor())
```

Every process must have `HomotopyContinuation` loaded, hence the
`@everywhere`.

Work items are handed out in batches through a channel, so a process that draws
a run of expensive items does not hold up the others. Each result is stored at
its global index, so the returned [`Result`](@ref) is identical to the one
[`SerialExecutor`](@ref) produces.

`worker_ids` are the processes to track on. Empty means `Distributed.workers()`,
resolved when the solve starts rather than when the executor is built; if no
worker process was started the solve errors instead of running on the driver.
Naming the driver in `worker_ids` is allowed.

## Options

* `ntasks = typemax(Int)`: the most tasks each process runs, as for
  [`ThreadedExecutor`](@ref); each process runs `min(ntasks, Threads.nthreads())` with
  its own thread count, which only that process knows. The default runs one task
  per thread. At least `1`.
* `batch_size = typemax(Int)`: the most work items per message to a process, on
  every route: paths for a solve, queries for [`membership`](@ref), loops for
  [`Monodromy`](@ref). A batch holds
  `min(batch_size, max(cld(n, 8p), min(t, cld(n, p))))` items, for `n` items,
  `p` processes and at most `t` tasks on a process: at least eight batches per
  process, but never fewer items than a process has tasks. The default sets no
  further bound. At least `1`.

[`Monodromy`](@ref) is scheduled differently: the calling process keeps the job
queue, the deduplication and the trace test, and hands out the loops in rounds
of four per task, each round in batches as above. A round is admitted in job
order before the next is sent, which also bounds how many loops still run after
a stopping criterion is met.
"""
struct DistributedExecutor <: AbstractExecutor
    worker_ids::Vector{Int}
    ntasks::Int
    batch_size::Int
    function DistributedExecutor(
            worker_ids::AbstractVector{<:Integer} = Int[];
            ntasks::Int = typemax(Int),
            batch_size::Int = typemax(Int),
        )
        check_option(ntasks >= 1, :ntasks, ntasks, "at least 1")
        check_option(batch_size >= 1, :batch_size, batch_size, "at least 1")
        return new(Vector{Int}(worker_ids), ntasks, batch_size)
    end
end

"""
    ntasks(executor) -> Int

The most tasks `executor` runs on one process: `1` for a [`SerialExecutor`](@ref),
the `ntasks` of a [`ThreadedExecutor`](@ref) or a [`DistributedExecutor`](@ref).
"""
ntasks(::SerialExecutor)::Int = 1
ntasks(exec::Union{ThreadedExecutor, DistributedExecutor})::Int = exec.ntasks

"""
    batch_size(executor::DistributedExecutor) -> Int

The most work items a [`DistributedExecutor`](@ref) sends to a process in one
message.
"""
batch_size(exec::DistributedExecutor)::Int = exec.batch_size

"""
    worker_ids(executor::DistributedExecutor) -> Vector{Int}

The processes a [`DistributedExecutor`](@ref) tracks on: the ones it was built with,
or every worker process when it was built with none. Needs `Distributed`.
"""
function worker_ids end

Base.show(io::IO, exec::SerialExecutor) = show_call(io, exec, SerialExecutor())
Base.show(io::IO, exec::ThreadedExecutor) = show_call(io, exec, ThreadedExecutor())
Base.show(io::IO, exec::DistributedExecutor) =
    show_call(io, exec, DistributedExecutor(), 1)

# An extension method that overwrites a method cannot be precompiled, so these
# untyped fallbacks are strictly less specific than the extension's.
@noinline function distributed_ext_missing()
    throw(
        ArgumentError(
            "`DistributedExecutor` needs the Distributed extension. Run " *
                "`using Distributed` (and `@everywhere using " *
                "HomotopyContinuation` or `@everywhere using " *
                "HomotopyContinuationCore` on the worker processes).",
        ),
    )
end
