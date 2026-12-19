"""
    AbstractExecutor

Supertype of the executors that decide where paths are tracked:
[`SerialExecutor`](@ref), [`ThreadedExecutor`](@ref),
[`DistributedExecutor`](@ref) and [`GPUExecutor`](@ref). Every CPU executor returns
the same results for one seeded problem; [`GPUExecutor`](@ref) matches the solution set
using GPU bulk tracking with CPU endgame handoff. An executor is a run keyword,
`executor`, never part of an algorithm.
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
  every route: paths for a solve, queries for `membership`, and items of a
  dynamic queue (such as `Monodromy` loops). A batch holds
  `min(batch_size, max(cld(n, 8p), min(t, cld(n, p))))` items, for `n` items,
  `p` processes and at most `t` tasks on a process: at least eight batches per
  process, but never fewer items than a process has tasks. The default sets no
  further bound. At least `1`.

Dynamic queues ([`map_queue!`](@ref), used by e.g. `Monodromy`) are scheduled
differently: the calling process keeps the job queue and admits results, and
hands out items in rounds of four per task, each round in batches as above. A
round is admitted in job order before the next is sent, which also bounds how
many items still run after a stopping criterion is met.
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
    batch_size(executor::Union{DistributedExecutor, GPUExecutor}) -> Int

The most work items sent to a process in one message (`DistributedExecutor`) or launched
simultaneously on device (`GPUExecutor`).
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

"""
    GPUPrecision

Bulk tracking precision used on device by [`GPUExecutor`](@ref):

* `GPUPrecision.FLOAT64`: track paths in `ComplexF64` on device and polish endpoints in
  `ComplexF64` (with compacted on-device `ComplexDF64` iterative refinement for
  ill-conditioned algebraic endpoints).
* `GPUPrecision.MIXED`: in-kernel mixed-precision Newton iterative refinement keeping path
  state and residuals in `ComplexF64` while evaluating and factoring Jacobians in
  `ComplexF32` with cached-LU refinement sweeps, followed by `ComplexF64`/`ComplexDF64`
  endpoint polish.
* `GPUPrecision.FLOAT32`: track the bulk in `ComplexF32` on device (halves per-path
  device memory footprint and is required on FP32-only backends such as Metal), then
  escalate ill-conditioned paths and polish converged endpoints in `ComplexF64` (or in
  `ComplexDF32` on FP32-only backends).
"""
@enumx GPUPrecision::Int8 begin
    FLOAT64
    MIXED
    FLOAT32
end

"""
    GPUExecutor(backend; precision = GPUPrecision.FLOAT64, fallback = ThreadedExecutor(),
                batch_size = typemax(Int), workgroup_size = 64, min_gpu_paths = 512)

Execute path tracking on a `KernelAbstractions.Backend` (`CUDA.CUDABackend()`,
`AMDGPU.ROCBackend()`, `Metal.MetalBackend()`, `oneAPI.oneAPIBackend()`, or
`KernelAbstractions.CPU()`). Requires `Adapt` and `KernelAbstractions`:

```julia
using Adapt, KernelAbstractions, CUDA, HomotopyContinuation
solve(F, TotalDegree(); executor = GPUExecutor(CUDABackend()))
```

Regular bulk tracking and endpoint polishing run on `backend`, while singular, diverging,
or ill-conditioned paths hand off seamlessly to `fallback` so every [`EndgameTracker`](@ref)
guarantee is preserved. Lowers total-degree, polyhedral, start-target, parameter,
parameter sweeps, and vector-parameter monodromy loops; routes without a GPU
lowering (such as custom Julia homotopies or subspace monodromy) or batches smaller than
`min_gpu_paths` delegate to `fallback`.

## Options

* `precision = GPUPrecision.FLOAT64`: device bulk precision ([`GPUPrecision`](@ref)).
* `fallback = ThreadedExecutor()`: the `SerialExecutor` or `ThreadedExecutor` that
  finishes handed-off paths and tracks unsupported routes and small batches. The device
  is driven from one process, so its fallback runs on that process too.
* `batch_size = typemax(Int)`: maximum paths per device batch (automatically capped to fit
  device workspace memory when unbounded). At least `1`.
* `workgroup_size = 64`: KernelAbstractions workgroup size. At least `1`.
* `min_gpu_paths = 512`: path count below which tracking delegates directly to `fallback`
  to avoid kernel-launch overhead on tiny solves. At least `1`.
"""
struct GPUExecutor{B, F <: Union{SerialExecutor, ThreadedExecutor}} <: AbstractExecutor
    backend::B
    fallback::F
    precision::GPUPrecision.T
    batch_size::Int
    workgroup_size::Int
    min_gpu_paths::Int
    function GPUExecutor(
            backend::B;
            precision::GPUPrecision.T = GPUPrecision.FLOAT64,
            fallback::F = ThreadedExecutor(),
            batch_size::Int = typemax(Int),
            workgroup_size::Int = 64,
            min_gpu_paths::Int = 512,
        ) where {B, F <: AbstractExecutor}
        check_gpu_backend(backend)
        check_option(
            fallback isa Union{SerialExecutor, ThreadedExecutor}, :fallback, fallback,
            "a SerialExecutor or a ThreadedExecutor",
        )
        check_option(batch_size >= 1, :batch_size, batch_size, "at least 1")
        check_option(workgroup_size >= 1, :workgroup_size, workgroup_size, "at least 1")
        check_option(min_gpu_paths >= 1, :min_gpu_paths, min_gpu_paths, "at least 1")
        return new{B, F}(backend, fallback, precision, batch_size, workgroup_size, min_gpu_paths)
    end
end

local_ntasks(exec::GPUExecutor)::Int = local_ntasks(exec.fallback)
ntasks(exec::GPUExecutor)::Int = ntasks(exec.fallback)

"""
    gpu_backend(executor::GPUExecutor)

The `KernelAbstractions.Backend` targeted by `executor`.
"""
gpu_backend(exec::GPUExecutor) = exec.backend

"""
    gpu_precision(executor::GPUExecutor) -> GPUPrecision.T

The device bulk tracking precision of `executor`.
"""
gpu_precision(exec::GPUExecutor)::GPUPrecision.T = exec.precision

"""
    fallback_executor(executor::GPUExecutor) -> AbstractExecutor

The CPU executor used by `executor` for endgame handoff, small batches, and routes
without a GPU lowering.
"""
fallback_executor(exec::GPUExecutor) = exec.fallback

"""
    workgroup_size(executor::GPUExecutor) -> Int

The KernelAbstractions workgroup size configured on `executor`.
"""
workgroup_size(exec::GPUExecutor)::Int = exec.workgroup_size

"""
    min_gpu_paths(executor::GPUExecutor) -> Int

The minimum path count required for `executor` to launch on device rather than delegating
to [`fallback_executor`](@ref).
"""
min_gpu_paths(exec::GPUExecutor)::Int = exec.min_gpu_paths

batch_size(exec::GPUExecutor)::Int = exec.batch_size

function Base.show(io::IO, exec::GPUExecutor)
    print(io, "GPUExecutor(")
    show(io, exec.backend)
    first_kw = true
    if exec.precision != GPUPrecision.FLOAT64
        print(io, "; precision = ")
        show(io, exec.precision)
        first_kw = false
    end
    if exec.fallback != ThreadedExecutor()
        print(io, first_kw ? "; " : ", ", "fallback = ")
        show(io, exec.fallback)
        first_kw = false
    end
    if exec.batch_size != typemax(Int)
        print(io, first_kw ? "; " : ", ", "batch_size = ", exec.batch_size)
        first_kw = false
    end
    if exec.workgroup_size != 64
        print(io, first_kw ? "; " : ", ", "workgroup_size = ", exec.workgroup_size)
        first_kw = false
    end
    if exec.min_gpu_paths != 512
        print(io, first_kw ? "; " : ", ", "min_gpu_paths = ", exec.min_gpu_paths)
    end
    print(io, ")")
    return nothing
end

"""
    is_gpu_backend(backend) -> Bool

Whether `backend` is a device backend that a [`GPUExecutor`](@ref) can launch kernels on.
The KernelAbstractions extension returns `true` for every `KernelAbstractions.Backend`.
"""
is_gpu_backend(::Any)::Bool = false

function check_gpu_backend(backend)::Nothing
    is_gpu_backend(backend) && return nothing
    Base.get_extension(@__MODULE__, :KernelAbstractionsExt) === nothing && gpu_ext_missing()
    throw(
        ArgumentError(
            "`GPUExecutor` needs a `KernelAbstractions.Backend` such as " *
                "`CUDA.CUDABackend()` or `KernelAbstractions.CPU()`, got `$(repr(backend))`.",
        ),
    )
end

@noinline function gpu_ext_missing()
    throw(
        ArgumentError(
            "`GPUExecutor` needs the KernelAbstractions extension. Run " *
                "`using Adapt, KernelAbstractions` (together with your GPU backend " *
                "package such as `CUDA`, `AMDGPU`, `Metal`, or `oneAPI`) and pass a " *
                "`KernelAbstractions.Backend`.",
        ),
    )
end
