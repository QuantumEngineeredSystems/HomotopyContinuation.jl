function path_result_at(cache::SolveCache, i::Int)::PathResult
    return @lock cache.workers.lock begin
        grow!(cache.workers, cache.plan, 1)
        cache.plan(cache.workers.states[1], i)
    end
end

Base.eltype(::Type{<:ResultIterator}) = PathResult
Base.length(ri::ResultIterator)::Int = count(ri.mask)

function Base.iterate(ri::ResultIterator, i::Int = 1)
    j = findnext(ri.mask, i)
    j === nothing && return nothing
    return (path_result_at(ri.cache, j), j + 1)
end

Base.firstindex(::ResultIterator)::Int = 1
Base.lastindex(ri::ResultIterator)::Int = length(ri)

"""
    ri[k]

Track the `k`-th path `ri` selects, and only that one.
"""
function Base.getindex(ri::ResultIterator, k::Int)::PathResult
    1 <= k <= length(ri) || throw(BoundsError(ri, k))
    i = 0
    for _ in 1:k
        i = something(findnext(ri.mask, i + 1))
    end
    return path_result_at(ri.cache, i)
end

# A replay borrows one pool state per task, so the states are built once per cache
# and serve every replay of it and of its `restrict`s.

"""
    replay_ntasks(ri::ResultIterator)

The number of tasks [`foreach_path`](@ref) will use to replay `ri` on the executor
`ri` was built with. One whatever the executor asks for when the cache's plan
cannot hand out independent workers, which is the case for a cache built around a
caller's homotopy: the alternative is tracking it on several tasks at once. A
caller sizing its own per-task resources reads it from here. Throws an
`ArgumentError` for an iterator built with a [`DistributedExecutor`](@ref), as
[`foreach_path`](@ref) does.
"""
function replay_ntasks(ri::ResultIterator)::Int
    exec = replay_executor(ri.cache.executor)
    return builds_independent_workers(ri.cache.plan) ? local_ntasks(exec) : 1
end

# A replay hands each path to a caller's closure in this process, so it runs on the
# local executors only.
replay_executor(exec::Union{SerialExecutor, ThreadedExecutor}) = exec
replay_executor(exec::AbstractExecutor) = throw(
    ArgumentError(
        "a `ResultIterator` replays its paths in this process, on a `SerialExecutor` " *
            "or a `ThreadedExecutor`; it was built with a $(nameof(typeof(exec))). " *
            "Build it with `HC.init(F; executor = ThreadedExecutor())`.",
    ),
)

struct ReplayState{W, U}
    worker::W
    user::U
end

struct ReplayWork{F, G, P} <: PathWork{Nothing}
    f::F
    make_state::G
    work::P
    idxs::Vector{Int}
end

path_worker(w::ReplayWork) = ReplayState(path_worker(w.work), w.make_state())

builds_independent_workers(w::ReplayWork)::Bool = builds_independent_workers(w.work)

function (w::ReplayWork)(state::ReplayState, k::Int)::Nothing
    w.f(state.user, k, w.work(state.worker, w.idxs[k]))
    return nothing
end


"""
    foreach_path(f, make_state, ri::ResultIterator)

Track every path `ri` selects, on the executor `ri` was built with, and call
`f(state, k, path_result)` for each, where
`k` is the path's position in `ri`'s selection. `state` is what `make_state()`
returns, once per task.

The paths are tracked concurrently, so `f` must be thread-safe and must not depend
on the order it is called in. A path result never depends on the task count, which
is [`replay_ntasks`](@ref) bounded by the number of selected paths. An iterator
built with a [`DistributedExecutor`](@ref) is an `ArgumentError`. The worker
states come from the cache's pool and are kept for later replays. Replays and
iterations of one cache from several tasks run one after the other.
"""
function foreach_path(f::F, make_state::G, ri::ResultIterator)::Nothing where {F, G}
    exec = replay_executor(ri.cache.executor)
    @lock ri.cache.workers.lock replay_paths(f, make_state, ri, exec)
    return nothing
end

function replay_paths(
        f::F, make_state::G, ri::ResultIterator, exec::Union{SerialExecutor, ThreadedExecutor},
    )::Nothing where {F, G}
    idxs = findall(ri.mask)
    plan, workers = ri.cache.plan, ri.cache.workers
    nt = pool_ntasks(local_ntasks(exec), plan, length(idxs))
    grow!(workers, plan, nt)
    pool = WorkerPool([ReplayState(workers.states[t], make_state()) for t in 1:nt])
    map_paths(
        nt, pool, ReplayWork(f, make_state, plan, idxs), 1:length(idxs),
        NoReport(), NoStop(),
    )
    return nothing
end

function Base.show(io::IO, ri::ResultIterator)
    print(
        io, "ResultIterator over ", length(ri), " of ",
        length(ri.cache.plan.starts), " start solutions",
    )
    return
end

"""
    statistics(ri::ResultIterator) -> NamedTuple

The seed of the underlying solve, under the key `seed`.
"""
statistics(ri::ResultIterator)::@NamedTuple{seed::UInt32} = (; seed = ri.cache.plan.seed)

"""
    start_solutions(ri::ResultIterator)

The start solutions of the underlying solve, including the ones `ri` does not
track. Fresh vectors, so writing to one cannot change what a later `collect`
tracks from.
"""
start_solutions(ri::ResultIterator)::Vector{Vector{ComplexF64}} =
    start_points(ri.cache.plan.starts)

"""
    npaths(ri::ResultIterator) -> Int

The number of paths of the underlying solve, one per start solution, including
the ones `ri` does not track. `length(ri)` counts only the paths it does.
"""
npaths(ri::ResultIterator)::Int = length(ri.mask)

"""
    selection(ri::ResultIterator)

The paths `ri` tracks, as a `BitVector` with one entry per start solution.
"""
selection(ri::ResultIterator)::BitVector = copy(ri.mask)

"""
    select_paths(f, ri::ResultIterator)

Track every path `ri` selects and record `f(path_result)` as a `BitVector` with
one entry per start solution, `false` for every path `ri` does not track. Pass
it to [`restrict`](@ref) to replay only the paths it selects; use
[`filter`](@ref) instead when the results themselves are wanted.
"""
function select_paths(f, ri::ResultIterator)::BitVector
    mask = falses(length(ri.mask))
    for i in eachindex(ri.mask)
        ri.mask[i] || continue
        mask[i] = f(path_result_at(ri.cache, i))::Bool
    end
    return mask
end

"""
    restrict(ri::ResultIterator, mask::BitVector)

A [`ResultIterator`](@ref) over the paths `mask` selects, which has one entry
per start solution of `ri`. Nothing is tracked here, and a path `ri` already
skips stays skipped; `mask` usually comes from [`select_paths`](@ref).
"""
function restrict(ri::ResultIterator, mask::BitVector)::ResultIterator
    length(mask) == length(ri.mask) || throw(
        ArgumentError(
            string(
                "the mask has length ", length(mask), ", but the solve has ",
                length(ri.mask), " start solution(s)",
            ),
        ),
    )
    return ResultIterator(ri.cache, mask .& ri.mask)
end

"""
    filter(f, ri::ResultIterator)

Track every path `ri` selects and keep the results with `f(path_result)`. Use
`Iterators.filter` to keep the tracking lazy, or [`select_paths`](@ref) to record
which paths passed without keeping their results.
"""
Base.filter(f, ri::ResultIterator)::Vector{PathResult} =
    collect(Iterators.filter(f, ri))

"""
    trace(ri::ResultIterator)

The coordinate-wise sum of the solutions `ri` selects, accumulated one path at a
time so the solutions are never all held at once. A path that does not end at a
finite point contributes nothing.

For a witness set moving along a pencil of parallel slices the trace is affine in
the slice parameter, which is what the trace test exploits.
"""
function trace(ri::ResultIterator)::Vector{ComplexF64}
    t = ComplexF64[]
    started = false
    for r in ri
        if !started
            t = zeros(ComplexF64, length(solution(r)))
            started = true
        end
        is_success(r) && (t .+= solution(r))
    end
    return t
end

"""
    HC.init(problem, alg = TotalDegree(); executor, seed, show_progress) -> ResultIterator

Set up the run of `solve(problem, alg; executor, seed, show_progress)` without
tracking any path, and return a [`ResultIterator`](@ref) over its paths. `alg` is
a [`TotalDegree`](@ref), [`Polyhedral`](@ref) or [`Continuation`](@ref), and
`problem` anything `solve` takes with it; any other algorithm is an
`ArgumentError`.

Iterating the result tracks one path at a time, serially and without progress;
`HC.solve!` tracks every selected path with the run's `executor` and
`show_progress`. The nonsingular endpoints start another `Continuation` as
`[solution(p) for p in ri if is_success(p) && !is_singular(p)]`.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
L = rand_subspace(2; codim = 1)
ri = HC.init(slice(F, L))
first(ri)                  # tracks exactly one path
real_paths = filter(is_real, ri)

# Record which paths are worth tracking, then run only those.
keep = select_paths(is_success, ri)
HC.solve!(restrict(ri, keep))
```
"""
CommonSolve.init(F::CloneableSystem, run::RunSettings)::ResultIterator =
    CommonSolve.init(F, TotalDegree(), run)

CommonSolve.init(
    problem::Union{CloneableSystem, HomotopyLike}, alg::PathsAlgorithm, run::RunSettings,
)::ResultIterator = ResultIterator(solve_cache(problem, alg, run))

CommonSolve.init(
    ::Union{CloneableSystem, HomotopyLike}, alg::AbstractAlgorithm, ::RunSettings,
) = unsupported_paths_algorithm("HC.init", alg)

"""
    HC.solve!(ri::ResultIterator) -> Result

Track every path `ri` selects with the executor and progress setting of the run
`HC.init` set up, and assemble their [`Result`](@ref), clustered and with the
excess solutions of an overdetermined system reclassified. For an `ri` that
selects every path this is the `Result` of `solve` with the same arguments.
"""
function CommonSolve.solve!(ri::ResultIterator)::Result
    cache, idxs = ri.cache, findall(ri.mask)
    cache.show_progress && return track_paths_with_progress(cache, idxs)
    return track_paths(cache, idxs)
end

# Nonsingular endpoints only: a singular endpoint is no regular start point.
start_points(ri::ResultIterator)::Vector{Vector{ComplexF64}} =
    [solution(pr) for pr in ri if is_nonsingular(pr)]
