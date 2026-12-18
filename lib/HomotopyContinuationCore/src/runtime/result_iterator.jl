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
    len = length(ri)
    1 <= k <= len || throw(BoundsError(ri, k))
    len == length(ri.mask) && return path_result_at(ri.cache, k)
    rem = k
    base = 0
    i = 0
    @inbounds for chunk in ri.mask.chunks
        c = count_ones(chunk)
        if rem <= c
            w = chunk
            for _ in 1:(rem - 1)
                w &= w - one(w)
            end
            i = base + trailing_zeros(w) + 1
            break
        end
        rem -= c
        base += 8 * sizeof(chunk)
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
function start_points(ri::ResultIterator)::Vector{Vector{ComplexF64}}
    if ri.cache.executor isa ThreadedExecutor && length(ri) > 1 && replay_ntasks(ri) > 1
        n = length(ri)
        sols = Vector{Vector{ComplexF64}}(undef, n)
        keep = fill(false, n)
        foreach_path(Returns(nothing), ri) do _, k, pr
            if is_success(pr) && !is_singular(pr)
                @inbounds sols[k] = solution(pr)
                @inbounds keep[k] = true
            end
            return nothing
        end
        out = Vector{Vector{ComplexF64}}()
        sizehint!(out, count(keep))
        @inbounds for k in 1:n
            keep[k] && push!(out, sols[k])
        end
        return out
    end
    return [solution(pr) for pr in ri if is_success(pr) && !is_singular(pr)]
end
