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
    PathView

Zero-allocation view of a tracked path outcome delivered by [`foreach_path_view`](@ref).
The `solution` vector borrows a task-local scratch buffer that is overwritten on the
next path, so callers that retain a solution must copy it.
"""
struct PathView
    return_code::PathCode.T
    solution::Vector{ComplexF64}
    t::Float64
    accuracy::Float64
    residual::Float64
    condition_jacobian::Float64
    winding_number::Int
    singular::Bool
    accepted_steps::Int
    rejected_steps::Int
    path_number::Int
end

return_code(v::PathView)::PathCode.T = v.return_code
solution(v::PathView)::Vector{ComplexF64} = v.solution
accuracy(v::PathView)::Float64 = v.accuracy
residual(v::PathView)::Float64 = v.residual
LA.cond(v::PathView)::Float64 = v.condition_jacobian
winding_number(v::PathView)::Int = v.winding_number
accepted_steps(v::PathView)::Int = v.accepted_steps
rejected_steps(v::PathView)::Int = v.rejected_steps
path_number(v::PathView)::Int = v.path_number

is_success(v::PathView)::Bool = v.return_code == PathCode.SUCCESS
is_singular(v::PathView)::Bool = is_success(v) && v.singular
is_at_infinity(v::PathView)::Bool =
    v.return_code == PathCode.AT_INFINITY || v.return_code == PathCode.AT_ZERO
is_excess_solution(v::PathView)::Bool = v.return_code == PathCode.EXCESS_SOLUTION
is_failed(v::PathView)::Bool =
    !(is_success(v) || is_at_infinity(v) || is_excess_solution(v))

function is_real(v::PathView; atol::Real = DEFAULT_REAL_TOL)::Bool
    is_success(v) || return false
    tol = Float64(atol)
    @inbounds for xi in v.solution
        abs(imag(xi)) <= tol || return false
    end
    return true
end

function path_view_from_endgame!(
        sol_buf::Vector{ComplexF64}, eg::EndgameTracker, k::Int,
    )::PathView
    state = eg.state
    ts = eg.tracker.state
    success = state.code == EndgameCode.SUCCESS
    src = success ? state.solution : ts.x
    length(sol_buf) == length(src) || resize!(sol_buf, length(src))
    copyto!(sol_buf, src)
    t = success ? 0.0 : real(ts.segment.t)
    acc = isnan(state.accuracy) ? ts.accuracy : state.accuracy
    res = if success
        homotopy_residual!(
            eg.tracker.corrector.r, eg.tracker.homotopy, state.solution, complex(0.0),
        )
    else
        homotopy_residual!(
            eg.tracker.corrector.r, eg.tracker.homotopy, ts.x, ts.segment.t,
        )
    end
    return PathView(
        endgame_code_to_path_code(state.code),
        sol_buf,
        t,
        acc,
        res,
        state.cond,
        state.winding_number,
        state.singular,
        ts.accepted_steps,
        ts.rejected_steps,
        k,
    )
end

function path_view_from_result!(
        sol_buf::Vector{ComplexF64}, pr::PathResult,
    )::PathView
    src = solution(pr)
    length(sol_buf) == length(src) || resize!(sol_buf, length(src))
    copyto!(sol_buf, src)
    return PathView(
        return_code(pr),
        sol_buf,
        pr.t,
        accuracy(pr),
        residual(pr),
        LA.cond(pr),
        winding_number(pr),
        is_singular(pr),
        accepted_steps(pr),
        rejected_steps(pr),
        path_number(pr),
    )
end

function track_plan_view!(
        plan::TrackingPlan{<:HomotopyRoute},
        eg::EndgameTracker,
        x0_buf::Vector{ComplexF64},
        sol_buf::Vector{ComplexF64},
        i::Int,
    )::PathView
    fill_start!(x0_buf, plan.starts, i)
    track!(eg, x0_buf)
    return path_view_from_endgame!(sol_buf, eg, i)
end

function track_plan_view!(
        plan::TrackingPlan,
        worker,
        ::Vector{ComplexF64},
        sol_buf::Vector{ComplexF64},
        i::Int,
    )::PathView
    pr = plan(worker, i)
    return path_view_from_result!(sol_buf, pr)
end

struct ReplayViewState{W, U}
    worker::W
    user::U
    x0_buf::Vector{ComplexF64}
    sol_buf::Vector{ComplexF64}
end

struct ReplayViewDirectWork{F, G, P <: TrackingPlan} <: PathWork{Nothing}
    f::F
    make_state::G
    plan::P
    nvars::Int
end

function path_worker(w::ReplayViewDirectWork)
    return ReplayViewState(
        path_worker(w.plan),
        w.make_state(),
        Vector{ComplexF64}(undef, w.nvars),
        Vector{ComplexF64}(undef, w.nvars),
    )
end

builds_independent_workers(w::ReplayViewDirectWork)::Bool =
    builds_independent_workers(w.plan)

function (w::ReplayViewDirectWork)(state::ReplayViewState, i::Int)::Nothing
    pv = track_plan_view!(w.plan, state.worker, state.x0_buf, state.sol_buf, i)
    w.f(state.user, i, pv)
    return nothing
end

struct ReplayViewIndexedWork{F, G, P <: TrackingPlan} <: PathWork{Nothing}
    f::F
    make_state::G
    plan::P
    idxs::Vector{Int}
    offset::Int
    nvars::Int
end

function path_worker(w::ReplayViewIndexedWork)
    return ReplayViewState(
        path_worker(w.plan),
        w.make_state(),
        Vector{ComplexF64}(undef, w.nvars),
        Vector{ComplexF64}(undef, w.nvars),
    )
end

builds_independent_workers(w::ReplayViewIndexedWork)::Bool =
    builds_independent_workers(w.plan)

function (w::ReplayViewIndexedWork)(state::ReplayViewState, k::Int)::Nothing
    i = w.idxs[k]
    pv = track_plan_view!(w.plan, state.worker, state.x0_buf, state.sol_buf, i)
    w.f(state.user, w.offset + k, pv)
    return nothing
end

function plan_start_nvars(plan::TrackingPlan)::Int
    isempty(plan.starts) && return 0
    return length(gpu_start_point(plan.starts[1]))
end

"""
    foreach_path_view(f, make_state, ri::ResultIterator)
    foreach_path_view(f, make_state, ri::ResultIterator, range::UnitRange{Int})

Stream every selected path of `ri` (or the slice `range` of selected paths) on the
executor `ri` was built with (`SerialExecutor`, `ThreadedExecutor`, or `GPUExecutor`),
invoking `f(state, k, path_view)` with a reused [`PathView`](@ref).

When every start solution of `ri` is selected, no index vector is allocated. On
`GPUExecutor`, paths are streamed chunk by chunk without materializing a full
`Vector{PathResult}`.
"""
function foreach_path_view(f::F, make_state::G, ri::ResultIterator)::Nothing where {F, G}
    return foreach_path_view(f, make_state, ri, 1:length(ri))
end

function foreach_path_view(
        f::F, make_state::G, ri::ResultIterator, range::UnitRange{Int},
    )::Nothing where {F, G}
    isempty(range) && return nothing
    len = length(ri)
    (1 <= first(range) && last(range) <= len) || throw(BoundsError(ri, range))
    @lock ri.cache.workers.lock replay_paths_view(f, make_state, ri, range, ri.cache.executor)
    return nothing
end

"""
    replay_paths_view(f, make_state, ri::ResultIterator, range::UnitRange{Int}, exec::AbstractExecutor)

Internal executor dispatch hook backing [`foreach_path_view`](@ref). Specialized by
`KernelAbstractionsExt` for `GPUExecutor`.
"""
function replay_paths_view(
        f::F, make_state::G, ri::ResultIterator, range::UnitRange{Int},
        exec::Union{SerialExecutor, ThreadedExecutor},
    )::Nothing where {F, G}
    plan, workers = ri.cache.plan, ri.cache.workers
    nvars = plan_start_nvars(plan)
    all_selected = count(ri.mask) == length(ri.mask)
    if all_selected
        nt = pool_ntasks(local_ntasks(exec), plan, length(range))
        grow!(workers, plan, nt)
        pool = WorkerPool(
            [
                ReplayViewState(
                    workers.states[t], make_state(),
                    Vector{ComplexF64}(undef, nvars), Vector{ComplexF64}(undef, nvars),
                ) for t in 1:nt
            ]
        )
        map_paths(
            nt, pool, ReplayViewDirectWork(f, make_state, plan, nvars), range,
            NoReport(), NoStop(),
        )
    else
        idxs = findall(ri.mask)[range]
        offset = first(range) - 1
        nt = pool_ntasks(local_ntasks(exec), plan, length(idxs))
        grow!(workers, plan, nt)
        pool = WorkerPool(
            [
                ReplayViewState(
                    workers.states[t], make_state(),
                    Vector{ComplexF64}(undef, nvars), Vector{ComplexF64}(undef, nvars),
                ) for t in 1:nt
            ]
        )
        map_paths(
            nt, pool, ReplayViewIndexedWork(f, make_state, plan, idxs, offset, nvars),
            1:length(idxs), NoReport(), NoStop(),
        )
    end
    return nothing
end

function replay_paths_view(
        f::F, make_state::G, ri::ResultIterator, range::UnitRange{Int},
        exec::AbstractExecutor,
    )::Nothing where {F, G}
    throw(
        ArgumentError(
            "`foreach_path_view` supports `SerialExecutor`, `ThreadedExecutor`, and " *
                "`GPUExecutor`; got $(nameof(typeof(exec))).",
        ),
    )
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
