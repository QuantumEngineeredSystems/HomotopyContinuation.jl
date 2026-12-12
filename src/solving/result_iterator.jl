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
    replay_ntasks(ri::ResultIterator, exec::Union{SerialExecutor, ThreadedExecutor})

The number of tasks [`foreach_path`](@ref) will use to replay `ri` under `exec`.
One whatever `exec` asks for when the cache's plan cannot hand out independent
workers, which is the case for a cache built around a caller's homotopy: the
alternative is tracking it on several tasks at once. A caller sizing its own
per-task resources reads it from here rather than from `exec`.
"""
replay_ntasks(ri::ResultIterator, exec::Union{SerialExecutor, ThreadedExecutor})::Int =
    builds_independent_workers(ri.cache.plan) ? local_ntasks(exec) : 1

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
    foreach_path(f, make_state, ri::ResultIterator, exec::Union{SerialExecutor, ThreadedExecutor})

Track every path `ri` selects and call `f(state, k, path_result)` for each, where
`k` is the path's position in `ri`'s selection. `state` is what `make_state()`
returns, once per task.

The paths are tracked concurrently, so `f` must be thread-safe and must not depend
on the order it is called in. A path result never depends on the task count, which
is [`replay_ntasks`](@ref) bounded by the number of selected paths. The worker
states come from the cache's pool and are kept for later replays. Replays and
iterations of one cache from several tasks run one after the other.
"""
function foreach_path(
        f::F, make_state::G, ri::ResultIterator, exec::Union{SerialExecutor, ThreadedExecutor},
    )::Nothing where {F, G}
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
    seed(ri::ResultIterator)

The random seed of the underlying solve.
"""
seed(ri::ResultIterator)::UInt32 = ri.cache.plan.seed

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
    Result(ri::ResultIterator)

Track every selected path and assemble a full [`Result`](@ref), including
solution clustering and (for an overdetermined system) excess-solution
reclassification.
"""
function Result(ri::ResultIterator)::Result
    prs = collect(ri)
    return finalize_result(prs, length(prs), seed(ri), ri.cache.plan.excess_checkers)
end


"""
    result_iterator(F, alg = TotalDegree(); seed) -> ResultIterator
    result_iterator(F, alg::Continuation; seed)
    result_iterator(H::AbstractHomotopy, alg::Continuation; seed)

Build a [`ResultIterator`](@ref) for the same problems [`solve`](@ref) accepts,
tracking paths lazily instead of all at once. Iterating is serial and shows no
progress, so `seed` is the one run keyword it takes.

The nonsingular endpoints of a `ResultIterator` `ri` start another
[`Continuation`](@ref) as
`[solution(p) for p in ri if is_success(p) && !is_singular(p)]`.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
L = rand_subspace(2; codim = 1)
ri = result_iterator(slice(F, L))
first(ri)                  # tracks exactly one path
real_paths = filter(is_real, ri)

# Record which paths are worth tracking, then replay only those.
keep = select_paths(is_success, ri)
restrict(ri, keep)
```
"""
result_iterator(
    problem::Union{CloneableSystem, HomotopyLike}, args...;
    seed::Integer = rand(Random.RandomDevice(), UInt32),
)::ResultIterator = ResultIterator(
    CommonSolve.init(
        problem, args...,
        RunSettings(; executor = SerialExecutor(), seed, show_progress = false),
    ),
)

# Nonsingular endpoints only: a singular endpoint is no regular start point.
start_points(ri::ResultIterator)::Vector{Vector{ComplexF64}} =
    [solution(pr) for pr in ri if is_nonsingular(pr)]
