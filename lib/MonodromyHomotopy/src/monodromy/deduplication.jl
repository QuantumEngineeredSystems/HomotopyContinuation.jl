function dedup_tolerances(
        opts::MonodromySettings, res::Union{PathResult, MonodromyJobResult},
    )::Tuple{Float64, Float64}
    rtol = opts.endpoint_rtol ? uniqueness_rtol(res) : opts.rtol
    return opts.atol, rtol
end

function orbit_duplicate(
        MS::MonodromySolver, res::Union{PathResult, MonodromyJobResult},
    )::Int
    MS.options.equivalence_classes || return 0
    atol, rtol = dedup_tolerances(MS.options, res)
    return find_match(MS.unique_points, solution(res), atol, rtol)
end

function file_duplicate!(
        MS::MonodromySolver, loop_id::Int, id::Int, slot::Int,
    )::Nothing
    stats = MS.statistics
    disable_sigint() do
        MS.options.record_permutations && add_permutation!(stats, loop_id, id, slot)
        count_track!(stats, loop_id, id, slot)
    end
    return nothing
end

function add_endpoint!(
        MS::HeuristicMonodromySolver, res::PathResult, id::Int,
    )::Tuple{Int, Bool, PathResult}
    atol, rtol = dedup_tolerances(MS.options, res)
    found, added = add_point!(MS.unique_points, solution(res), id; atol = atol, rtol = rtol)
    return (found, added, res)
end

function add_endpoint!(
        MS::MonodromySolver, res::PathResult, id::Int,
    )::Tuple{Int, Bool, PathResult}
    orbit = orbit_duplicate(MS, res)
    iszero(orbit) || return (orbit, false, res)
    Threads.atomic_add!(MS.statistics.certification_attempts, 1)
    candidate = prepare_candidate(MS.duplicate_store, solution(res))
    return file_endpoint!(MS, res, id, candidate)
end

function file_endpoint!(
        MS::MonodromySolver, res::PathResult, id::Int, candidate,
    )::Tuple{Int, Bool, PathResult}
    stats = MS.statistics
    verdict, representative, accepted = admit_candidate!(
        MS.duplicate_store, candidate, res, id,
    )
    if verdict == DuplicateVerdict.DUPLICATE
        Threads.atomic_add!(stats.certified_duplicates, 1)
        return (representative, false, res)
    elseif verdict == DuplicateVerdict.DISCARDED
        Threads.atomic_add!(stats.uncertified_discards, 1)
        return (0, false, res)
    end
    atol, rtol = dedup_tolerances(MS.options, res)
    add_point!(MS.unique_points, solution(accepted), id; atol = atol, rtol = rtol)
    return (id, true, accepted)
end

# `ws` is an idle worker state, which validates a new endpoint at the base unless it was
# already verified to target accuracy.
function add_tracked_result!(
        MS::HeuristicMonodromySolver, ws::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Tuple{Int, Bool}
    atol, rtol = dedup_tolerances(MS.options, r)
    x = solution(r)
    existing = find_match(MS.unique_points, x, atol, rtol)
    iszero(existing) || return (existing, false)

    validated = if r.validated
        to_path_result(r)
    else
        res = track_start!(ws, x)
        if !is_success(res) || is_singular(res)
            return (0, false)
        end
        res
    end
    found, added, accepted = add_endpoint!(MS, validated, length(results) + 1)
    added && push!(results, accepted)
    return (found, added)
end

function admit_endpoint!(
        MS::HeuristicMonodromySolver, ws::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Tuple{Int, Bool}
    opts = MS.options
    stats = MS.statistics
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    return disable_sigint() do
        slot, added = add_tracked_result!(MS, ws, results, r)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        slot != 0 && count_track!(stats, r.loop_id, r.id, slot)
        (slot, added)
    end
end

function admit_endpoint!(
        MS::MonodromySolver, ::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Tuple{Int, Bool}
    opts = MS.options
    stats = MS.statistics
    # Preparing a candidate for an orbit image of a stored solution is wasted work.
    orbit = orbit_duplicate(MS, r)
    if !iszero(orbit)
        file_duplicate!(MS, r.loop_id, r.id, orbit)
        return (orbit, false)
    end
    Threads.atomic_add!(stats.certification_attempts, 1)
    candidate = prepare_candidate(MS.duplicate_store, solution(r))
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    return disable_sigint() do
        slot, added, accepted = file_endpoint!(
            MS, to_path_result(r), length(results) + 1, candidate,
        )
        added && push!(results, accepted)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        slot != 0 && count_track!(stats, r.loop_id, r.id, slot)
        (slot, added)
    end
end

function admit_endpoint!(
        MS::MonodromySolver, ::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
        prepared::Vector{Cand},
    )::Tuple{Int, Bool} where {Cand}
    opts = MS.options
    stats = MS.statistics
    # Preparing a candidate for an orbit image of a stored solution is wasted work.
    orbit = orbit_duplicate(MS, r)
    if !iszero(orbit)
        file_duplicate!(MS, r.loop_id, r.id, orbit)
        return (orbit, false)
    end
    Threads.atomic_add!(stats.certification_attempts, 1)
    candidate = isempty(prepared) ?
        prepare_candidate(MS.duplicate_store, solution(r)) :
        prepared[1]
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    return disable_sigint() do
        slot, added, accepted = file_endpoint!(
            MS, to_path_result(r), length(results) + 1, candidate,
        )
        added && push!(results, accepted)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        slot != 0 && count_track!(stats, r.loop_id, r.id, slot)
        (slot, added)
    end
end

struct StartCheckWork{B, XV <: AbstractVector} <: PathWork{PathResult}
    builder::B
    starts::XV
end

path_worker(w::StartCheckWork) = w.builder()

function (w::StartCheckWork)(ws::MonodromyWorker, i::Int)::PathResult
    return track_start!(ws, ComplexF64.(w.starts[i]))
end

function check_start_solutions!(
        MS::MonodromySolver, X::AbstractVector{<:AbstractVector},
        exec::AbstractExecutor = SerialExecutor(),
    )::Vector{PathResult}
    results = PathResult[]
    check = MS.options.monodromy_options.check_start_solutions
    n = length(X)
    if n > 1 && exec isa ThreadedExecutor && ntasks(exec) > 1
        tracked = map_paths(
            exec, MS.pool, StartCheckWork(MS.work.builder, X), 1:n,
        )
        for res in tracked
            check && !is_success(res) && continue
            _, added, accepted = add_endpoint!(MS, res, length(results) + 1)
            added && push!(results, accepted)
        end
        return results
    end
    with_worker_state(MS.pool, MS.work) do ws
        for x in X
            res = track_start!(ws, ComplexF64.(x))
            check && !is_success(res) && continue
            _, added, accepted = add_endpoint!(MS, res, length(results) + 1)
            if added
                push!(results, accepted)
            end
        end
    end
    return results
end
