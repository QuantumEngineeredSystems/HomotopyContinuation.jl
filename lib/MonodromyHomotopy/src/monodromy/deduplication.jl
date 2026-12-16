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

# `ws` is an idle worker state, which validates a new endpoint at the base.
function add_tracked_result!(
        MS::HeuristicMonodromySolver, ws::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Tuple{Int, Bool}
    atol, rtol = dedup_tolerances(MS.options, r)
    x = solution(r)
    existing = find_match(MS.unique_points, x, atol, rtol)
    iszero(existing) || return (existing, false)

    validated = track_start!(ws, x)
    if !is_success(validated) || is_singular(validated)
        return (0, false)
    end
    found, added, accepted = add_endpoint!(MS, validated, length(results) + 1)
    added && push!(results, accepted)
    return (found, added)
end

function admit_endpoint!(
        MS::HeuristicMonodromySolver, ws::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Bool
    opts = MS.options
    stats = MS.statistics
    # An interrupt lands before or after this block, never between the stored
    # endpoint, its result and its permutation entry.
    return disable_sigint() do
        slot, added = add_tracked_result!(MS, ws, results, r)
        opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, slot)
        slot != 0 && count_track!(stats, r.loop_id, r.id, slot)
        added
    end
end

function admit_endpoint!(
        MS::MonodromySolver, ::MonodromyWorker,
        results::Vector{PathResult}, r::MonodromyJobResult,
    )::Bool
    opts = MS.options
    stats = MS.statistics
    # Preparing a candidate for an orbit image of a stored solution is wasted work.
    orbit = orbit_duplicate(MS, r)
    if !iszero(orbit)
        disable_sigint() do
            opts.record_permutations && add_permutation!(stats, r.loop_id, r.id, orbit)
            count_track!(stats, r.loop_id, r.id, orbit)
        end
        return false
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
        added
    end
end

function check_start_solutions!(
        MS::MonodromySolver, X::AbstractVector{<:AbstractVector},
    )::Vector{PathResult}
    results = PathResult[]
    check = MS.options.monodromy_options.check_start_solutions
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
