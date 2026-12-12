function dedup_tolerances(opts::MonodromySettings, res::PathResult)::Tuple{Float64, Float64}
    rtol = opts.endpoint_rtol ? uniqueness_rtol(res) : opts.unique_points_rtol
    return opts.unique_points_atol, rtol
end

function orbit_duplicate(MS::MonodromySolver, res::PathResult)::Int
    MS.options.equivalence_classes || return 0
    atol, rtol = dedup_tolerances(MS.options, res)
    x = solution(res)
    UP = MS.unique_points
    return search_in_radius(UP, x, tolerance_radius(UP, x, atol, rtol))
end

certify_candidate(::HeuristicMonodromySolver, ::PathResult) = NoCandidate()

function certify_candidate(MS::CertifiedMonodromySolver, res::PathResult)
    # Certifying an orbit image of a stored solution is wasted work.
    if MS.options.equivalence_classes
        iszero(orbit_duplicate(MS, res)) || return NoCandidate()
    end
    Threads.atomic_add!(MS.statistics.certification_attempts, 1)
    return monodromy_certify_candidate(MS.certified_solutions, solution(res))
end

add_endpoint!(MS::HeuristicMonodromySolver, res::PathResult, id::Int) =
    add_endpoint!(MS, res, id, NoCandidate())
add_endpoint!(MS::CertifiedMonodromySolver, res::PathResult, id::Int) =
    add_endpoint!(MS, res, id, certify_candidate(MS, res))

function add_endpoint!(
        MS::HeuristicMonodromySolver, res::PathResult, id::Int, ::NoCandidate,
    )
    atol, rtol = dedup_tolerances(MS.options, res)
    found, added = add_point!(MS.unique_points, solution(res), id; atol = atol, rtol = rtol)
    return (found, added, res)
end

# Stores the midpoint of the certified interval, not the tracked endpoint.
function add_endpoint!(
        MS::CertifiedMonodromySolver, res::PathResult, id::Int,
        candidate::AbstractCertifiedCandidate,
    )
    orbit = orbit_duplicate(MS, res)
    iszero(orbit) || return (orbit, false, res)
    candidate isa NoCandidate && return (0, false, res)
    stats = MS.statistics
    status, representative = monodromy_file_certified!(
        MS.certified_solutions, candidate, id,
    )
    if status == AddSolutionCode.DUPLICATE
        Threads.atomic_add!(stats.certified_duplicates, 1)
        return (representative, false, res)
    elseif status == AddSolutionCode.NOT_CERTIFIED
        Threads.atomic_add!(stats.uncertified_discards, 1)
        return (0, false, res)
    end
    accepted = certified_endpoint(
        res, monodromy_certified_endpoint(MS.certified_solutions, candidate),
    )
    atol, rtol = dedup_tolerances(MS.options, res)
    add_point!(MS.unique_points, solution(accepted), id; atol = atol, rtol = rtol)
    return (id, true, accepted)
end

# `ws` is an idle worker state, which validates a new endpoint at the base.
function add_tracked_result!(
        MS::HeuristicMonodromySolver, ws::MonodromyWorkerState, res::PathResult, id::Int,
        ::NoCandidate,
    )
    atol, rtol = dedup_tolerances(MS.options, res)
    x = solution(res)
    UP = MS.unique_points
    existing = search_in_radius(UP, x, tolerance_radius(UP, x, atol, rtol))
    iszero(existing) || return (existing, false, res)

    validated = track_start!(ws, x)
    if !is_success(validated) || validated.singular
        return (0, false, res)
    end
    return add_endpoint!(MS, validated, id, NoCandidate())
end

function add_tracked_result!(
        MS::CertifiedMonodromySolver, ::MonodromyWorkerState, res::PathResult, id::Int,
        candidate::AbstractCertifiedCandidate,
    )
    return add_endpoint!(MS, res, id, candidate)
end

function check_start_solutions!(
        MS::MonodromySolver, X::AbstractVector{<:AbstractVector},
    )::Vector{PathResult}
    ws = MS.pool.states[1]
    results = PathResult[]
    check = MS.options.monodromy_options.check_start_solutions
    for x in X
        res = track_start!(ws, ComplexF64.(x))
        check && !is_success(res) && continue
        _, added, accepted = add_endpoint!(MS, res, length(results) + 1)
        if added
            push!(results, accepted)
        end
    end
    return results
end
