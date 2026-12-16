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

certify_candidate(::HeuristicMonodromySolver, ::Union{PathResult, MonodromyJobResult}) =
    NoCandidate()

function certify_candidate(
        MS::CertifiedMonodromySolver, res::Union{PathResult, MonodromyJobResult},
    )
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
    elseif status == AddSolutionCode.INCONCLUSIVE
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
        MS::HeuristicMonodromySolver, ws::MonodromyWorkerState,
        results::Vector{PathResult}, r::MonodromyJobResult, ::NoCandidate,
    )::Tuple{Int, Bool}
    atol, rtol = dedup_tolerances(MS.options, r)
    x = solution(r)
    existing = find_match(MS.unique_points, x, atol, rtol)
    iszero(existing) || return (existing, false)

    validated = track_start!(ws, x)
    if !is_success(validated) || is_singular(validated)
        return (0, false)
    end
    found, added, accepted = add_endpoint!(MS, validated, length(results) + 1, NoCandidate())
    added && push!(results, accepted)
    return (found, added)
end

function add_tracked_result!(
        MS::CertifiedMonodromySolver, ::MonodromyWorkerState,
        results::Vector{PathResult}, r::MonodromyJobResult,
        candidate::AbstractCertifiedCandidate,
    )::Tuple{Int, Bool}
    orbit = orbit_duplicate(MS, r)
    iszero(orbit) || return (orbit, false)
    candidate isa NoCandidate && return (0, false)
    found, added, accepted = add_endpoint!(MS, to_path_result(r), length(results) + 1, candidate)
    added && push!(results, accepted)
    return (found, added)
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
