# Loops of unit scale miss the branch points that lie far from the base, which
# leaves solutions of dense families unreachable; up to 100 still missed some of a
# quintic family, which 1000 reached.
const MAX_LOOP_SCALE = 1000.0

struct MonodromyLoop{P <: Union{AffineSubspace{ComplexF64}, Vector{ComplexF64}}}
    p::P
    p₀₁::P
    p₁::P
    p₂::P
end

function MonodromyLoop(
        base::AbstractVector, parameter_sampler::PS, rng::Random.AbstractRNG,
        ::Float64 = 0.0,
    ) where {PS}
    p = convert(Vector{ComplexF64}, base)
    # Scaling the displacement keeps a parameter that the sampler pins at its value.
    scale = exp(rand(rng) * log(MAX_LOOP_SCALE))
    p₁ = p .+ scale .* (convert(Vector{ComplexF64}, parameter_sampler(rng, p)) .- p)
    p₂ = p .+ scale .* (convert(Vector{ComplexF64}, parameter_sampler(rng, p)) .- p)

    # Unused by the 3-segment vector loop.
    return MonodromyLoop(p, p, p₁, p₂)
end

function MonodromyLoop(
        base::AffineSubspace, parameter_sampler::PS, rng::Random.AbstractRNG,
        step::Float64 = trace_step(base, PathResult[]),
    ) where {PS}
    L = convert(AffineSubspace{ComplexF64}, base)
    # Equal spacing, L₀₁ - L == L₁ - L₀₁ == v, is load-bearing for the trace test.
    v = LA.rmul!(LA.normalize!(randn(rng, ComplexF64, codim(L))), step)
    L₀₁ = translate(L, v)
    L₁ = translate(L₀₁, v)
    L₂ = convert(AffineSubspace{ComplexF64}, parameter_sampler(rng, L))

    return MonodromyLoop(L, L₀₁, L₁, L₂)
end

"""
    trace_step(xs) -> Float64
    trace_step(points, chart::AffineChart, trace_vars::Int) -> Float64

Default translation step scale for a trace test through `xs`: the median finite positive
Euclidean norm of the points (projected onto `chart` and restricted to the first
`trace_vars` coordinates in the second form), or `1.0` when none is finite and positive.
"""
function trace_step end

trace_step(::Vector{ComplexF64}, ::Vector{PathResult}, ::Int = 0)::Float64 = 0.0
function trace_step(::AffineSubspace, results::Vector{PathResult}, trace_vars::Int = 0)::Float64
    return trace_vars > 0 ?
        trace_step([view(solution(r), 1:trace_vars) for r in results]) :
        trace_step(map(solution, results))
end

# The distance between the parallel slices of a trace test through the points `xs`:
# their median norm, and `1.0` when none has a finite positive norm.
function trace_step(xs::AbstractVector{<:AbstractVector{<:Number}})::Float64
    # A step fixed independently of the points lets the trace of a large variety look
    # affine, and projectively `A x = v` forces ‖x‖ ≳ ‖v‖, so a wider step inflates
    # the points while a narrower one stops separating the slices.
    norms = Float64[]
    for x in xs
        ν = LA.norm(x)
        (isfinite(ν) && ν > 0) && push!(norms, ν)
    end
    isempty(norms) && return 1.0
    stable_sort!(norms, isless)
    n = length(norms)
    return isodd(n) ? norms[(n + 1) ÷ 2] : 0.5 * (norms[n ÷ 2] + norms[n ÷ 2 + 1])
end

struct MonodromyJob{P}
    id::Int
    loop_id::Int
    loop::MonodromyLoop{P}
    x::Vector{ComplexF64}
    seed::TrackSeed
    collect_trace::Bool
end

function MonodromyJob(
        id::Int, loop_id::Int, loop::MonodromyLoop{P}, res::PathResult,
        collect_trace::Bool,
    ) where {P}
    return MonodromyJob{P}(
        id, loop_id, loop, solution(res), track_seed(res), collect_trace,
    )
end

const EMPTY_TRACE_COLUMNS = Matrix{ComplexF64}(undef, 0, 0)

struct MonodromyJobResult
    id::Int
    loop_id::Int
    succeeded::Bool
    singular::Bool
    solution::Vector{ComplexF64}
    accuracy::Float64
    ω::Float64
    μ::Float64
    residual::Float64
    condition_jacobian::Float64
    accepted_steps::Int
    rejected_steps::Int
    steps_eg::Int
    extended_precision_used::Bool
    validated::Bool
    trace::Matrix{ComplexF64}
end

failed_job_result(job::MonodromyJob, trace::Matrix{ComplexF64})::MonodromyJobResult =
    MonodromyJobResult(
    job.id, job.loop_id, false, false, ComplexF64[], NaN, NaN, NaN, NaN, NaN,
    0, 0, 0, false, false, trace,
)

solution(r::MonodromyJobResult)::Vector{ComplexF64} = r.solution

function to_path_result(r::MonodromyJobResult)::PathResult
    return PathResult(
        r.succeeded ? PathCode.SUCCESS : PathCode.TERMINATED_MAX_STEPS,
        r.solution;
        accuracy = r.accuracy,
        ω = r.ω,
        μ = r.μ,
        residual = r.residual,
        condition_jacobian = r.condition_jacobian,
        singular = r.singular,
        accepted_steps = r.accepted_steps,
        rejected_steps = r.rejected_steps,
        endgame_steps = r.steps_eg,
        extended_precision_used = r.extended_precision_used,
    )
end

# How often the successful tracks of each point or along each loop returned to
# their start point.
struct ReturnTally
    tracks::Vector{Int}
    returns::Vector{Int}
end

ReturnTally() = ReturnTally(Int[], Int[])

function count_track!(tally::ReturnTally, i::Int, returned::Bool)::Nothing
    while length(tally.tracks) < i
        push!(tally.tracks, 0)
        push!(tally.returns, 0)
    end
    tally.tracks[i] += 1
    tally.returns[i] += returned
    return nothing
end

Base.@kwdef mutable struct MonodromyStatistics
    tracked_loops::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    tracking_failures::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    generated_loops::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    certification_attempts::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    certified_duplicates::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    uncertified_discards::Threads.Atomic{Int} = Threads.Atomic{Int}(0)
    solutions::Vector{Int} = Int[]
    permutations::Vector{Vector{Int}} = Vector{Int}[]
    point_returns::ReturnTally = ReturnTally()
    loop_returns::ReturnTally = ReturnTally()
    # The trace test over every known point at the end of a generation.
    traced_solutions::Int = 0
    traced_residual::Float64 = NaN
end

function count_track!(
        stats::MonodromyStatistics, loop_id::Int, start::Int, finish::Int,
    )::Nothing
    count_track!(stats.point_returns, start, finish == start)
    count_track!(stats.loop_returns, loop_id, finish == start)
    return nothing
end

# ε, the target probability that the heuristic stop leaves out a solution, under the
# model that a missing solution is no harder to move to than the known ones.
const MISS_PROBABILITY = 1.0e-6
# The fruitless probability `f` before any track is counted: 53 generations at ε.
const PRIOR_FRUITLESS = 0.77

# Additive smoothing towards `PRIOR_FRUITLESS`, which keeps the estimate inside (0, 1)
# and fades as tracks are counted.
smoothed_frequency(hits::Int, trials::Int)::Float64 =
    (hits + 2 * PRIOR_FRUITLESS) / (trials + 2)

# The estimated probability that a generation misses a solution: the larger of the
# highest frequency with which a loop returns a point and the frequency of loops that
# move no point. With one known point every successful track is fruitless, so these
# frequencies are the fruitless frequency itself.
function fruitless_probability(stats::MonodromyStatistics)::Float64
    loops = stats.loop_returns
    observed = 0
    fixed = 0
    for i in eachindex(loops.tracks)
        loops.tracks[i] > 0 || continue
        observed += 1
        fixed += loops.returns[i] == loops.tracks[i]
    end
    f = smoothed_frequency(fixed, observed)
    points = stats.point_returns
    for i in eachindex(points.tracks)
        points.tracks[i] > 0 || continue
        f = max(f, smoothed_frequency(points.returns[i], points.tracks[i]))
    end
    return f
end

# The generations without a new solution after which, under the model of
# `MISS_PROBABILITY`, a missing solution is less likely than it.
fruitless_bound(stats::MonodromyStatistics)::Int =
    ceil(Int, log(MISS_PROBABILITY) / log(fruitless_probability(stats)))

function Base.show(io::IO, S::MonodromyStatistics)
    println(io, "MonodromyStatistics")
    println(io, " • tracked_loops → ", S.tracked_loops[])
    println(io, " • tracking_failures → ", S.tracking_failures[])
    if S.certification_attempts[] > 0
        println(io, " • certification_attempts → ", S.certification_attempts[])
        println(io, " • certified_duplicates → ", S.certified_duplicates[])
        println(io, " • uncertified_discards → ", S.uncertified_discards[])
    end
    print(io, " • solutions → ", S.solutions)
    return
end

function loop_tracked!(stats::MonodromyStatistics)
    Threads.atomic_add!(stats.tracked_loops, 1)
    return stats
end
function loop_failed!(stats::MonodromyStatistics)
    Threads.atomic_add!(stats.tracking_failures, 1)
    return stats
end
function loop_finished!(stats::MonodromyStatistics, nsolutions::Int)
    push!(stats.solutions, nsolutions)
    return stats
end
# `end_id == 0` marks a failed track.
function add_permutation!(
        stats::MonodromyStatistics, loop_id::Int, start_id::Int, end_id::Int,
    )
    perms = stats.permutations[loop_id]
    while length(perms) < start_id
        push!(perms, 0)
    end
    perms[start_id] = end_id
    return stats
end

function solutions_current_loop(stats::MonodromyStatistics, nsolutions::Int)
    return isempty(stats.solutions) ? nsolutions : nsolutions - stats.solutions[end]
end
function solutions_last_loop(stats::MonodromyStatistics)
    return length(stats.solutions) > 1 ? stats.solutions[end] - stats.solutions[end - 1] : 0
end

function loops_no_change(stats::MonodromyStatistics, nsolutions::Int)
    k = 0
    for i in length(stats.solutions):-1:1
        stats.solutions[i] == nsolutions || break
        k += 1
    end
    return max(k - 1, 0)
end

@noinline function make_showvalues(
        stats::MonodromyStatistics, queued::Int, solutions::Int,
    )
    return [
        ("tracked loops (queued)", "$(stats.tracked_loops[]) ($queued)"),
        (
            "solutions in current (last) loop",
            "$(solutions_current_loop(stats, solutions)) ($(solutions_last_loop(stats)))",
        ),
        (
            "generated loops (no change)",
            "$(stats.generated_loops[]) ($(loops_no_change(stats, solutions)))",
        ),
    ]
end
