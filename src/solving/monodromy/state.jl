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
    p₁ = convert(Vector{ComplexF64}, parameter_sampler(rng, p))
    p₂ = convert(Vector{ComplexF64}, parameter_sampler(rng, p))

    # Unused by the 3-segment vector loop.
    return MonodromyLoop(p, 0.5 .* (p₁ .- p), p₁, p₂)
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

trace_step(::Vector{ComplexF64}, ::Vector{PathResult})::Float64 = 0.0
trace_step(::AffineSubspace, results::Vector{PathResult})::Float64 =
    trace_step(map(solution, results))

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
    ω::Float64
    μ::Float64
    extended_precision::Bool
    collect_trace::Bool
end

function MonodromyJob(
        id::Int, loop_id::Int, loop::MonodromyLoop{P}, res::PathResult,
        collect_trace::Bool,
    ) where {P}
    return MonodromyJob{P}(
        id, loop_id, loop, solution(res), res.ω, res.μ,
        res.extended_precision_used, collect_trace,
    )
end

struct MonodromyJobResult
    id::Int
    loop_id::Int
    result::PathResult
    trace::Matrix{ComplexF64}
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
end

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
