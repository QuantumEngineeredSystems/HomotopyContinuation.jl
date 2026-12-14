"""
    MonodromyResult{S, B}

Contains the result of a [`Monodromy`](@ref) computation on a system of type `S`
from a base point of type `B`, a parameter vector or an [`AffineSubspace`](@ref).
"""
struct MonodromyResult{S, B} <: AbstractSolutionResult
    returncode::MonodromyCode.T
    results::Vector{PathResult}
    system::S
    parameters::B
    chart::Vector{ComplexF64}
    loops::Vector{MonodromyLoop{B}}
    statistics::@NamedTuple{
        tracked_loops::Int, generated_loops::Int, tracking_failures::Int,
        certified_duplicates::Int, certification_attempts::Int,
        discarded_uncertified::Int, valid_starts::Int, trace_collected::Bool,
        trace_paths::Int, trace_dropped::Int, seed::UInt32, certified_check::Bool,
        fruitless_bound::Int,
    }
    permutations::Vector{Vector{Int}}
    equivalence_classes::Bool
    trace_residual::Float64
    trace_tol::Float64
end

function Base.show(io::IO, result::MonodromyResult)
    println(io, "MonodromyResult")
    println(io, "="^length("MonodromyResult"))
    println(io, "• return_code → ", result.returncode)
    if result.equivalence_classes
        println(io, "• $(nsolutions(result)) classes of solutions (modulo group action)")
    else
        println(io, "• $(nsolutions(result)) solutions")
    end
    println(io, "• $(result.statistics.tracked_loops) tracked loops")
    print(io, "• random_seed → ", sprint(show, result.statistics.seed))
    if result.statistics.trace_collected
        print(io, "\n• trace_residual → ", sprint(show, result.trace_residual))
    end
    return
end

"""
    return_code(result::MonodromyResult)::MonodromyCode.T

Return why the monodromy computation stopped: `MonodromyCode.SUCCESS`,
`HEURISTIC_STOP`, `MAX_LOOPS_NO_PROGRESS`, `INCOMPLETE`, `TIMEOUT`, `TERMINATED_CALLBACK`, `INVALID_STARTVALUE` or
`INTERRUPTED`.
"""
return_code(result::MonodromyResult)::MonodromyCode.T = result.returncode

"""
    statistics(result::MonodromyResult) -> NamedTuple

The counts of the run, its seed and two flags, taken when the run ended:

* `tracked_loops`, `tracking_failures`: the loop tracks that succeeded and failed;
* `generated_loops`: the loops drawn;
* `valid_starts`: the distinct start solutions that passed the start check;
* `certification_attempts`, `certified_duplicates`, `discarded_uncertified`: the
  endpoints offered to certification, those certified as a known solution, and
  those dropped because certification could not decide them; all `0` unless
  `certified_check`;
* `certified_check`: whether duplicates were certified
  (`duplicate_check = CertifiedDuplicates()`), so a zero count is not mistaken
  for none found;
* `trace_collected`: whether a subspace run's trace test summed every returned
  point around one loop, so that [`trace_residual`](@ref) exists;
* `trace_paths`, `trace_dropped`: the points that trace summed and the paths that
  failed around the trace loop;
* `seed`: the seed of the run;
* `fruitless_bound`: the generations in a row without a new solution after which
  the run's own estimate stops it, from all its loops, see [`Monodromy`](@ref). A run
  that stopped with fewer, by `MAX_LOOPS_NO_PROGRESS`, stopped on the cap.
"""
statistics(r::MonodromyResult) = r.statistics

"""
    system(result::MonodromyResult)

The system the monodromy run of `result` solved, as it was passed to
[`solve`](@ref).
"""
system(r::MonodromyResult) = r.system

"""
    trace_tol(result::MonodromyResult) -> Float64

The `trace_tol` of the [`Monodromy`](@ref) run of `result`: the threshold below
which its in-run trace test passed.
"""
trace_tol(r::MonodromyResult)::Float64 = r.trace_tol

"""
    chart(result::MonodromyResult) -> Vector{ComplexF64}

The affine chart `c` (`c·x = 1`) the solutions of `result` lie on, which a run on a
homogeneous system draws; empty for an affine run. Points of two runs on one
homogeneous system are compared after mapping them onto one chart.
"""
chart(r::MonodromyResult)::Vector{ComplexF64} = r.chart

"""
    path_results(result::MonodromyResult)

Returns the computed [`PathResult`](@ref)s, one per distinct solution.
"""
path_results(r::MonodromyResult)::Vector{PathResult} = r.results

# Monodromy deduplicates during the run, so every index is a representative.
solution_indices(r::MonodromyResult) = eachindex(r.results)

"""
    base_point(result::MonodromyResult)

The point of the loops' base: the parameter vector of a parameter monodromy, or
the [`AffineSubspace`](@ref) of a subspace monodromy. The solutions of `result`
lie over it.
"""
base_point(r::MonodromyResult) = r.parameters

"""
    trace_residual(result::MonodromyResult) -> Float64

The residual of the trace test over the returned points of a subspace monodromy,
as for a [`TraceTestResult`](@ref): the second difference of the three traces relative to
the norms of the points, which vanishes for a complete witness set. Throws an `ArgumentError`
unless `statistics(result).trace_collected`.
"""
function trace_residual(r::MonodromyResult)::Float64
    r.statistics.trace_collected || throw(
        ArgumentError(
            "the monodromy run carries no conclusive trace test; check " *
                "`statistics(result).trace_collected` first.",
        ),
    )
    return r.trace_residual
end

"""
    monodromy_permutations(r::MonodromyResult; reduced = true)

Return the permutations of the solutions that are induced by tracking over the
loops, as a matrix whose columns are permutations. If `reduced = false`, all
recorded permutations are returned; otherwise repetitions are removed.
If a solution was not tracked in a loop, the corresponding entry is 0.
"""
function monodromy_permutations(r::MonodromyResult; reduced::Bool = true)::Matrix{Int}
    π = reduced ? unique(r.permutations) : r.permutations
    N = nsolutions(r; singularity = Singularity.ANY)
    for πⱼ in π
        N = max(N, length(πⱼ))
        isempty(πⱼ) || (N = max(N, maximum(πⱼ)))
    end

    A = zeros(Int, N, length(π))
    for (j, πⱼ) in enumerate(π), i in eachindex(πⱼ)
        A[i, j] = πⱼ[i]
    end
    return A
end
