const CertificationOutcome = Union{
    CertificationResult, IteratorCertificationResult, DistinctCertifiedSolutions,
}

const CertificateHolder = Union{CertificationResult, DistinctCertifiedSolutions}

"""
    solutions(R; only_real = false)

Return the midpoints of the certified intervals of the distinct certified
solutions of a [`CertificationResult`](@ref), an
[`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref),
or of the ones certified real with `only_real`.
"""
solutions(R::CertificateHolder; only_real::Bool = false)::Vector{Vector{ComplexF64}} =
    map(solution, certificates(R; only_real))

"""
    real_solutions(R)

Return the real parts of the distinct certified solutions of `R` certified to be
real, as `solutions(R; only_real = true)` does with their imaginary parts.
"""
real_solutions(R::CertificationOutcome)::Vector{Vector{Float64}} =
    Vector{Float64}[real.(s) for s in solutions(R; only_real = true)]

const CertificationCounts = @NamedTuple{
    candidates::Int, certified::Int, uncertified::Int, duplicates::Int,
}

"""
    statistics(R) -> NamedTuple

The counts of the certification outcome `R`, a [`CertificationResult`](@ref), an
[`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref):

* `candidates`: the solution candidates offered to `R`;
* `certified`: the candidates that certified, duplicates included;
* `uncertified`: the candidates that could not be certified;
* `duplicates`: the certified candidates whose solution another candidate
  certified first.

Every candidate is counted once as certified or uncertified, so
`candidates == certified + uncertified`, and a certified one once more as a
distinct solution or a duplicate, so `certified == nsolutions(R) + duplicates`.
The number of distinct certified solutions is [`nsolutions`](@ref).

An `IteratorCertificationResult` adds:

* `tracked`: the paths tracked over all passes; a refinement pass tracks the
  paths of one leaf again, so a path can count more than once;
* `start_solutions`: the start solutions of the underlying solve; a restricted
  iterator tracks fewer paths than this;
* `leaves`: the leaves of the final partition;
* `max_leaf_size`: the enclosures in the largest leaf;
* `oversized_leaves`: the leaves holding more than `leaf_size_bound` enclosures;
* `unsplittable_leaves`: the leaves that could not be refined further in the
  chosen coordinate;
* `leaf_splits`: the leaf splits performed.

On it the four candidate counts are the assignment pass's, and a leaf left
oversized and uncertified holds certified candidates that are neither distinct
solutions nor duplicates.
"""
function statistics(R::CertificationResult)::CertificationCounts
    candidates = length(R.certificates)
    certified = count(c -> c.certified, R.certificates)
    return (;
        candidates, certified, uncertified = candidates - certified,
        duplicates = sum(cluster -> length(cluster) - 1, R.clusters; init = 0),
    )
end

function statistics(d::DistinctCertifiedSolutions)::CertificationCounts
    candidates = d.tally.candidates[]
    uncertified = d.tally.uncertified[]
    return (;
        candidates, certified = candidates - uncertified, uncertified,
        duplicates = d.tally.duplicates[],
    )
end

function statistics(
        R::IteratorCertificationResult,
    )::@NamedTuple{
        candidates::Int, certified::Int, uncertified::Int, duplicates::Int,
        tracked::Int, start_solutions::Int, leaves::Int, max_leaf_size::Int,
        oversized_leaves::Int, unsplittable_leaves::Int, leaf_splits::Int,
    }
    candidates = R.stats.ncandidates
    certified = R.stats.certified
    return (;
        candidates, certified, uncertified = candidates - certified,
        duplicates = R.stats.duplicates,
        tracked = R.stats.ntracked,
        start_solutions = R.nstart_solutions,
        leaves = length(R.bsp),
        max_leaf_size = maximum(R.bsp.counts; init = 0),
        oversized_leaves = count(>(R.options.leaf_size_bound), R.bsp.counts),
        unsplittable_leaves = count(R.bsp.unsplittable),
        leaf_splits = R.stats.splits,
    )
end

function show_counts(io::IO, R::CertificationOutcome)
    s = statistics(R)
    println(
        io, "• ", s.candidates, " candidates (", s.certified, " certified, ",
        s.uncertified, " uncertified)",
    )
    println(io, "• ", s.duplicates, " duplicates")
    print(io, "• ", nsolutions(R), " distinct certified solutions (", nsolutions(R; only_real = true), " real)")
    return
end
