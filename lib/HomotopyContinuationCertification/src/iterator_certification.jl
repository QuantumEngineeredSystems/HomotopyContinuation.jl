# Breiding, Brysiewicz and Johnson, "Low-Memory Numerical Certification"
# (arXiv:2604.16623).

struct BSPLeafEntry
    index::Int
    lo::Float64
    hi::Float64
end

"""
    BSPPartition

The binary partition of the real line that [`certify`](@ref) builds for a
`ResultIterator`. Each leaf is an interval carrying the number of certified
enclosures assigned to it. Iterate it, or `collect` it, to read the leaves in
increasing order; `length` counts them.
"""
struct BSPPartition
    # Leaf `i` is `(cuts[i], cuts[i + 1])`; the cuts run from -Inf to Inf, so every finite
    # enclosure lies in some leaf.
    cuts::Vector{Float64}
    counts::Vector{Int}
    unsplittable::BitVector
end

leaf_count(bsp::BSPPartition)::Int = length(bsp.counts)
leaf_lo(bsp::BSPPartition, i::Int)::Float64 = bsp.cuts[i]
leaf_hi(bsp::BSPPartition, i::Int)::Float64 = bsp.cuts[i + 1]

function build_partition(boundaries::Vector{Float64})::BSPPartition
    cuts = [-Inf; boundaries; Inf]
    n = length(cuts) - 1
    return BSPPartition(cuts, zeros(Int, n), falses(n))
end

# A leaf owns its lower cut only, so an enclosure reaching a cut straddles it and two
# enclosures touching at a cut are never separated without being compared.
leaf_at(bsp::BSPPartition, x::Float64)::Int =
    min(searchsortedlast(bsp.cuts, x), leaf_count(bsp))

# Keyed by lower cut, which is the merged leaf's own key.
function merge_covering_leaves!(
        bsp::BSPPartition, by_leaf::Dict{Float64, Vector{BSPLeafEntry}},
        lo::Float64, hi::Float64,
    )::Int
    left, right = leaf_at(bsp, lo), leaf_at(bsp, hi)
    right <= left && return left

    merged = get!(() -> BSPLeafEntry[], by_leaf, leaf_lo(bsp, left))
    for i in (left + 1):right
        bsp.counts[left] += bsp.counts[i]
        key = leaf_lo(bsp, i)
        haskey(by_leaf, key) && append!(merged, pop!(by_leaf, key))
    end
    deleteat!(bsp.cuts, (left + 1):right)
    deleteat!(bsp.counts, (left + 1):right)
    deleteat!(bsp.unsplittable, (left + 1):right)
    bsp.unsplittable[left] = false
    return left
end

function ensure_leaf!(
        bsp::BSPPartition, by_leaf::Dict{Float64, Vector{BSPLeafEntry}},
        lo::Float64, hi::Float64,
    )::Int
    i = leaf_at(bsp, lo)
    hi < leaf_hi(bsp, i) && return i
    return merge_covering_leaves!(bsp, by_leaf, lo, hi)
end

function split_leaf!(bsp::BSPPartition, i::Int, cut::Float64)::Nothing
    insert!(bsp.cuts, i + 1, cut)
    bsp.counts[i] = 0
    insert!(bsp.counts, i + 1, 0)
    bsp.unsplittable[i] = false
    insert!(bsp.unsplittable, i + 1, false)
    return nothing
end

leaf_stats(bsp::BSPPartition, leaf_size_bound::Int) =
    (maximum(bsp.counts; init = 0), count(>(leaf_size_bound), bsp.counts))

const BSPLeafInfo = @NamedTuple{
    lo::Float64, hi::Float64, nenclosures::Int, unsplittable::Bool,
}

Base.eltype(::Type{BSPPartition}) = BSPLeafInfo
Base.length(bsp::BSPPartition)::Int = leaf_count(bsp)

function Base.iterate(bsp::BSPPartition, i::Int = 1)
    i > leaf_count(bsp) && return nothing
    leaf = (
        lo = leaf_lo(bsp, i), hi = leaf_hi(bsp, i),
        nenclosures = bsp.counts[i], unsplittable = bsp.unsplittable[i],
    )
    return leaf, i + 1
end

Base.show(io::IO, bsp::BSPPartition) =
    print(io, "BSPPartition with ", leaf_count(bsp), " leaves")

function Base.show(io::IO, ::MIME"text/plain", bsp::BSPPartition)
    println(io, "BSPPartition")
    println(io, "============")
    occupied = findall(>(0), bsp.counts)
    for i in Iterators.take(occupied, 10)
        println(io, "• (", leaf_lo(bsp, i), ", ", leaf_hi(bsp, i), ") => ", bsp.counts[i])
    end
    length(occupied) > 10 && println(io, " ⋮ (", length(occupied) - 10, " more)")
    return
end

"""
    IteratorCertification(certification = Certification(); leaf_size_bound,
                          coordinate, boundaries, ε, max_depth,
                          certify_oversized_leaves)

Options for [`certify`](@ref) of a `ResultIterator`, which certifies without
holding every certificate at once. `certification` holds the per-solution
[`Certification`](@ref) options, progress included.

## Options

The options describe the partition of the real line the solutions are filed into.

- `leaf_size_bound = 50_000`: how many enclosures a leaf may hold before it is
  split. Only a single leaf's certificates are held at once, so this bounds the
  memory. A leaf cannot be refined below the number of enclosures that overlap in
  `coordinate`, which is at least the number of paths reaching the same solution,
  so a bound under that leaves an oversized leaf. Positive.
- `coordinate = 1`: the solution coordinate whose real part is partitioned.
  Positive.
- `boundaries = -100:0.1:100`: the initial cut points, which must be finite.
- `ε = 1.0e-4`: how far a proposed cut is placed from the enclosure it is
  derived from, in the units of the coordinate. Positive and finite.
- `max_depth = 500`: how deep the refinement may go. `0` splits nothing.
  Non-negative.
- `certify_oversized_leaves = false`: whether a leaf that stayed oversized is
  certified anyway. Its size is reported either way.
"""
struct IteratorCertification
    certification::Certification
    leaf_size_bound::Int
    coordinate::Int
    boundaries::Vector{Float64}
    ε::Float64
    max_depth::Int
    certify_oversized_leaves::Bool
end

function IteratorCertification(
        certification::Certification = Certification();
        leaf_size_bound::Int = 50_000,
        coordinate::Int = 1,
        boundaries::AbstractVector{<:Real} = -100:0.1:100,
        ε::Real = 1.0e-4,
        max_depth::Int = 500,
        certify_oversized_leaves::Bool = false,
    )
    leaf_size_bound > 0 ||
        throw(ArgumentError("`leaf_size_bound` must be positive, got $leaf_size_bound."))
    coordinate > 0 ||
        throw(ArgumentError("`coordinate` must be positive, got $coordinate."))
    ε > 0 && isfinite(ε) ||
        throw(ArgumentError("`ε` must be positive and finite, got $ε."))
    max_depth >= 0 ||
        throw(ArgumentError("`max_depth` must be nonnegative, got $max_depth."))
    cuts = unique!(sort!(Vector{Float64}(boundaries)))
    all(isfinite, cuts) || throw(ArgumentError("`boundaries` must be finite."))
    return IteratorCertification(
        certification, leaf_size_bound, coordinate, cuts, ε, max_depth, certify_oversized_leaves,
    )
end

@enumx IteratorCertificationPhase assignment refinement finished

mutable struct IteratorCertificationStats
    phase::IteratorCertificationPhase.T
    # `ntracked` spans every pass; the other counts are the assignment pass's own, since
    # later passes recertify inside one leaf.
    ntracked::Int
    ncandidates::Int
    certified::Int
    duplicates::Int
    splits::Int
    processed_leaves::Int
    leaves::Int
end

IteratorCertificationStats() = IteratorCertificationStats(
    IteratorCertificationPhase.assignment, 0, 0, 0, 0, 0, 0, 0,
)

const PROGRESS_DT = 0.2

phase_name(phase::IteratorCertificationPhase.T)::String =
    phase === IteratorCertificationPhase.assignment ? "assignment" :
    phase === IteratorCertificationPhase.refinement ? "refinement" : "finished"

iterator_showvalues(s::IteratorCertificationStats, nsolutions::Int) = (
    ("phase", phase_name(s.phase)),
    ("# paths tracked", s.ntracked),
    ("# certified (uncertified)", string(s.certified, " (", s.ncandidates - s.certified, ")")),
    ("# distinct certified", nsolutions),
    ("# leaves (processed)", string(s.leaves, " (", s.processed_leaves, ")")),
    ("# leaf splits", s.splits),
)

struct CertifiedPoint
    solution::Vector{ComplexF64}
    real::Bool
end

"""
    IteratorCertificationResult

The result of [`certify`](@ref) for a `ResultIterator`. It holds the distinct
certified solutions, read with [`solutions`](@ref) and [`real_solutions`](@ref),
the counts of [`ncandidates`](@ref) and its family, and the partition the
solutions were filed into, but not their certificates: the point of this route is
that the certificates are never all held at once.
"""
struct IteratorCertificationResult
    # Leaf counts are read off `bsp` rather than stored, so they cannot drift.
    bsp::BSPPartition
    options::IteratorCertification
    nstart_solutions::Int
    stats::IteratorCertificationStats
    # In the order of the leaves, and within a leaf of the paths.
    points::Vector{CertifiedPoint}
end

"""
    bsp(R::IteratorCertificationResult)

Return the [`BSPPartition`](@ref) of the real line the solutions were filed into.
"""
bsp(R::IteratorCertificationResult)::BSPPartition = R.bsp

"""
    nstart_solutions(R::IteratorCertificationResult)

Return the number of start solutions of the underlying solve. A restricted
iterator tracks fewer paths than this.
"""
nstart_solutions(R::IteratorCertificationResult)::Int = R.nstart_solutions

"""
    ntracked(R::IteratorCertificationResult)

Return the number of paths tracked over all passes. A refinement pass tracks the
paths of one leaf again, so a path can count more than once.
"""
ntracked(R::IteratorCertificationResult)::Int = R.stats.ntracked


# A leaf left oversized and uncertified holds certified candidates that are neither
# distinct solutions nor duplicates.
ncandidates(R::IteratorCertificationResult)::Int = R.stats.ncandidates
ncertified(R::IteratorCertificationResult)::Int = R.stats.certified
nuncertified(R::IteratorCertificationResult)::Int = ncandidates(R) - ncertified(R)
nduplicates(R::IteratorCertificationResult)::Int = R.stats.duplicates
nsolutions(R::IteratorCertificationResult)::Int = length(R.points)
nreal(R::IteratorCertificationResult)::Int = count(point -> point.real, R.points)

solutions(
    R::IteratorCertificationResult; only_real::Bool = false,
)::Vector{Vector{ComplexF64}} =
    Vector{ComplexF64}[point.solution for point in R.points if !only_real || point.real]

"""
    nleaves(R::IteratorCertificationResult)

Return the number of leaves in the final partition.
"""
nleaves(R::IteratorCertificationResult)::Int = length(R.bsp)

"""
    max_leaf_size(R::IteratorCertificationResult)

Return the number of enclosures in the largest leaf.
"""
max_leaf_size(R::IteratorCertificationResult)::Int = maximum(R.bsp.counts; init = 0)

"""
    oversized_leaves(R::IteratorCertificationResult)

Return the number of leaves holding more than `leaf_size_bound` enclosures.
"""
oversized_leaves(R::IteratorCertificationResult)::Int =
    count(>(R.options.leaf_size_bound), R.bsp.counts)

"""
    unsplittable_leaves(R::IteratorCertificationResult)

Return the number of leaves that could not be refined further in the chosen
coordinate.
"""
unsplittable_leaves(R::IteratorCertificationResult)::Int = count(R.bsp.unsplittable)

"""
    nleaf_splits(R::IteratorCertificationResult)

Return the number of leaf splits performed.
"""
nleaf_splits(R::IteratorCertificationResult)::Int = R.stats.splits

Base.show(io::IO, R::IteratorCertificationResult) = print(
    io, "IteratorCertificationResult with ", nsolutions(R),
    " distinct certified solutions",
)

function Base.show(io::IO, ::MIME"text/plain", R::IteratorCertificationResult)
    println(io, "IteratorCertificationResult")
    println(io, "===========================")
    show_counts(io, R)
    println(io)
    println(io, "• ", ntracked(R), " paths tracked over all passes")
    println(io, "• max leaf size: ", max_leaf_size(R))
    println(io, "• ", nleaves(R), " leaves")
    oversized = oversized_leaves(R)
    if oversized > 0
        println(
            io, "• ", oversized, " oversized leaves remain (",
            unsplittable_leaves(R), " unsplittable in this coordinate)",
        )
    end
    return
end

payload_index(entry::BSPLeafEntry)::Int = entry.index
payload_index(cert::AbstractSolutionCertificate)::Int = index(cert)

struct IteratorCertificationContext{
        S <: System,
        Pred,
        CertT <: AbstractSolutionCertificate,
        M <: Union{ProgressMeter.ProgressUnknown, NoProgress},
    }
    system::S
    cert_params::CertificationParameters
    is_real_system::Bool
    predicate::Pred
    certificate_type::Type{CertT}
    options::IteratorCertification
    # One reference point for the whole run: it only decides how the per-leaf
    # interval tree buckets certificates, never whether two of them overlap.
    reference_point::Vector{ComplexF64}
    # Built once: a `CertificationCache` is expensive and the route makes many passes. The
    # tracking workers live in the iterator's cache, which every `restrict` shares.
    caches::Vector{CertificationCache}
    # The parent iterator's selected start indices, so a leaf's mask costs one
    # write per entry rather than a walk over every start solution.
    selected::Vector{Int}
    stats::IteratorCertificationStats
    points::Vector{CertifiedPoint}
    # How many passes the refinement needs is not known in advance, so the meter
    # counts paths tracked rather than a fraction of a known total.
    meter::M
end

# The certificate is dropped as soon as `keep` returns, so a pass that keeps only an
# enclosure holds nothing else per path.
function certified_pass(
        keep::K,
        ::Type{Payload},
        ri::ResultIterator,
        ctx::IteratorCertificationContext{S, Pred, CertT},
        exec::Union{SerialExecutor, ThreadedExecutor},
    ) where {K, Payload, S, Pred, CertT}
    payloads = Payload[]
    lk = ReentrantLock()
    caches = cache_pool(ctx.caches)
    alg = ctx.options.certification
    stats = ctx.stats
    # Only the assignment pass certifies every solution once, so it is the one whose
    # certified counts mean anything; later passes recertify inside one leaf.
    counting = stats.phase === IteratorCertificationPhase.assignment

    foreach_path(() -> take!(caches), ri, exec) do cache, k, path_result
        if !(ctx.predicate(path_result)::Bool && is_success(path_result))
            Base.@lock lk begin
                stats.ntracked += 1
                draw_progress!(ctx, true)
            end
            return nothing
        end
        cert = certify_solution(
            ctx.system, solution(path_result), ctx.cert_params, cache, k,
            ctx.is_real_system, CertT, alg.max_precision, alg.refine_solution,
        )
        Base.@lock lk begin
            stats.ntracked += 1
            certified = is_certified(cert)
            certified && push!(payloads, keep(k, cert))
            if counting
                stats.ncandidates += 1
                certified && (stats.certified += 1)
            end
            draw_progress!(ctx, true)
        end
        return nothing
    end
    close(caches)

    # Tasks finish out of order; per-leaf dedup picks a representative that decides the
    # real/complex counts, so payloads are restored to iterator order.
    sort!(payloads; by = payload_index)
    return payloads
end

# Per-path calls run inside the pass's lock, so the allocating `showvalues` tuple is
# built only when a redraw is due.
draw_progress!(ctx::IteratorCertificationContext, throttled::Bool = false)::Nothing =
    draw_progress!(ctx.meter, ctx.stats, length(ctx.points), throttled)
draw_progress!(::NoProgress, ::IteratorCertificationStats, ::Int, ::Bool)::Nothing = nothing
function draw_progress!(
        meter::ProgressMeter.ProgressUnknown, stats::IteratorCertificationStats,
        nsolutions::Int, throttled::Bool,
    )::Nothing
    throttled && time() < meter.tlast + PROGRESS_DT && return nothing
    ProgressMeter.update!(meter; showvalues = iterator_showvalues(stats, nsolutions))
    return nothing
end

function finish_progress!(ctx::IteratorCertificationContext)::Nothing
    ctx.stats.phase = IteratorCertificationPhase.finished
    return finish_progress!(ctx.meter, ctx.stats, length(ctx.points))
end
finish_progress!(::NoProgress, ::IteratorCertificationStats, ::Int)::Nothing = nothing
function finish_progress!(
        meter::ProgressMeter.ProgressUnknown, stats::IteratorCertificationStats,
        nsolutions::Int,
    )::Nothing
    ProgressMeter.finish!(meter; showvalues = iterator_showvalues(stats, nsolutions))
    return nothing
end

function project(cert::AbstractSolutionCertificate, coordinate::Int)
    I = interval(cert)::AcbMatrix
    re = real(IComplexF64(Arblib.ref(I, coordinate, 1)))
    return re.lo, re.hi
end

function entry_pass(
        ri::ResultIterator, ctx::IteratorCertificationContext,
        exec::Union{SerialExecutor, ThreadedExecutor},
    )
    coordinate = ctx.options.coordinate
    return certified_pass(
        (k, cert) -> BSPLeafEntry(k, project(cert, coordinate)...),
        BSPLeafEntry, ri, ctx, exec,
    )
end

certificate_pass(
    ri::ResultIterator,
    ctx::IteratorCertificationContext{S, Pred, CertT},
    exec::Union{SerialExecutor, ThreadedExecutor},
) where {S, Pred, CertT} =
    certified_pass((_, cert) -> cert, CertT, ri, ctx, exec)

# An entry's index is its position in `ri`'s selection, not a start index.
function leaf_iterator(
        ri::ResultIterator, selected::Vector{Int}, entries::Vector{BSPLeafEntry},
    )::ResultIterator
    mask = falses(npaths(ri))
    for entry in entries
        mask[selected[entry.index]] = true
    end
    return restrict(ri, mask)
end

# Half-open on the right, the way `ensure_leaf!` files an enclosure.
inside(entry::BSPLeafEntry, lo::Float64, hi::Float64)::Bool =
    lo <= entry.lo && entry.hi < hi

# Sorting by upper endpoint makes the candidates the gaps after each enclosure; one is
# admissible exactly when no later enclosure starts at or before it.
function best_split(
        entries::Vector{BSPLeafEntry}, lo::Float64, hi::Float64, ε::Float64,
    )::Tuple{Bool, Float64}
    n = length(entries)
    n > 1 || return (false, lo)
    order = sortperm(entries; by = entry -> entry.hi)
    lower_bound_after = fill(Inf, n + 1)
    for k in n:-1:1
        lower_bound_after[k] = min(lower_bound_after[k + 1], entries[order[k]].lo)
    end

    best = lo
    imbalance = typemax(Int)
    for k in 1:(n - 1)
        cut = entries[order[k]].hi + ε
        cut < lower_bound_after[k + 1] || continue
        lo < cut < hi || continue
        score = abs(2k - n)
        if score < imbalance
            imbalance = score
            best = cut
        end
    end
    return (imbalance < typemax(Int), best)
end

# Accepting the cut is the separation certificate: every enclosure lies strictly on one
# side, so solutions in different children cannot coincide.
function partition_entries(entries::Vector{BSPLeafEntry}, cut::Float64)
    left = BSPLeafEntry[]
    right = BSPLeafEntry[]
    for entry in entries
        if entry.hi < cut
            push!(left, entry)
        elseif cut < entry.lo
            push!(right, entry)
        else
            error(
                "Internal error: the cut $cut crosses the enclosure " *
                    "($(entry.lo), $(entry.hi)).",
            )
        end
    end
    return left, right
end

# Depth first, so only the current branch is held; returns the index past the
# subtree's leaves, where the walk resumes.
function process_leaf!(
        bsp::BSPPartition, i::Int, ri::ResultIterator,
        entries::Vector{BSPLeafEntry}, depth::Int,
        ctx::IteratorCertificationContext, exec::Union{SerialExecutor, ThreadedExecutor},
    )::Int
    options = ctx.options
    lo, hi = leaf_lo(bsp, i), leaf_hi(bsp, i)
    record_leaf_progress!(ctx, bsp)

    if length(entries) > options.leaf_size_bound && depth < options.max_depth
        found, cut = best_split(entries, lo, hi, options.ε)
        if found
            return split_and_recurse!(bsp, i, cut, entries, ri, depth, ctx, exec)
        end
        bsp.unsplittable[i] = true
    end

    bsp.counts[i] = length(entries)
    ctx.stats.processed_leaves += 1
    if isempty(entries) ||
            (length(entries) > options.leaf_size_bound && !options.certify_oversized_leaves)
        record_leaf_progress!(ctx, bsp)
        return i + 1
    end

    certify_leaf!(
        leaf_iterator(ri, ctx.selected, entries), lo, hi, length(entries), ctx, exec,
    )
    record_leaf_progress!(ctx, bsp)
    return i + 1
end

function split_and_recurse!(
        bsp::BSPPartition, i::Int, cut::Float64, entries::Vector{BSPLeafEntry},
        ri::ResultIterator, depth::Int,
        ctx::IteratorCertificationContext, exec::Union{SerialExecutor, ThreadedExecutor},
    )::Int
    left_entries, right_entries = partition_entries(entries, cut)
    split_leaf!(bsp, i, cut)
    ctx.stats.splits += 1
    record_leaf_progress!(ctx, bsp)

    next = process_leaf!(bsp, i, ri, left_entries, depth + 1, ctx, exec)
    return process_leaf!(bsp, next, ri, right_entries, depth + 1, ctx, exec)
end

function record_leaf_progress!(
        ctx::IteratorCertificationContext, bsp::BSPPartition,
    )::Nothing
    ctx.stats.leaves = leaf_count(bsp)
    return draw_progress!(ctx)
end

# Only this leaf's certificates are held, and they are released when it returns.
function certify_leaf!(
        leaf_iter::ResultIterator, lo::Float64, hi::Float64, expected::Int,
        ctx::IteratorCertificationContext{S, Pred, CertT},
        exec::Union{SerialExecutor, ThreadedExecutor},
    )::Nothing where {S, Pred, CertT}
    certs = certificate_pass(leaf_iter, ctx, exec)
    # The partition rests on reproducible enclosures; a re-tracked leaf with fewer of them,
    # or one reaching outside, would leave a solution unaccounted for or unseparated.
    length(certs) == expected || error(
        "Re-tracking a leaf certified $(length(certs)) of $expected enclosures.",
    )
    distinct = DistinctSolutionCertificates(
        ctx.reference_point;
        extended_certificate = (CertT === ExtendedSolutionCertificate),
    )
    for cert in certs
        entry = BSPLeafEntry(0, project(cert, ctx.options.coordinate)...)
        inside(entry, lo, hi) || error(
            "Re-tracking a leaf enclosed a solution in ($(entry.lo), $(entry.hi)), " *
                "which reaches outside the leaf ($lo, $hi) it was filed into.",
        )
        added, _ = add_certificate!(distinct, cert)
        if added
            push!(ctx.points, CertifiedPoint(solution(cert), is_real(cert)))
        else
            ctx.stats.duplicates += 1
        end
    end
    return nothing
end

# Entry lists are keyed by their leaf's lower cut, which survives a merge where an
# index would not.
function assign_initial_leaves!(
        bsp::BSPPartition, ri::ResultIterator,
        ctx::IteratorCertificationContext, exec::Union{SerialExecutor, ThreadedExecutor},
    )
    entries = entry_pass(ri, ctx, exec)
    by_leaf = Dict{Float64, Vector{BSPLeafEntry}}()
    for entry in entries
        i = ensure_leaf!(bsp, by_leaf, entry.lo, entry.hi)
        push!(get!(() -> BSPLeafEntry[], by_leaf, leaf_lo(bsp, i)), entry)
        bsp.counts[i] += 1
    end
    return by_leaf
end

function certify_iterator(
        ri::ResultIterator,
        F::System,
        predicate::Pred,
        cert_params::CertificationParameters,
        cache::CertificationCache,
        ::Type{CertT},
        alg::IteratorCertification,
        exec::Union{SerialExecutor, ThreadedExecutor},
        meter::Union{ProgressMeter.ProgressUnknown, NoProgress},
    )::IteratorCertificationResult where {Pred, CertT <: AbstractSolutionCertificate}
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    alg.coordinate <= n || throw(
        ArgumentError(
            "`coordinate` must be at most the number of variables ($n), got " *
                "$(alg.coordinate).",
        ),
    )

    # Only as many caches as tasks will run: `replay_ntasks` may drop to one, and a
    # `CertificationCache` is too costly to build per idle task.
    selected = findall(selection(ri))
    ntasks = min(replay_ntasks(ri, exec), max(length(selected), 1))
    ctx = IteratorCertificationContext(
        F, cert_params, is_real(F), predicate, CertT, alg, randn(ComplexF64, n),
        cache_set(F, cache, ntasks), selected,
        IteratorCertificationStats(), CertifiedPoint[], meter,
    )
    stats = ctx.stats

    bsp = build_partition(alg.boundaries)
    start_length = npaths(ri)
    by_leaf = assign_initial_leaves!(bsp, ri, ctx, exec)
    stats.phase = IteratorCertificationPhase.refinement
    draw_progress!(ctx)

    no_entries = BSPLeafEntry[]
    i = 1
    while i <= leaf_count(bsp)
        # A leaf may split into a subtree, so the walk resumes past the leaves it left.
        entries = get(by_leaf, leaf_lo(bsp, i), no_entries)
        if isempty(entries)
            stats.processed_leaves += 1
            i += 1
            continue
        end
        i = process_leaf!(bsp, i, ri, entries, 0, ctx, exec)
    end

    max_size, oversized = leaf_stats(bsp, alg.leaf_size_bound)
    finish_progress!(ctx)
    if oversized > 0 && !alg.certify_oversized_leaves
        # Certified but never deduplicated, so they are missing from the distinct counts;
        # saying so keeps the answer partial rather than wrong.
        @warn "$oversized leaf/leaves hold more than leaf_size_bound = " *
            "$(alg.leaf_size_bound) enclosures (largest: $max_size) and were left " *
            "uncertified, so the distinct counts omit them. Raise leaf_size_bound, " *
            "raise max_depth, pick another coordinate, or pass " *
            "certify_oversized_leaves = true."
    end
    return IteratorCertificationResult(bsp, alg, start_length, stats, ctx.points)
end

# A lazy filter is carried as a predicate rather than materialized, so `certify` still
# sees every path exactly once per pass.
iterator_and_predicate(ri::ResultIterator) = (ri, Returns(true))
function iterator_and_predicate(it::Iterators.Filter)
    inner, predicate = iterator_and_predicate(it.itr)
    return inner, x -> predicate(x) && it.flt(x)::Bool
end
iterator_and_predicate(it) = throw(
    ArgumentError(
        "`certify` takes a `ResultIterator`, or a `Iterators.filter` of one, got " *
            "$(typeof(it)).",
    ),
)

# No type spells a filter nest bottoming out at a `ResultIterator`, so every
# `Iterators.Filter` is accepted and `iterator_and_predicate` decides.
const IteratorLike = Union{ResultIterator, Iterators.Filter}

"""
    certify(F, ri::ResultIterator, [p], alg = IteratorCertification(); executor,
            show_progress, cache)

Certify the solutions a `ResultIterator` tracks without ever holding every
certificate at once, and return an [`IteratorCertificationResult`](@ref).

The certified solutions are filed into a partition of one coordinate's real line
by their enclosure, refined until each part holds at most `leaf_size_bound` of
them, and certified one part at a time; two solutions in different parts are
separated in that coordinate, so neither has to be compared against the other.
See [`IteratorCertification`](@ref) for the options, and note that the iterator is
tracked several times over: once to place the solutions, and again per part.

Only the endpoints with `is_success` are certified, singular ones included. This
differs from `certify(F, path_results)`, which certifies every endpoint given, and
from `certify(F, result)`, which takes the nonsingular ones.

A lazily filtered iterator (`Iterators.filter(f, ri)`) is accepted and certifies
the successful results passing `f`.

The counts returned are of certified enclosures, not of paths: `p` is enclosed
and what is certified is `F` at that enclosure, exactly as for the other `certify`
methods. The `executor`, `show_progress` and `cache` keywords are as there.
"""
function certify(
        F::System,
        it::IteratorLike,
        p::AbstractVector,
        alg::IteratorCertification = IteratorCertification();
        executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::CertificationCache = CertificationCache(F),
    )::IteratorCertificationResult
    ri, predicate = iterator_and_predicate(it)
    cert_params = certification_parameters(F, p; prec = alg.certification.max_precision)
    CertT = alg.certification.extended_certificate ? ExtendedSolutionCertificate :
        SolutionCertificate
    # The progress branch is taken once, so each call compiles against one
    # concrete progress type instead of a union.
    return if show_progress
        certify_iterator(
            ri, F, predicate, cert_params, cache, CertT, alg, executor,
            make_progress_spinner("Certifying iterator... ", PROGRESS_DT, true),
        )
    else
        certify_iterator(
            ri, F, predicate, cert_params, cache, CertT, alg, executor, NoProgress(),
        )
    end
end

certify(
    F::System, it::IteratorLike, alg::IteratorCertification = IteratorCertification();
    executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
    show_progress::Bool = true,
    cache::CertificationCache = CertificationCache(F),
) = certify(F, it, ComplexF64[], alg; executor, show_progress, cache)

# `Certification` would hold every certificate at once; an explicit error beats a
# `MethodError` or silently collecting the iterator.
eager_alg_error() = throw(
    ArgumentError(
        "certifying a `ResultIterator` takes an `IteratorCertification`, not a " *
            "`Certification`. Pass `IteratorCertification(certification)`, or " *
            "`certify(F, collect(ri), ...)` to certify eagerly and hold every " *
            "certificate.",
    ),
)

# `cache` is accepted so that supplying it reaches the message rather than a
# `MethodError`. Its default throws that message too, so no cache is built.
certify(
    ::System, ::IteratorLike, ::AbstractVector, ::Certification;
    executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(), show_progress::Bool = true,
    cache::CertificationCache = eager_alg_error(),
) = eager_alg_error()

certify(
    ::System, ::IteratorLike, ::Certification;
    executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(), show_progress::Bool = true,
    cache::CertificationCache = eager_alg_error(),
) = eager_alg_error()
