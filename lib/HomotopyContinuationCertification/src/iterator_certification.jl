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
    IteratorCertification(; max_precision, refine, extended_certificate,
                          leaf_size_bound, coordinate, boundaries, ε, max_depth,
                          certify_oversized_leaves)

Options for [`certify`](@ref) of a `ResultIterator`, which certifies without
holding every certificate at once.

## Options

`max_precision = 256`, `refine = true` and `extended_certificate = false` certify
each solution as [`Certification`](@ref) does. The other options describe the
partition of the real line the solutions are filed into.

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
struct IteratorCertification{C <: AbstractSolutionCertificate}
    max_precision::Int
    refine::Bool
    leaf_size_bound::Int
    coordinate::Int
    boundaries::Vector{Float64}
    ε::Float64
    max_depth::Int
    certify_oversized_leaves::Bool
end

Base.@constprop :aggressive function IteratorCertification(;
        max_precision::Int = 256,
        refine::Bool = true,
        extended_certificate::Bool = false,
        leaf_size_bound::Int = 50_000,
        coordinate::Int = 1,
        boundaries::AbstractVector{<:Real} = -100:0.1:100,
        ε::Real = 1.0e-4,
        max_depth::Int = 500,
        certify_oversized_leaves::Bool = false,
    )
    check_max_precision(max_precision)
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
    return extended_certificate ?
        IteratorCertification{ExtendedSolutionCertificate}(
            max_precision, refine, leaf_size_bound, coordinate, cuts, ε, max_depth,
            certify_oversized_leaves,
        ) :
        IteratorCertification{SolutionCertificate}(
            max_precision, refine, leaf_size_bound, coordinate, cuts, ε, max_depth,
            certify_oversized_leaves,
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

"""
    IteratorCertificationResult

The result of [`certify`](@ref) for a `ResultIterator`. It answers what a
[`CertificationResult`](@ref) does, with the paths of the iterator, numbered by
their position in it, as the candidates: [`certificates`](@ref), [`clusters`](@ref),
[`solutions`](@ref), [`real_solutions`](@ref), [`nsolutions`](@ref) and
[`statistics`](@ref). [`bsp`](@ref) returns the partition the solutions were filed
into. Only the certificate of each distinct solution is kept, never one per path.
"""
struct IteratorCertificationResult{C <: AbstractSolutionCertificate}
    # Leaf counts are read off `bsp` rather than stored, so they cannot drift.
    bsp::BSPPartition
    options::IteratorCertification{C}
    nstart_solutions::Int
    stats::IteratorCertificationStats
    # One per distinct solution, aligned with `clusters`, sorted by representative.
    certificates::Vector{C}
    clusters::Vector{Vector{Int}}
end

"""
    bsp(R::IteratorCertificationResult)

Return the [`BSPPartition`](@ref) of the real line the solutions were filed into.
"""
bsp(R::IteratorCertificationResult)::BSPPartition = R.bsp

nsolutions(R::IteratorCertificationResult; only_real::Bool = false)::Int =
    only_real ? count(is_real, R.certificates) : length(R.certificates)

solutions(
    R::IteratorCertificationResult; only_real::Bool = false,
)::Vector{Vector{ComplexF64}} = solution.(certificates(R; only_real))

certificates(R::IteratorCertificationResult{C}; only_real::Bool = false) where {C} =
    C[c for c in R.certificates if !only_real || is_real(c)]

clusters(R::IteratorCertificationResult)::Vector{Vector{Int}} = map(copy, R.clusters)

Base.show(io::IO, R::IteratorCertificationResult) = print(
    io, "IteratorCertificationResult with ", nsolutions(R),
    " distinct certified solutions",
)

function Base.show(io::IO, ::MIME"text/plain", R::IteratorCertificationResult)
    println(io, "IteratorCertificationResult")
    println(io, "===========================")
    show_counts(io, R)
    println(io)
    s = statistics(R)
    println(io, "• ", s.tracked, " paths tracked over all passes")
    println(io, "• max leaf size: ", s.max_leaf_size)
    println(io, "• ", s.leaves, " leaves")
    if s.oversized_leaves > 0
        println(
            io, "• ", s.oversized_leaves, " oversized leaves remain (",
            s.unsplittable_leaves, " unsplittable in this coordinate)",
        )
    end
    return
end

payload_index(entry::BSPLeafEntry)::Int = entry.index
payload_index(cert::AbstractSolutionCertificate)::Int = certificate_index(cert)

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
    options::IteratorCertification{CertT}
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
    certificates::Vector{CertT}
    clusters::Vector{Vector{Int}}
    # How many passes the refinement needs is not known in advance, so the meter
    # counts paths tracked rather than a fraction of a known total.
    meter::M
end

mutable struct PassWorkerState{P}
    const cache::CertificationCache
    const payloads::Vector{P}
    const arf_a::Arblib.Arf
    const arf_b::Arblib.Arf
    const arb_tmp::Arblib.Arb
    ntracked::Int
    ncandidates::Int
    certified::Int
end

# The certificate is dropped as soon as `keep` returns, so a pass that keeps only an
# enclosure holds nothing else per path.
function certified_pass(
        keep::K,
        ::Type{Payload},
        ri::ResultIterator,
        ctx::IteratorCertificationContext{S, Pred, CertT},
    ) where {K, Payload, S, Pred, CertT}
    lk = ReentrantLock()
    caches = cache_pool(ctx.caches)
    alg = ctx.options
    stats = ctx.stats
    # Only the assignment pass certifies every solution once, so it is the one whose
    # certified counts mean anything; later passes recertify inside one leaf.
    counting = stats.phase === IteratorCertificationPhase.assignment
    has_progress = !(ctx.meter isa NoProgress)
    worker_states = PassWorkerState{Payload}[]

    foreach_path(
        () -> begin
            st = PassWorkerState{Payload}(
                take!(caches), Payload[],
                Arblib.Arf(; prec = 53), Arblib.Arf(; prec = 53),
                Arblib.Arb(; prec = 53),
                0, 0, 0,
            )
            Base.@lock lk push!(worker_states, st)
            st
        end,
        ri,
    ) do st, k, path_result
        st.ntracked += 1
        if ctx.predicate(path_result)::Bool && is_success(path_result)
            cert = certify_solution(
                ctx.system, solution(path_result), ctx.cert_params, st.cache, k,
                ctx.is_real_system, CertT, alg.max_precision, alg.refine, 53,
            )
            certified = cert.certified
            certified && push!(st.payloads, keep(k, cert, st.arf_a, st.arf_b, st.arb_tmp))
            if counting
                st.ncandidates += 1
                certified && (st.certified += 1)
            end
        end
        if has_progress && st.ntracked >= 64
            Base.@lock lk begin
                stats.ntracked += st.ntracked
                stats.ncandidates += st.ncandidates
                stats.certified += st.certified
                st.ntracked = 0
                st.ncandidates = 0
                st.certified = 0
                draw_progress!(ctx, true)
            end
        end
        return nothing
    end
    close(caches)

    total_payloads = sum(st -> length(st.payloads), worker_states; init = 0)
    payloads = Vector{Payload}(undef, total_payloads)
    offset = 0
    for st in worker_states
        stats.ntracked += st.ntracked
        stats.ncandidates += st.ncandidates
        stats.certified += st.certified
        n_st = length(st.payloads)
        if n_st > 0
            copyto!(payloads, offset + 1, st.payloads, 1, n_st)
            offset += n_st
        end
    end
    has_progress && draw_progress!(ctx, true)

    # Tasks finish out of order; per-leaf dedup picks a representative that decides the
    # real/complex counts, so payloads are restored to iterator order.
    sort!(payloads; by = payload_index)
    return payloads
end

# Per-path calls run inside the pass's lock, so the allocating `showvalues` tuple is
# built only when a redraw is due.
draw_progress!(ctx::IteratorCertificationContext, throttled::Bool = false)::Nothing =
    draw_progress!(ctx.meter, ctx.stats, length(ctx.certificates), throttled)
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
    return finish_progress!(ctx.meter, ctx.stats, length(ctx.certificates))
end
finish_progress!(::NoProgress, ::IteratorCertificationStats, ::Int)::Nothing = nothing
function finish_progress!(
        meter::ProgressMeter.ProgressUnknown, stats::IteratorCertificationStats,
        nsolutions::Int,
    )::Nothing
    ProgressMeter.finish!(meter; showvalues = iterator_showvalues(stats, nsolutions))
    return nothing
end

function project(
        cert::AbstractSolutionCertificate, coordinate::Int,
        a::Arblib.Arf = Arblib.Arf(; prec = 53),
        b::Arblib.Arf = Arblib.Arf(; prec = 53),
        tmp::Arblib.Arb = Arblib.Arb(; prec = 53),
    )
    if cert isa SolutionCertificate && !isempty(cert.I_f64)
        x = real(cert.I_f64[coordinate])
        Arblib.midref(tmp)[] = mid(x)
        Arblib.radref(tmp)[] = rad(x)
        Arblib.get_interval!(a, b, tmp; prec = 53)
        return Arblib.get_d(a, RoundDown), Arblib.get_d(b, RoundUp)
    end
    I = enclosure(cert)::AcbMatrix
    re = real(acb_to_icomplex(Arblib.ref(I, coordinate, 1), a, b))
    return re.lo, re.hi
end

function entry_pass(
        ri::ResultIterator, ctx::IteratorCertificationContext,
    )
    coordinate = ctx.options.coordinate
    return certified_pass(
        (k, cert, a, b, tmp) -> BSPLeafEntry(k, project(cert, coordinate, a, b, tmp)...),
        BSPLeafEntry, ri, ctx,
    )
end

certificate_pass(
    ri::ResultIterator,
    ctx::IteratorCertificationContext{S, Pred, CertT},
) where {S, Pred, CertT} =
    certified_pass((_, cert, _, _, _) -> cert, CertT, ri, ctx)

# Half-open on the right, the way `ensure_leaf!` files an enclosure.
inside(entry::BSPLeafEntry, lo::Float64, hi::Float64)::Bool =
    lo <= entry.lo && entry.hi < hi

# Entries are pre-sorted by `entry.hi`, so candidates are the gaps after each enclosure;
# one is admissible exactly when no later enclosure starts at or before it.
function best_split_sorted(
        entries::Vector{BSPLeafEntry}, lo::Float64, hi::Float64, ε::Float64,
    )::Tuple{Bool, Float64}
    n = length(entries)
    n > 1 || return (false, lo)
    lower_bound_after = Vector{Float64}(undef, n + 1)
    lower_bound_after[n + 1] = Inf
    @inbounds for k in n:-1:1
        lower_bound_after[k] = min(lower_bound_after[k + 1], entries[k].lo)
    end

    best = lo
    imbalance = typemax(Int)
    @inbounds for k in 1:(n - 1)
        # An `ε` below half an ulp of `hi` rounds back onto it; the cut must lie
        # strictly above the enclosure.
        ek_hi = entries[k].hi
        cut = max(ek_hi + ε, nextfloat(ek_hi))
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
# side, so solutions in different children cannot coincide. Preserves `entry.hi` order.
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

struct TerminalLeaf
    lo::Float64
    hi::Float64
    entries::Vector{BSPLeafEntry}
    unsplittable::Bool
end

# Depth-first split into terminal leaves without O(L^2) `insert!` shifts on `BSPPartition`.
function split_into_terminal_leaves!(
        out::Vector{TerminalLeaf},
        entries::Vector{BSPLeafEntry},
        lo::Float64,
        hi::Float64,
        depth::Int,
        options::IteratorCertification,
        stats::IteratorCertificationStats,
    )::Nothing
    if length(entries) > options.leaf_size_bound && depth < options.max_depth
        found, cut = best_split_sorted(entries, lo, hi, options.ε)
        if found
            left_entries, right_entries = partition_entries(entries, cut)
            stats.splits += 1
            split_into_terminal_leaves!(out, left_entries, lo, cut, depth + 1, options, stats)
            split_into_terminal_leaves!(out, right_entries, cut, hi, depth + 1, options, stats)
            return nothing
        end
        push!(out, TerminalLeaf(lo, hi, entries, true))
        return nothing
    end
    push!(out, TerminalLeaf(lo, hi, entries, false))
    return nothing
end

struct BatchEntryRef
    orig_index::Int
    leaf_pos::Int
end

# Certify a batch of terminal leaves whose combined size fits within `leaf_size_bound`
# in a single `foreach_path` replay, deduplicating each leaf independently.
function certify_leaf_batch!(
        ri::ResultIterator,
        leaves::Vector{TerminalLeaf},
        batch_indices::Vector{Int},
        ctx::IteratorCertificationContext{S, Pred, CertT},
    )::Nothing where {S, Pred, CertT}
    total_expected = 0
    for li in batch_indices
        total_expected += length(leaves[li].entries)
    end
    refs = Vector{BatchEntryRef}(undef, total_expected)
    mask = falses(npaths(ri))
    selected = ctx.selected
    pos = 0
    @inbounds for (bpos, li) in enumerate(batch_indices)
        for entry in leaves[li].entries
            pos += 1
            refs[pos] = BatchEntryRef(entry.index, bpos)
            mask[selected[entry.index]] = true
        end
    end
    sort!(refs; by = r -> r.orig_index)

    batch_iter = restrict(ri, mask)
    certs = certificate_pass(batch_iter, ctx)
    length(certs) == total_expected || error(
        "Re-tracking a leaf certified $(length(certs)) of $total_expected enclosures.",
    )

    n_batch = length(batch_indices)
    leaf_certs = [CertT[] for _ in 1:n_batch]
    @inbounds for leaf_cert in certs
        ref = refs[certificate_index(leaf_cert)]
        push!(leaf_certs[ref.leaf_pos], with_index(leaf_cert, ref.orig_index))
    end

    cache = ctx.caches[1]
    max_precision = ctx.options.max_precision
    refine = ctx.options.refine
    coord = ctx.options.coordinate
    arf_a = Arblib.Arf(; prec = 53)
    arf_b = Arblib.Arf(; prec = 53)
    for (bpos, li) in enumerate(batch_indices)
        leaf = leaves[li]
        lo, hi = leaf.lo, leaf.hi
        distinct = DistinctSolutionCertificates{CertT}(ctx.reference_point)
        cluster_of_representative = Dict{Int, Int}()
        for cert₀ in leaf_certs[bpos]
            entry = BSPLeafEntry(0, project(cert₀, coord, arf_a, arf_b)...)
            inside(entry, lo, hi) || error(
                "Re-tracking a leaf enclosed a solution in ($(entry.lo), $(entry.hi)), " *
                    "which reaches outside the leaf ($lo, $hi) it was filed into.",
            )
            code, representative, cert = add_refining!(
                c -> add_certificate!(distinct, c),
                (c, prec) -> certify_solution(
                    ctx.system, solution_candidate(c), ctx.cert_params, cache,
                    certificate_index(c), ctx.is_real_system, CertT,
                    max_precision, refine, prec,
                ),
                cert₀, max_precision,
            )
            if code == AddSolutionCode.NEW
                push!(ctx.certificates, cert)
                push!(ctx.clusters, [certificate_index(cert)])
                cluster_of_representative[certificate_index(cert)] = length(ctx.clusters)
            elseif code == AddSolutionCode.DUPLICATE
                cluster = cluster_of_representative[certificate_index(representative)]
                push!(ctx.clusters[cluster], certificate_index(cert))
                ctx.stats.duplicates += 1
            else
                ctx.stats.certified -= 1
            end
        end
        ctx.stats.processed_leaves += 1
    end
    draw_progress!(ctx)
    return nothing
end

# Entry lists are keyed by their leaf's lower cut, which survives a merge where an
# index would not.
function assign_initial_leaves!(
        bsp::BSPPartition, ri::ResultIterator,
        ctx::IteratorCertificationContext,
    )
    entries = entry_pass(ri, ctx)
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
        alg::IteratorCertification{CertT},
        meter::Union{ProgressMeter.ProgressUnknown, NoProgress},
    )::IteratorCertificationResult{CertT} where {Pred, CertT <: AbstractSolutionCertificate}
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    check_cache(cache, F)
    alg.coordinate <= n || throw(
        ArgumentError(
            "`coordinate` must be at most the number of variables ($n), got " *
                "$(alg.coordinate).",
        ),
    )

    # Only as many caches as tasks will run: `replay_ntasks` may drop to one, and a
    # `CertificationCache` is too costly to build per idle task.
    selected = findall(selection(ri))
    ntasks = min(replay_ntasks(ri), max(length(selected), 1))
    ctx = IteratorCertificationContext(
        F, cert_params, cert_params.is_real_problem, predicate, alg,
        default_reference_point(n),
        cache_set(F, cache, ntasks), selected,
        IteratorCertificationStats(), CertT[], Vector{Int}[], meter,
    )
    stats = ctx.stats

    bsp = build_partition(alg.boundaries)
    start_length = npaths(ri)
    by_leaf = assign_initial_leaves!(bsp, ri, ctx)
    stats.phase = IteratorCertificationPhase.refinement
    draw_progress!(ctx)

    # Split all oversized initial leaves once in O(M log M) total and rebuild `bsp` in O(L).
    no_entries = BSPLeafEntry[]
    terminal_leaves = TerminalLeaf[]
    sizehint!(terminal_leaves, leaf_count(bsp))
    for i in 1:leaf_count(bsp)
        lo, hi = leaf_lo(bsp, i), leaf_hi(bsp, i)
        entries = get(by_leaf, lo, no_entries)
        if isempty(entries)
            push!(terminal_leaves, TerminalLeaf(lo, hi, no_entries, false))
        else
            if length(entries) > alg.leaf_size_bound && alg.max_depth > 0
                sort!(entries; by = entry -> entry.hi)
            end
            split_into_terminal_leaves!(terminal_leaves, entries, lo, hi, 0, alg, stats)
        end
    end

    nleaves = length(terminal_leaves)
    final_cuts = Vector{Float64}(undef, nleaves + 1)
    final_counts = Vector{Int}(undef, nleaves)
    final_unsplittable = BitVector(undef, nleaves)
    @inbounds for i in 1:nleaves
        leaf = terminal_leaves[i]
        final_cuts[i] = leaf.lo
        final_counts[i] = length(leaf.entries)
        final_unsplittable[i] = leaf.unsplittable
    end
    final_cuts[nleaves + 1] = terminal_leaves[nleaves].hi
    bsp = BSPPartition(final_cuts, final_counts, final_unsplittable)
    stats.leaves = nleaves
    draw_progress!(ctx)

    # Pack consecutive small non-empty leaves up to `leaf_size_bound` into batched replays.
    batch = Int[]
    batch_size = 0
    for i in 1:nleaves
        leaf = terminal_leaves[i]
        n_entries = length(leaf.entries)
        if n_entries == 0 || (n_entries > alg.leaf_size_bound && !alg.certify_oversized_leaves)
            stats.processed_leaves += 1
            continue
        end
        if !isempty(batch) && batch_size + n_entries > alg.leaf_size_bound
            certify_leaf_batch!(ri, terminal_leaves, batch, ctx)
            empty!(batch)
            batch_size = 0
        end
        push!(batch, i)
        batch_size += n_entries
        if batch_size >= alg.leaf_size_bound
            certify_leaf_batch!(ri, terminal_leaves, batch, ctx)
            empty!(batch)
            batch_size = 0
        end
    end
    if !isempty(batch)
        certify_leaf_batch!(ri, terminal_leaves, batch, ctx)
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
    order = sortperm(ctx.clusters; by = first)
    return IteratorCertificationResult(
        bsp, alg, start_length, stats, ctx.certificates[order], ctx.clusters[order],
    )
end

# A lazy filter is carried as a predicate rather than materialized, so `certify` still
# sees every path exactly once per pass. A filter replaces the nonsingular default.
iterator_and_predicate(ri::ResultIterator) = (ri, !is_singular)
iterator_and_predicate(it::Iterators.Filter) = filtered_iterator_and_predicate(it)

filtered_iterator_and_predicate(ri::ResultIterator) = (ri, Returns(true))
function filtered_iterator_and_predicate(it::Iterators.Filter)
    inner, predicate = filtered_iterator_and_predicate(it.itr)
    return inner, x -> predicate(x) && it.flt(x)::Bool
end
filtered_iterator_and_predicate(it) = iterator_and_predicate(it)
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
    certify(F, ri::ResultIterator, [p], alg = IteratorCertification(); show_progress, cache)

Certify the solutions a `ResultIterator` tracks without ever holding every
certificate at once, and return an [`IteratorCertificationResult`](@ref).

The certified solutions are filed into a partition of one coordinate's real line
by their enclosure, refined until each part holds at most `leaf_size_bound` of
them, and certified one part at a time; two solutions in different parts are
separated in that coordinate, so neither has to be compared against the other.
See [`IteratorCertification`](@ref) for the options, and note that the iterator is
tracked several times over: once to place the solutions, and again per part, each
time on the executor `ri` was built with. Certificates hold Arb data, which does
not cross processes, so an iterator built with a `DistributedExecutor` is an
`ArgumentError`.

The nonsingular endpoints are certified, those with `is_success` and not
`is_singular`, as `certify(F, result)` takes the nonsingular solutions of a
`Result`; `certify(F, path_results)` certifies every endpoint given. A lazily
filtered iterator (`Iterators.filter(f, ri)`) is accepted, and its predicate
replaces the default: it certifies the successful endpoints passing `f`, so
`Iterators.filter(is_singular, ri)` certifies the singular ones.

The counts returned are of certified enclosures, not of paths: `p` is enclosed
and what is certified is `F` at that enclosure, exactly as for the other `certify`
methods. The `show_progress` and `cache` keywords are as there.
"""
function certify(
        F::System,
        it::IteratorLike,
        p::AbstractVector,
        alg::IteratorCertification = IteratorCertification();
        show_progress::Bool = true,
        cache::CertificationCache = CertificationCache(F),
    )::IteratorCertificationResult
    check_cache(cache, F)
    ri, predicate = iterator_and_predicate(it)
    cert_params = certification_parameters(F, p; prec = alg.max_precision)
    # The progress branch is taken once, so each call compiles against one
    # concrete progress type instead of a union.
    return if show_progress
        certify_iterator(
            ri, F, predicate, cert_params, cache, alg,
            make_progress(; desc = "Certifying iterator... ", dt = PROGRESS_DT, spinner = true),
        )
    else
        certify_iterator(ri, F, predicate, cert_params, cache, alg, NoProgress())
    end
end

certify(
    F::System, it::IteratorLike, alg::IteratorCertification = IteratorCertification();
    show_progress::Bool = true,
    cache::CertificationCache = CertificationCache(F),
) = certify(F, it, ComplexF64[], alg; show_progress, cache)

# `Certification` would hold every certificate at once; an explicit error beats a
# `MethodError` or silently collecting the iterator.
eager_alg_error() = throw(
    ArgumentError(
        "certifying a `ResultIterator` takes an `IteratorCertification`, not a " *
            "`Certification`. Pass `IteratorCertification(; max_precision, refine)`, or " *
            "`certify(F, collect(ri), ...)` to certify eagerly and hold every " *
            "certificate.",
    ),
)

# `cache` is accepted so that supplying it reaches the message rather than a
# `MethodError`. Its default throws that message too, so no cache is built.
certify(
    ::System, ::IteratorLike, ::AbstractVector, ::Certification;
    show_progress::Bool = true, cache::CertificationCache = eager_alg_error(),
) = eager_alg_error()

certify(
    ::System, ::IteratorLike, ::Certification;
    show_progress::Bool = true, cache::CertificationCache = eager_alg_error(),
) = eager_alg_error()
