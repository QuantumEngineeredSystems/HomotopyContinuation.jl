"""
    DigestProjection(n::Int, seed::UInt32 = 0x51a7c29f)

Deterministic pair of unit-norm random complex projection vectors `u1`, `u2` of length
`n` for Cauchy-Schwarz sort-and-sweep endpoint collision auditing via
[`CompactDigest32`](@ref) and [`CompactDigest64`](@ref).
"""
struct DigestProjection
    u1::Vector{ComplexF64}
    u2::Vector{ComplexF64}
end

function DigestProjection(n::Int, seed::UInt32 = 0x51a7c29f)::DigestProjection
    n >= 0 || throw(ArgumentError("dimension n must be non-negative, got $n."))
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x9e3779b97f4a7c15)
    u1 = Vector{ComplexF64}(undef, n)
    u2 = Vector{ComplexF64}(undef, n)
    s1 = 0.0
    s2 = 0.0
    @inbounds for i in 1:n
        z1 = ComplexF64(randn(rng), randn(rng))
        z2 = ComplexF64(randn(rng), randn(rng))
        u1[i] = z1
        u2[i] = z2
        s1 += abs2(z1)
        s2 += abs2(z2)
    end
    inv1 = s1 > 0.0 ? inv(sqrt(s1)) : 1.0
    inv2 = s2 > 0.0 ? inv(sqrt(s2)) : 1.0
    @inbounds for i in 1:n
        u1[i] *= inv1
        u2[i] *= inv2
    end
    return DigestProjection(u1, u2)
end

"""
    CompactDigest32

16-byte endpoint digest storing the raw IEEE `Float64` real part and `Float32`
imaginary part of a unit-norm complex projection `u1ᴴ x` together with `path_id::UInt32`.
Suitable when total path count is below `2^32`.
"""
struct CompactDigest32
    p1_re::Float64
    p1_im::Float32
    path_id::UInt32
end

"""
    CompactDigest64

24-byte endpoint digest storing `u1ᴴ x` (`Float64` real, `Float32` imag), `Re(u2ᴴ x)`
(`Float32`), and `path_id::Int64`. Suitable for arbitrary 64-bit path counts.
"""
struct CompactDigest64
    p1_re::Float64
    p1_im::Float32
    p2_re::Float32
    path_id::Int64
end

"""
    digest_point(::Type{CompactDigest32}, proj::DigestProjection, x, path_id::Int) -> CompactDigest32
    digest_point(::Type{CompactDigest64}, proj::DigestProjection, x, path_id::Int) -> CompactDigest64

Compute a compact collision-audit digest for complex endpoint `x` at `path_id`.
"""
function digest_point(
        ::Type{CompactDigest32},
        proj::DigestProjection,
        x::AbstractVector{ComplexF64},
        path_id::Int,
    )::CompactDigest32
    u1 = proj.u1
    s1 = zero(ComplexF64)
    @inbounds for i in eachindex(u1, x)
        s1 += conj(u1[i]) * x[i]
    end
    return CompactDigest32(real(s1), Float32(imag(s1)), UInt32(path_id))
end

function digest_point(
        ::Type{CompactDigest64},
        proj::DigestProjection,
        x::AbstractVector{ComplexF64},
        path_id::Int,
    )::CompactDigest64
    u1 = proj.u1
    u2 = proj.u2
    s1 = zero(ComplexF64)
    s2 = zero(ComplexF64)
    @inbounds for i in eachindex(u1, u2, x)
        xi = x[i]
        s1 += conj(u1[i]) * xi
        s2 += conj(u2[i]) * xi
    end
    return CompactDigest64(real(s1), Float32(imag(s1)), Float32(real(s2)), Int64(path_id))
end

@inline digest_path_id(d::CompactDigest32)::Int = Int(d.path_id)
@inline digest_path_id(d::CompactDigest64)::Int = Int(d.path_id)

@inline function digests_close(
        a::CompactDigest32, b::CompactDigest32, tol::Float64,
    )::Bool
    ulp_im = Float64(max(eps(a.p1_im), eps(b.p1_im)))
    return abs(Float64(a.p1_im) - Float64(b.p1_im)) <= tol + ulp_im
end

@inline function digests_close(
        a::CompactDigest64, b::CompactDigest64, tol::Float64,
    )::Bool
    ulp_im = Float64(max(eps(a.p1_im), eps(b.p1_im)))
    ulp_p2 = Float64(max(eps(a.p2_re), eps(b.p2_re)))
    return abs(Float64(a.p1_im) - Float64(b.p1_im)) <= tol + ulp_im &&
        abs(Float64(a.p2_re) - Float64(b.p2_re)) <= tol + ulp_p2
end

@inline function _digest_max_future_dx(
        tol_w::Float64, p1_im::Float32, rtol::Float64,
    )::Float64
    # Any future digest C with C.p1_re >= w.p1_re that satisfies both
    # C.p1_re - w.p1_re <= tol(w, C) and |C.p1_im - w.p1_im| <= tol(w, C) + ulp_im
    # obeys |C| <= |w| + sqrt(2)*tol(w, C) + 2*ulp_im, hence
    # tol(w, C) <= (tol_w + 2*rtol*ulp_im) / (1 - sqrt(2)*rtol).
    denom = 1.0 - sqrt(2.0) * rtol
    return nextfloat((tol_w + 2.0 * rtol * Float64(eps(p1_im))) / denom)
end

function _check_digest_tols(rtol::Float64, atol::Float64)::Nothing
    (0.0 <= rtol && rtol < 0.5) ||
        throw(ArgumentError("`rtol` must satisfy 0 <= rtol < 0.5, got $rtol"))
    atol >= 0.0 ||
        throw(ArgumentError("`atol` must be nonnegative, got $atol"))
    return nothing
end

function _find_digest_collisions_impl!(
        digests::Vector{D},
        rtol::Float64,
        atol::Float64,
    )::Vector{Tuple{Int, Int}} where {D}
    _check_digest_tols(rtol, atol)
    pairs = Tuple{Int, Int}[]
    n = length(digests)
    n <= 1 && return pairs
    sort!(digests; by = d -> d.p1_re)
    @inbounds for i in 1:(n - 1)
        di = digests[i]
        scale_i = max(1.0, hypot(di.p1_re, Float64(di.p1_im)))
        tol_i = max(atol, rtol * scale_i)
        max_dx_i = _digest_max_future_dx(tol_i, di.p1_im, rtol)
        j = i + 1
        while j <= n
            dj = digests[j]
            diff_re = dj.p1_re - di.p1_re
            diff_re > max_dx_i && break
            scale_j = max(1.0, hypot(dj.p1_re, Float64(dj.p1_im)))
            tol = max(tol_i, rtol * scale_j)
            if diff_re <= tol && digests_close(di, dj, tol)
                a = digest_path_id(di)
                b = digest_path_id(dj)
                push!(pairs, a < b ? (a, b) : (b, a))
            end
            j += 1
        end
    end
    return pairs
end

"""
    find_digest_collisions!(digests::Vector{D}; rtol = 1e-5, atol = 1e-5) -> Vector{Tuple{Int, Int}}

Sort `digests` in place by `p1_re` and sweep all pairs within
`tol = max(atol, rtol * max(1.0, hypot(p1_re, p1_im)))`. By Cauchy-Schwarz, any two
endpoints with `‖x₁ - x₂‖₂ ≤ tol` satisfy `|p1_re(x₁) - p1_re(x₂)| ≤ tol`, giving
zero quantization-boundary false negatives.
"""
function find_digest_collisions!(
        digests::Vector{CompactDigest32};
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-5,
    )::Vector{Tuple{Int, Int}}
    return _find_digest_collisions_impl!(digests, rtol, atol)
end

function find_digest_collisions!(
        digests::Vector{CompactDigest64};
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-5,
    )::Vector{Tuple{Int, Int}}
    return _find_digest_collisions_impl!(digests, rtol, atol)
end

"""
    merge_digests(shards::Vector{Vector{D}}) -> Vector{D}

Concatenate sorted or unsorted digest vectors from distributed shards into one vector
ready for [`find_digest_collisions!`](@ref).
"""
function merge_digests(
        shards::Vector{Vector{D}},
    )::Vector{D} where {D <: Union{CompactDigest32, CompactDigest64}}
    total = 0
    for s in shards
        total += length(s)
    end
    out = Vector{D}(undef, total)
    pos = 1
    @inbounds for s in shards
        m = length(s)
        if m > 0
            copyto!(out, pos, s, 1, m)
            pos += m
        end
    end
    return out
end

function _heap_sift_down!(
        heap_sid::Vector{Int},
        heap_pos::Vector{Int},
        heap_key::Vector{Float64},
        n::Int,
        i::Int,
    )::Nothing
    @inbounds while true
        l = 2 * i
        r = l + 1
        smallest = i
        if l <= n && isless(heap_key[l], heap_key[smallest])
            smallest = l
        end
        if r <= n && isless(heap_key[r], heap_key[smallest])
            smallest = r
        end
        smallest == i && break
        heap_sid[i], heap_sid[smallest] = heap_sid[smallest], heap_sid[i]
        heap_pos[i], heap_pos[smallest] = heap_pos[smallest], heap_pos[i]
        heap_key[i], heap_key[smallest] = heap_key[smallest], heap_key[i]
        i = smallest
    end
    return nothing
end

function _merge_shards_impl(
        sorted_shards::Vector{Vector{D}},
        rtol::Float64,
        atol::Float64,
    )::Vector{Tuple{Int, Int}} where {D}
    _check_digest_tols(rtol, atol)
    pairs = Tuple{Int, Int}[]
    heap_sid = Int[]
    heap_pos = Int[]
    heap_key = Float64[]
    for (sid, sh) in enumerate(sorted_shards)
        isempty(sh) && continue
        push!(heap_sid, sid)
        push!(heap_pos, 1)
        push!(heap_key, sh[1].p1_re)
    end
    hsize = length(heap_sid)
    hsize == 0 && return pairs
    for i in (hsize ÷ 2):-1:1
        _heap_sift_down!(heap_sid, heap_pos, heap_key, hsize, i)
    end

    # Sliding window of recent digests whose p1_re could still collide with future entries
    win = D[]
    win_tol = Float64[]
    win_max_dx = Float64[]
    win_head = 1
    @inbounds while hsize > 0
        sid = heap_sid[1]
        pos = heap_pos[1]
        cur = sorted_shards[sid][pos]
        sh = sorted_shards[sid]
        if pos < length(sh)
            heap_pos[1] = pos + 1
            heap_key[1] = sh[pos + 1].p1_re
            _heap_sift_down!(heap_sid, heap_pos, heap_key, hsize, 1)
        else
            heap_sid[1] = heap_sid[hsize]
            heap_pos[1] = heap_pos[hsize]
            heap_key[1] = heap_key[hsize]
            hsize -= 1
            hsize > 0 && _heap_sift_down!(heap_sid, heap_pos, heap_key, hsize, 1)
        end

        scale = max(1.0, hypot(cur.p1_re, Float64(cur.p1_im)))
        tol_cur = max(atol, rtol * scale)
        max_dx_cur = _digest_max_future_dx(tol_cur, cur.p1_im, rtol)
        # Drop window entries strictly too far left to collide with cur or any later entry
        while win_head <= length(win) && (cur.p1_re - win[win_head].p1_re) > win_max_dx[win_head]
            win_head += 1
        end
        # Check cur against all remaining entries in window
        for k in win_head:length(win)
            w = win[k]
            t = max(tol_cur, win_tol[k])
            if (cur.p1_re - w.p1_re) <= t && digests_close(w, cur, t)
                a = digest_path_id(w)
                b = digest_path_id(cur)
                push!(pairs, a < b ? (a, b) : (b, a))
            end
        end
        push!(win, cur)
        push!(win_tol, tol_cur)
        push!(win_max_dx, max_dx_cur)
        if win_head > 1024 && 2 * win_head > length(win)
            deleteat!(win, 1:(win_head - 1))
            deleteat!(win_tol, 1:(win_head - 1))
            deleteat!(win_max_dx, 1:(win_head - 1))
            win_head = 1
        end
    end
    return pairs
end

"""
    merge_shards(sorted_shards::Vector{Vector{D}}; rtol = 1e-5, atol = 1e-5) -> Vector{Tuple{Int, Int}}

Stream-merge `k` individually sorted digest shards (each sorted by `p1_re`, e.g., after
[`find_digest_collisions!`](@ref)) using an `O(k)` binary min-heap and a sliding window,
returning all colliding `(path_id_a, path_id_b)` pairs across shards without concatenating
the shards in memory.
"""
function merge_shards(
        sorted_shards::Vector{Vector{CompactDigest32}};
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-5,
    )::Vector{Tuple{Int, Int}}
    return _merge_shards_impl(sorted_shards, rtol, atol)
end

function merge_shards(
        sorted_shards::Vector{Vector{CompactDigest64}};
        rtol::Float64 = 1.0e-5,
        atol::Float64 = 1.0e-5,
    )::Vector{Tuple{Int, Int}}
    return _merge_shards_impl(sorted_shards, rtol, atol)
end

function path_result_at_extended(cache::SolveCache, i::Int)::PathResult
    plan = cache.plan
    plan.route isa HomotopyRoute || return path_result_at(cache, i)
    return @lock cache.workers.lock begin
        grow!(cache.workers, plan, 1)
        eg = cache.workers.states[1]
        x₀ = plan.starts[i]
        t₁ = ComplexF64(1.0)
        t₀ = ComplexF64(0.0)
        use_ext = eg.tracker.options.extended_precision &&
            extended_supported(eg.tracker.homotopy, length(x₀))
        try
            if iszero(eg.options.endgame_start)
                code = init!(eg.tracker, x₀, t₁, t₀, NaN, NaN, true, Inf, false)
                if code == TrackerCode.TRACKING
                    eg.tracker.state.keep_extended_prec = true
                    if use_ext
                        eg.tracker.corrector.full_extended_precision = true
                    end
                    while eg.tracker.state.code == TrackerCode.TRACKING
                        step!(eg.tracker)
                    end
                end
                finish_regular_endpoint!(eg, t₀)
            else
                code = init!(eg, x₀, t₁, t₀, NaN, NaN, true, Inf, false)
                if code == EndgameCode.TRACKING
                    eg.tracker.state.keep_extended_prec = true
                    if use_ext
                        eg.tracker.corrector.full_extended_precision = true
                    end
                    while eg.state.code == EndgameCode.TRACKING
                        step!(eg)
                    end
                end
            end
            with_projective_groups(
                PathResult(eg; path_number = i, start_solution = copy(x₀)),
                plan.projective_groups,
            )
        finally
            eg.tracker.state.keep_extended_prec = false
            eg.tracker.corrector.full_extended_precision = false
        end
    end
end

"""
    verify_collisions!(ri::ResultIterator, pairs::Vector{Tuple{Int, Int}};
                       tol = 1e-6) -> NamedTuple

Retrack the start indices appearing in `pairs` in forced extended precision (`ComplexDF64`)
using `ri` and classify each pair as a confirmed collision
(`‖x_a - x_b‖₂ ≤ tol * max(1, ‖x_a‖₂, ‖x_b‖₂)`) or a false positive from the 1D projection.
Returns `(confirmed, false_positives, failed, retracked)`.
"""
function verify_collisions!(
        ri::ResultIterator,
        pairs::Vector{Tuple{Int, Int}};
        tol::Float64 = 1.0e-6,
    )
    confirmed = Tuple{Int, Int}[]
    false_positives = Tuple{Int, Int}[]
    failed = Int[]
    retracked = Dict{Int, PathResult}()
    isempty(pairs) && return (; confirmed, false_positives, failed, retracked)

    unique_ids = Int[]
    seen = Set{Int}()
    for (a, b) in pairs
        if !(a in seen)
            push!(seen, a)
            push!(unique_ids, a)
        end
        if !(b in seen)
            push!(seen, b)
            push!(unique_ids, b)
        end
    end
    for idx in unique_ids
        pr = path_result_at_extended(ri.cache, idx)
        retracked[idx] = pr
        if !is_success(pr) && !is_at_infinity(pr)
            push!(failed, idx)
        end
    end
    for (a, b) in pairs
        pa = retracked[a]
        pb = retracked[b]
        if is_success(pa) && is_success(pb)
            xa = solution(pa)
            xb = solution(pb)
            d = LA.norm(xa - xb)
            scale = max(1.0, LA.norm(xa), LA.norm(xb))
            if d <= tol * scale
                push!(confirmed, (a, b))
            else
                push!(false_positives, (a, b))
            end
        elseif is_at_infinity(pa) || is_at_infinity(pb)
            push!(false_positives, (a, b))
        end
    end
    return (; confirmed, false_positives, failed, retracked)
end
