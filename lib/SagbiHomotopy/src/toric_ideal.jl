# Fast pure-Julia Markov basis (generating set) of a homogeneous toric ideal I_A.
#
# Combines:
#   1. Exact BigInt column HNF for a Z-basis of ker_Z(A), followed by L1-greedy
#      lattice basis reduction so initial binomials start at minimal degree.
#   2. Bitmask-accelerated binomial Buchberger with:
#      - Zero-allocation Buchberger 1st (coprime) & 2nd (chain/B) criteria,
#      - Normal selection strategy (lowest lcm degree first),
#      - Live redundancy pruning (retire generators whose lead is divided by a new one),
#      - Preallocated scratch buffers (zero heap allocs for zero-reducing pairs).
#   3. Homogeneous grevlex saturation (Sturmfels Lemma 12.1) with immediate gcd
#      cancellation.

struct NoMask end

const BitMask = Union{UInt64, UInt128, NTuple{4, UInt64}, NTuple{8, UInt64}, NoMask}

@inline mask_zero(::Type{UInt64})::UInt64 = UInt64(0)
@inline mask_zero(::Type{UInt128})::UInt128 = UInt128(0)
@inline mask_zero(::Type{NTuple{4, UInt64}})::NTuple{4, UInt64} =
    (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
@inline mask_zero(::Type{NTuple{8, UInt64}})::NTuple{8, UInt64} =
    (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))
@inline mask_zero(::Type{NoMask})::NoMask = NoMask()

@inline mask_set_bit(m::UInt64, i::Int)::UInt64 = m | (UInt64(1) << (i - 1))
@inline mask_set_bit(m::UInt128, i::Int)::UInt128 = m | (UInt128(1) << (i - 1))
@inline function mask_set_bit(m::NTuple{W, UInt64}, i::Int)::NTuple{W, UInt64} where {W}
    w = ((i - 1) >> 6) + 1
    b = UInt64(1) << ((i - 1) & 63)
    return ntuple(j -> j == w ? (m[j] | b) : m[j], Val(W))
end
@inline mask_set_bit(::NoMask, ::Int)::NoMask = NoMask()

@inline mask_clear_bit(m::UInt64, i::Int)::UInt64 = m & ~(UInt64(1) << (i - 1))
@inline mask_clear_bit(m::UInt128, i::Int)::UInt128 = m & ~(UInt128(1) << (i - 1))
@inline function mask_clear_bit(m::NTuple{W, UInt64}, i::Int)::NTuple{W, UInt64} where {W}
    w = ((i - 1) >> 6) + 1
    b = ~(UInt64(1) << ((i - 1) & 63))
    return ntuple(j -> j == w ? (m[j] & b) : m[j], Val(W))
end
@inline mask_clear_bit(::NoMask, ::Int)::NoMask = NoMask()

@inline mask_union(a::UInt64, b::UInt64)::UInt64 = a | b
@inline mask_union(a::UInt128, b::UInt128)::UInt128 = a | b
@inline mask_union(a::NTuple{W, UInt64}, b::NTuple{W, UInt64}) where {W} =
    ntuple(j -> a[j] | b[j], Val(W))
@inline mask_union(::NoMask, ::NoMask)::NoMask = NoMask()

@inline mask_is_subset(a::UInt64, b::UInt64)::Bool = (a & ~b) == UInt64(0)
@inline mask_is_subset(a::UInt128, b::UInt128)::Bool = (a & ~b) == UInt128(0)
@inline function mask_is_subset(a::NTuple{W, UInt64}, b::NTuple{W, UInt64})::Bool where {W}
    @inbounds for j in 1:W
        (a[j] & ~b[j]) != UInt64(0) && return false
    end
    return true
end
@inline mask_is_subset(::NoMask, ::NoMask)::Bool = true

@inline mask_is_disjoint(a::UInt64, b::UInt64)::Bool = (a & b) == UInt64(0)
@inline mask_is_disjoint(a::UInt128, b::UInt128)::Bool = (a & b) == UInt128(0)
@inline function mask_is_disjoint(a::NTuple{W, UInt64}, b::NTuple{W, UInt64})::Bool where {W}
    @inbounds for j in 1:W
        (a[j] & b[j]) != UInt64(0) && return false
    end
    return true
end

@inline mask_has_bit(m::UInt64, i::Int)::Bool = !iszero(m & (UInt64(1) << (i - 1)))
@inline mask_has_bit(m::UInt128, i::Int)::Bool = !iszero(m & (UInt128(1) << (i - 1)))
@inline function mask_has_bit(m::NTuple{W, UInt64}, i::Int)::Bool where {W}
    w = ((i - 1) >> 6) + 1
    return !iszero(@inbounds(m[w]) & (UInt64(1) << ((i - 1) & 63)))
end

struct Binomial{M <: BitMask}
    lead::Vector{Int}
    tail::Vector{Int}
    lead_idx::Vector{Int}
    lead_exp::Vector{Int}
    tail_idx::Vector{Int}
    tail_exp::Vector{Int}
    mask::M
    tail_mask::M
    deg::Int
end

function build_binomial(
        lead::Vector{Int}, tail::Vector{Int}, deg::Int, ::Type{M},
    )::Binomial{M} where {M <: BitMask}
    K = length(lead)
    l_idx = Int[]
    l_exp = Int[]
    t_idx = Int[]
    t_exp = Int[]
    l_mask = mask_zero(M)
    t_mask = mask_zero(M)
    @inbounds for i in 1:K
        lv = lead[i]
        if lv > 0
            push!(l_idx, i)
            push!(l_exp, lv)
            l_mask = mask_set_bit(l_mask, i)
        end
        tv = tail[i]
        if tv > 0
            push!(t_idx, i)
            push!(t_exp, tv)
            t_mask = mask_set_bit(t_mask, i)
        end
    end
    return Binomial{M}(lead, tail, l_idx, l_exp, t_idx, t_exp, l_mask, t_mask, deg)
end

@inline function support_mask(v::Vector{Int}, ::Type{M})::M where {M <: BitMask}
    m = mask_zero(M)
    M === NoMask && return m
    @inbounds for i in eachindex(v)
        if v[i] > 0
            m = mask_set_bit(m, i)
        end
    end
    return m
end

@inline function grevlex_gt(u::Vector{Int}, v::Vector{Int}, su::Int, sv::Int, last_var::Int)::Bool
    su != sv && return su > sv
    @inbounds if u[last_var] != v[last_var]
        return u[last_var] < v[last_var]
    end
    @inbounds for i in length(u):-1:1
        i == last_var && continue
        if u[i] != v[i]
            return u[i] < v[i]
        end
    end
    return false
end

function make_binomial!(
        uu::Vector{Int}, vv::Vector{Int}, last_var::Int,
    )::Tuple{Bool, Bool, Int}
    K = length(uu)
    same = true
    su = 0
    sv = 0
    @inbounds for i in 1:K
        a = uu[i]
        b = vv[i]
        m = a < b ? a : b
        a -= m
        b -= m
        uu[i] = a
        vv[i] = b
        su += a
        sv += b
        if a != b
            same = false
        end
    end
    same && return false, true, 0
    u_leads = grevlex_gt(uu, vv, su, sv, last_var)
    return true, u_leads, u_leads ? su : sv
end

function make_binomial(
        u::Vector{Int}, v::Vector{Int}, last_var::Int, ::Type{M},
    )::Tuple{Bool, Binomial{M}} where {M <: BitMask}
    uu = copy(u)
    vv = copy(v)
    nz, u_leads, deg = make_binomial!(uu, vv, last_var)
    nz || return false, Binomial{M}(uu, vv, Int[], Int[], Int[], Int[], mask_zero(M), mask_zero(M), 0)
    if u_leads
        return true, build_binomial(uu, vv, deg, M)
    else
        return true, build_binomial(vv, uu, deg, M)
    end
end

@inline function divides_lead(g::Binomial{M}, m::Vector{Int}, m_mask::M)::Bool where {M <: BitMask}
    mask_is_subset(g.mask, m_mask) || return false
    l_idx = g.lead_idx
    l_exp = g.lead_exp
    @inbounds for p in eachindex(l_idx, l_exp)
        l_exp[p] <= m[l_idx[p]] || return false
    end
    return true
end

@inline are_coprime_lead(g1::Binomial{M}, g2::Binomial{M}) where {M <: BitMask} =
    mask_is_disjoint(g1.mask, g2.mask)

@inline function are_coprime_lead(g1::Binomial{NoMask}, g2::Binomial{NoMask})::Bool
    l1 = g1.lead_idx
    l2 = g2.lead
    @inbounds for p in eachindex(l1)
        l2[l1[p]] > 0 && return false
    end
    return true
end

@inline function lcm_deg(a::Vector{Int}, b::Vector{Int}, K::Int)::Int
    s = 0
    @inbounds for i in 1:K
        va = a[i]
        vb = b[i]
        s += va > vb ? va : vb
    end
    return s
end

@inline function divides_lcm(
        gk::Binomial{M}, gi::Binomial{M}, gj::Binomial{M}, lcm_mask::M,
    )::Bool where {M <: BitMask}
    mask_is_subset(gk.mask, lcm_mask) || return false
    l_idx = gk.lead_idx
    l_exp = gk.lead_exp
    li = gi.lead
    lj = gj.lead
    @inbounds for q in eachindex(l_idx, l_exp)
        p = l_idx[q]
        m = li[p] > lj[p] ? li[p] : lj[p]
        l_exp[q] <= m || return false
    end
    return true
end

@inline function apply_binomial_step!(
        m::Vector{Int}, m_mask::M, g::Binomial{M},
    )::M where {M <: BitMask}
    l_idx = g.lead_idx
    l_exp = g.lead_exp
    t_idx = g.tail_idx
    t_exp = g.tail_exp
    if M === NoMask
        @inbounds for p in eachindex(l_idx, l_exp)
            m[l_idx[p]] -= l_exp[p]
        end
        @inbounds for p in eachindex(t_idx, t_exp)
            m[t_idx[p]] += t_exp[p]
        end
        return m_mask
    end
    @inbounds for p in eachindex(l_idx, l_exp)
        i = l_idx[p]
        nv = m[i] - l_exp[p]
        m[i] = nv
        nv == 0 && (m_mask = mask_clear_bit(m_mask, i))
    end
    @inbounds for p in eachindex(t_idx, t_exp)
        i = t_idx[p]
        m[i] += t_exp[p]
    end
    return mask_union(m_mask, g.tail_mask)
end

@inline function find_divisor_in_word(
        word::UInt64, base::Int, m::Vector{Int}, m_mask::M,
        G::Vector{Binomial{M}}, by_var::Vector{Vector{Int}},
    )::Int where {M <: BitMask}
    w = word
    @inbounds while w != UInt64(0)
        tz = trailing_zeros(w)
        v = base + tz
        w &= w - UInt64(1)
        for idx in by_var[v]
            divides_lead(G[idx], m, m_mask) && return idx
        end
    end
    return 0
end

@inline function find_divisor_indexed(
        m::Vector{Int}, m_mask::UInt64,
        G::Vector{Binomial{UInt64}}, by_var::Vector{Vector{Int}}, ::Int,
    )::Int
    return find_divisor_in_word(m_mask, 1, m, m_mask, G, by_var)
end

@inline function find_divisor_indexed(
        m::Vector{Int}, m_mask::UInt128,
        G::Vector{Binomial{UInt128}}, by_var::Vector{Vector{Int}}, ::Int,
    )::Int
    lo = UInt64(m_mask & UInt128(0xffff_ffff_ffff_ffff))
    idx = find_divisor_in_word(lo, 1, m, m_mask, G, by_var)
    idx != 0 && return idx
    hi = UInt64(m_mask >> 64)
    return find_divisor_in_word(hi, 65, m, m_mask, G, by_var)
end

@inline function find_divisor_indexed(
        m::Vector{Int}, m_mask::NTuple{W, UInt64},
        G::Vector{Binomial{NTuple{W, UInt64}}}, by_var::Vector{Vector{Int}}, ::Int,
    )::Int where {W}
    @inbounds for j in 1:W
        idx = find_divisor_in_word(m_mask[j], (j - 1) * 64 + 1, m, m_mask, G, by_var)
        idx != 0 && return idx
    end
    return 0
end

@inline function find_divisor_indexed(
        m::Vector{Int}, m_mask::NoMask,
        G::Vector{Binomial{NoMask}}, by_var::Vector{Vector{Int}}, K::Int,
    )::Int
    @inbounds for v in 1:K
        m[v] > 0 || continue
        for idx in by_var[v]
            divides_lead(G[idx], m, m_mask) && return idx
        end
    end
    return 0
end

function reduce_monomial_indexed!(
        m::Vector{Int}, G::Vector{Binomial{M}}, by_var::Vector{Vector{Int}}, K::Int,
    )::Nothing where {M <: BitMask}
    m_mask = support_mask(m, M)
    while true
        idx = find_divisor_indexed(m, m_mask, G, by_var, K)
        idx == 0 && return nothing
        m_mask = apply_binomial_step!(m, m_mask, @inbounds(G[idx]))
    end
    return
end

function reduce_monomial!(
        m::Vector{Int}, G::Vector{Binomial{M}}, K::Int, skip_idx::Int = 0,
    )::Nothing where {M <: BitMask}
    m_mask = support_mask(m, M)
    changed = true
    while changed
        changed = false
        @inbounds for idx in eachindex(G)
            idx == skip_idx && continue
            g = G[idx]
            if divides_lead(g, m, m_mask)
                m_mask = apply_binomial_step!(m, m_mask, g)
                changed = true
                break
            end
        end
    end
    return nothing
end

function s_pair!(
        uu::Vector{Int}, vv::Vector{Int}, g1::Binomial{M}, g2::Binomial{M}, K::Int,
    )::Nothing where {M <: BitMask}
    @inbounds for i in 1:K
        a = g1.lead[i]
        b = g2.lead[i]
        l = a > b ? a : b
        uu[i] = (l - a) + g1.tail[i]
        vv[i] = (l - b) + g2.tail[i]
    end
    return nothing
end

function interreduce!(
        G::Vector{Binomial{M}}, last_var::Int, K::Int,
    )::Vector{Binomial{M}} where {M <: BitMask}
    oriented = Binomial{M}[]
    sizehint!(oriented, length(G))
    for g in G
        nz, b = make_binomial(g.lead, g.tail, last_var, M)
        nz && push!(oriented, b)
    end

    keep = trues(length(oriented))
    for i in eachindex(oriented)
        keep[i] || continue
        gi = oriented[i]
        for j in eachindex(oriented)
            (i == j || !keep[j]) && continue
            gj = oriented[j]
            gj.deg <= gi.deg || continue
            if divides_lead(gj, gi.lead, gi.mask)
                if gj.deg == gi.deg && j > i && gj.lead == gi.lead
                    continue
                end
                keep[i] = false
                break
            end
        end
    end
    res = oriented[keep]

    out = Binomial{M}[]
    sizehint!(out, length(res))
    for i in eachindex(res)
        g = res[i]
        tail = copy(g.tail)
        reduce_monomial!(tail, res, K, i)
        nz, b = make_binomial(g.lead, tail, last_var, M)
        nz && push!(out, b)
    end
    return out
end

@inline function push_bucket!(buckets::Vector{Vector{Tuple{Int, Int}}}, d::Int, pair::Tuple{Int, Int})::Nothing
    while length(buckets) < d
        push!(buckets, Tuple{Int, Int}[])
    end
    push!(buckets[d], pair)
    return nothing
end

@inline function register_watch!(
        by_var::Vector{Vector{Int}}, g::Binomial, idx::Int,
    )::Nothing
    best_v = @inbounds g.lead_idx[1]
    best_len = length(@inbounds by_var[best_v])
    @inbounds for p in 2:length(g.lead_idx)
        v = g.lead_idx[p]
        lv = length(by_var[v])
        if lv < best_len
            best_v = v
            best_len = lv
        end
    end
    push!(@inbounds(by_var[best_v]), idx)
    return nothing
end

# Exact Gebauer-Moeller criteria M, F, and product criterion on new pairs `(k, new_i)`.
function add_pairs_gm!(
        buckets::Vector{Vector{Tuple{Int, Int}}},
        min_d::Int,
        G::Vector{Binomial{M}},
        new_i::Int,
        K::Int,
        cands::Vector{Tuple{Int, Bool, Int}},
        kept_ks::Vector{Int},
        kept_masks::Vector{M},
    )::Int where {M <: BitMask}
    r = @inbounds G[new_i]
    empty!(cands)
    @inbounds for k in 1:(new_i - 1)
        gk = G[k]
        cop = are_coprime_lead(gk, r)
        d = cop ? (gk.deg + r.deg) : lcm_deg(gk.lead, r.lead, K)
        push!(cands, (d, !cop, k))
    end
    sort!(cands)
    empty!(kept_ks)
    empty!(kept_masks)
    @inbounds for (d, not_cop, k) in cands
        gk = G[k]
        mk = mask_union(gk.mask, r.mask)
        redundant = false
        for t in eachindex(kept_ks)
            mask_is_subset(kept_masks[t], mk) || continue
            if divides_lcm(G[kept_ks[t]], gk, r, mk)
                redundant = true
                break
            end
        end
        redundant && continue
        push!(kept_ks, k)
        push!(kept_masks, mk)
        if not_cop
            push_bucket!(buckets, d, (k, new_i))
            d < min_d && (min_d = d)
        end
    end
    return min_d
end

function is_chain_redundant(
        i::Int, j::Int, p_deg::Int,
        G::Vector{Binomial{M}}, K::Int,
    )::Bool where {M <: BitMask}
    gi = G[i]
    gj = G[j]
    lcm_mask = mask_union(gi.mask, gj.mask)
    @inbounds for k in eachindex(G)
        (k == i || k == j) && continue
        gk = G[k]
        gk.deg <= p_deg || continue
        divides_lcm(gk, gi, gj, lcm_mask) || continue
        dik = lcm_deg(gi.lead, gk.lead, K)
        dik < p_deg || continue
        djk = lcm_deg(gj.lead, gk.lead, K)
        djk < p_deg && return true
    end
    return false
end

function binomial_buchberger!(
        G_in::Vector{Binomial{M}}, last_var::Int, K::Int,
    )::Vector{Binomial{M}} where {M <: BitMask}
    # Re-orient without dropping generators whose lead is divisible by another:
    # dropping before a Groebner basis is reached would discard S-polynomial remainders.
    G = Binomial{M}[]
    sizehint!(G, length(G_in))
    seen = Set{Tuple{Vector{Int}, Vector{Int}}}()
    for g in G_in
        nz, b = make_binomial(g.lead, g.tail, last_var, M)
        if nz && !((b.lead, b.tail) in seen)
            push!(seen, (b.lead, b.tail))
            push!(G, b)
        end
    end
    sort!(G; by = g -> g.deg)
    nG = length(G)
    by_var = [Int[] for _ in 1:K]

    # Degree-bucketed critical pairs with Gebauer-Moeller filtering.
    buckets = Vector{Vector{Tuple{Int, Int}}}()
    min_d = typemax(Int)
    cands = Tuple{Int, Bool, Int}[]
    kept_ks = Int[]
    kept_masks = M[]
    for i in 1:nG
        register_watch!(by_var, G[i], i)
        if i > 1
            min_d = add_pairs_gm!(
                buckets, min_d, G, i, K, cands, kept_ks, kept_masks,
            )
        end
    end

    uu = Vector{Int}(undef, K)
    vv = Vector{Int}(undef, K)

    while min_d <= length(buckets)
        bkt = buckets[min_d]
        if isempty(bkt)
            min_d += 1
            continue
        end
        i, j = pop!(bkt)
        p_deg = min_d

        is_chain_redundant(i, j, p_deg, G, K) && continue

        s_pair!(uu, vv, G[i], G[j], K)
        reduce_monomial_indexed!(uu, G, by_var, K)
        reduce_monomial_indexed!(vv, G, by_var, K)
        nz, u_leads, deg = make_binomial!(uu, vv, last_var)
        if nz
            r = if u_leads
                build_binomial(copy(uu), copy(vv), deg, M)
            else
                build_binomial(copy(vv), copy(uu), deg, M)
            end
            push!(G, r)
            new_i = length(G)
            register_watch!(by_var, r, new_i)
            min_d = add_pairs_gm!(
                buckets, min_d, G, new_i, K, cands, kept_ks, kept_masks,
            )
        end
    end
    return interreduce!(G, last_var, K)
end

function var_appears_in(G::Vector{Binomial{M}}, j::Int)::Bool where {M <: BitMask}
    for g in G
        if g.lead[j] > 0 || g.tail[j] > 0
            return true
        end
    end
    return false
end

# Pairwise L1-greedy unimodular lattice reduction over Int (zero BigInt churn).
function l1_reduce_basis_int!(B::Matrix{Int})::Nothing
    K, d = size(B)
    d <= 1 && return nothing
    norms = Vector{Int}(undef, d)
    @inbounds for j in 1:d
        s = 0
        for i in 1:K
            s += abs(B[i, j])
        end
        norms[j] = s
    end
    max_rounds = 10 * d
    for _ in 1:max_rounds
        improved = false
        for i in 1:d
            for j in 1:d
                i == j && continue
                norms[j] <= norms[i] || continue
                s_sub = 0
                s_add = 0
                @inbounds for r in 1:K
                    bi = B[r, i]
                    bj = B[r, j]
                    s_sub += abs(bi - bj)
                    s_add += abs(bi + bj)
                end
                if s_sub < norms[i] && s_sub <= s_add
                    @inbounds for r in 1:K
                        B[r, i] -= B[r, j]
                    end
                    norms[i] = s_sub
                    improved = true
                elseif s_add < norms[i]
                    @inbounds for r in 1:K
                        B[r, i] += B[r, j]
                    end
                    norms[i] = s_add
                    improved = true
                end
            end
        end
        improved || break
    end
    return nothing
end

# Pairwise L1-greedy unimodular lattice reduction over BigInt fallback.
function l1_reduce_basis!(B::Matrix{BigInt})::Nothing
    K, d = size(B)
    d <= 1 && return nothing
    norms = Vector{BigInt}(undef, d)
    @inbounds for j in 1:d
        s = zero(BigInt)
        for i in 1:K
            s += abs(B[i, j])
        end
        norms[j] = s
    end
    max_rounds = 10 * d
    for _ in 1:max_rounds
        improved = false
        for i in 1:d
            for j in 1:d
                i == j && continue
                norms[j] <= norms[i] || continue
                s_sub = zero(BigInt)
                s_add = zero(BigInt)
                @inbounds for r in 1:K
                    bi = B[r, i]
                    bj = B[r, j]
                    s_sub += abs(bi - bj)
                    s_add += abs(bi + bj)
                end
                if s_sub < norms[i] && s_sub <= s_add
                    @inbounds for r in 1:K
                        B[r, i] -= B[r, j]
                    end
                    norms[i] = s_sub
                    improved = true
                elseif s_add < norms[i]
                    @inbounds for r in 1:K
                        B[r, i] += B[r, j]
                    end
                    norms[i] = s_add
                    improved = true
                end
            end
        end
        improved || break
    end
    return nothing
end

function reduced_kernel_binomials(A::AbstractMatrix{<:Integer})::Vector{Tuple{Vector{Int}, Vector{Int}}}
    K = size(A, 2)
    B = integer_kernel_basis(A)
    d = size(B, 2)
    d == 0 && return Tuple{Vector{Int}, Vector{Int}}[]

    # Use Int fast path whenever the initial L1 norms stay safely within Int64 (since
    # L1 reduction strictly decreases norms, entries can never overflow Int64).
    lim = BigInt(typemax(Int) ÷ max(4 * K, 8))
    fits_int = true
    @inbounds for x in B
        if abs(x) > lim
            fits_int = false
            break
        end
    end

    out = Tuple{Vector{Int}, Vector{Int}}[]
    sizehint!(out, d)
    if fits_int
        Bi = Matrix{Int}(undef, K, d)
        @inbounds for idx in eachindex(B)
            Bi[idx] = Int(B[idx])
        end
        l1_reduce_basis_int!(Bi)
        for col in 1:d
            u = Vector{Int}(undef, K)
            w = Vector{Int}(undef, K)
            @inbounds for i in 1:K
                val = Bi[i, col]
                if val >= 0
                    u[i] = val
                    w[i] = 0
                else
                    u[i] = 0
                    w[i] = -val
                end
            end
            push!(out, (u, w))
        end
    else
        l1_reduce_basis!(B)
        for col in 1:d
            u = Vector{Int}(undef, K)
            w = Vector{Int}(undef, K)
            @inbounds for i in 1:K
                val = Int(B[i, col])
                if val >= 0
                    u[i] = val
                    w[i] = 0
                else
                    u[i] = 0
                    w[i] = -val
                end
            end
            push!(out, (u, w))
        end
    end
    return out
end

function propagate_saturated!(
        saturated::BitVector, G::Vector{Binomial{M}}, K::Int,
    )::Nothing where {M <: BitMask}
    if M !== NoMask
        sat_mask = mask_zero(M)
        @inbounds for i in 1:K
            saturated[i] && (sat_mask = mask_set_bit(sat_mask, i))
        end
        changed = true
        while changed
            changed = false
            for g in G
                lead_sat = mask_is_subset(g.mask, sat_mask)
                tail_sat = mask_is_subset(g.tail_mask, sat_mask)
                if lead_sat && !tail_sat
                    sat_mask = mask_union(sat_mask, g.tail_mask)
                    changed = true
                elseif tail_sat && !lead_sat
                    sat_mask = mask_union(sat_mask, g.mask)
                    changed = true
                end
            end
        end
        @inbounds for i in 1:K
            saturated[i] = mask_has_bit(sat_mask, i)
        end
        return nothing
    end
    changed = true
    while changed
        changed = false
        for g in G
            lead_sat = true
            @inbounds for idx in g.lead_idx
                if !saturated[idx]
                    lead_sat = false
                    break
                end
            end
            tail_sat = true
            @inbounds for idx in g.tail_idx
                if !saturated[idx]
                    tail_sat = false
                    break
                end
            end
            if lead_sat && !tail_sat
                @inbounds for idx in g.tail_idx
                    saturated[idx] = true
                end
                changed = true
            elseif tail_sat && !lead_sat
                @inbounds for idx in g.lead_idx
                    saturated[idx] = true
                end
                changed = true
            end
        end
    end
    return nothing
end

function toric_ideal_generators_typed(
        lat_bins::Vector{Tuple{Vector{Int}, Vector{Int}}}, K::Int, ::Type{M},
    )::Vector{Tuple{Vector{Int}, Vector{Int}}} where {M <: BitMask}
    G = Binomial{M}[]
    sizehint!(G, length(lat_bins))
    for (u, v) in lat_bins
        nz, b = make_binomial(u, v, K, M)
        nz && push!(G, b)
    end
    isempty(G) && return Tuple{Vector{Int}, Vector{Int}}[]

    # Saturate with respect to each variable z_j, using Bigatti-La Scala-Robbiano
    # propagation: if all variables of one side of a binomial z^u - z^v in G are
    # already saturated, then every variable on the other side is automatically
    # saturated as well.
    saturated = BitVector(undef, K)
    @inbounds for j in 1:K
        saturated[j] = !var_appears_in(G, j)
    end

    propagate_saturated!(saturated, G, K)
    while !all(saturated)
        best_j = 0
        best_cnt = typemax(Int)
        for j in 1:K
            saturated[j] && continue
            cnt = 0
            for g in G
                if g.lead[j] > 0 || g.tail[j] > 0
                    cnt += 1
                end
            end
            if cnt < best_cnt
                best_cnt = cnt
                best_j = j
            end
        end
        G = binomial_buchberger!(G, best_j, K)
        saturated[best_j] = true
        propagate_saturated!(saturated, G, K)
    end

    return Tuple{Vector{Int}, Vector{Int}}[(g.lead, g.tail) for g in G]
end

function toric_ideal_generators_from_binomials(
        lat_bins::Vector{Tuple{Vector{Int}, Vector{Int}}}, K::Int,
    )::Vector{Tuple{Vector{Int}, Vector{Int}}}
    isempty(lat_bins) && return Tuple{Vector{Int}, Vector{Int}}[]
    K <= 64 && return toric_ideal_generators_typed(lat_bins, K, UInt64)
    K <= 128 && return toric_ideal_generators_typed(lat_bins, K, UInt128)
    K <= 256 && return toric_ideal_generators_typed(lat_bins, K, NTuple{4, UInt64})
    K <= 512 && return toric_ideal_generators_typed(lat_bins, K, NTuple{8, UInt64})
    return toric_ideal_generators_typed(lat_bins, K, NoMask)
end
function toric_ideal_generators(A::AbstractMatrix{<:Integer})::Vector{Tuple{Vector{Int}, Vector{Int}}}
    return toric_ideal_generators_from_binomials(reduced_kernel_binomials(A), size(A, 2))
end
