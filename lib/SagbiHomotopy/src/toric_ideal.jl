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

struct Binomial
    lead::Vector{Int}
    tail::Vector{Int}
    mask::UInt128
    deg::Int
end

@inline function support_mask(v::Vector{Int})::UInt128
    m = UInt128(0)
    lim = min(length(v), 128)
    @inbounds for i in 1:lim
        if v[i] > 0
            m |= UInt128(1) << (i - 1)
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

function make_binomial(u::Vector{Int}, v::Vector{Int}, last_var::Int)::Tuple{Bool, Binomial}
    uu = copy(u)
    vv = copy(v)
    nz, u_leads, deg = make_binomial!(uu, vv, last_var)
    nz || return false, Binomial(uu, vv, UInt128(0), 0)
    if u_leads
        return true, Binomial(uu, vv, support_mask(uu), deg)
    else
        return true, Binomial(vv, uu, support_mask(vv), deg)
    end
end

@inline function divides_vec(a::Vector{Int}, b::Vector{Int})::Bool
    @inbounds for i in eachindex(a, b)
        a[i] <= b[i] || return false
    end
    return true
end

@inline function divides_lead(g::Binomial, m::Vector{Int}, m_mask::UInt128, K::Int)::Bool
    if K <= 128 && (g.mask & ~m_mask) != UInt128(0)
        return false
    end
    return divides_vec(g.lead, m)
end

@inline function are_coprime_lead(g1::Binomial, g2::Binomial, K::Int)::Bool
    if K <= 128
        return (g1.mask & g2.mask) == UInt128(0)
    end
    @inbounds for i in 1:K
        (g1.lead[i] > 0 && g2.lead[i] > 0) && return false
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
        gk::Binomial, gi::Binomial, gj::Binomial, lcm_mask::UInt128, K::Int,
    )::Bool
    if K <= 128 && (gk.mask & ~lcm_mask) != UInt128(0)
        return false
    end
    lk = gk.lead
    li = gi.lead
    lj = gj.lead
    @inbounds for p in 1:K
        m = li[p] > lj[p] ? li[p] : lj[p]
        lk[p] <= m || return false
    end
    return true
end

# Zero-allocation Buchberger 2nd (chain) criterion:
# Pair (i, j) with i < j is redundant if there exists an active k != i, j such that
#   G[k].lead | lcm(G[i].lead, G[j].lead),
#   and both (i, k) and (j, k) have strictly smaller lcm than (i, j) (or smaller index
#   on ties so the chain is acyclic).
function is_chain_redundant(
        i::Int, j::Int, p_deg::Int,
        G::Vector{Binomial}, active::BitVector, K::Int,
    )::Bool
    gi = G[i]
    gj = G[j]
    lcm_mask = K <= 128 ? (gi.mask | gj.mask) : UInt128(0)
    @inbounds for k in eachindex(G)
        (k == i || k == j || !active[k]) && continue
        gk = G[k]
        gk.deg <= p_deg || continue
        divides_lcm(gk, gi, gj, lcm_mask, K) || continue
        dik = lcm_deg(gi.lead, gk.lead, K)
        djk = lcm_deg(gj.lead, gk.lead, K)
        if (dik < p_deg || (dik == p_deg && k < j)) &&
                (djk < p_deg || (djk == p_deg && k < i))
            return true
        end
    end
    return false
end

function reduce_monomial!(
        m::Vector{Int}, G::Vector{Binomial}, active::BitVector, K::Int,
    )::Nothing
    m_mask = K <= 128 ? support_mask(m) : UInt128(0)
    changed = true
    while changed
        changed = false
        @inbounds for idx in eachindex(G)
            active[idx] || continue
            g = G[idx]
            if divides_lead(g, m, m_mask, K)
                for i in 1:K
                    m[i] = m[i] - g.lead[i] + g.tail[i]
                end
                if K <= 128
                    m_mask = support_mask(m)
                end
                changed = true
                break
            end
        end
    end
    return nothing
end

function reduce_monomial!(m::Vector{Int}, G::Vector{Binomial}, K::Int)::Nothing
    m_mask = K <= 128 ? support_mask(m) : UInt128(0)
    changed = true
    while changed
        changed = false
        for g in G
            if divides_lead(g, m, m_mask, K)
                @inbounds for i in 1:K
                    m[i] = m[i] - g.lead[i] + g.tail[i]
                end
                if K <= 128
                    m_mask = support_mask(m)
                end
                changed = true
                break
            end
        end
    end
    return nothing
end

function s_pair!(uu::Vector{Int}, vv::Vector{Int}, g1::Binomial, g2::Binomial, K::Int)::Nothing
    @inbounds for i in 1:K
        a = g1.lead[i]
        b = g2.lead[i]
        l = a > b ? a : b
        uu[i] = (l - a) + g1.tail[i]
        vv[i] = (l - b) + g2.tail[i]
    end
    return nothing
end

function interreduce!(G::Vector{Binomial}, last_var::Int, K::Int)::Vector{Binomial}
    oriented = Binomial[]
    sizehint!(oriented, length(G))
    for g in G
        nz, b = make_binomial(g.lead, g.tail, last_var)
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
            if divides_lead(gj, gi.lead, gi.mask, K)
                if gj.deg == gi.deg && j > i && gj.lead == gi.lead
                    continue
                end
                keep[i] = false
                break
            end
        end
    end
    res = oriented[keep]

    out = Binomial[]
    sizehint!(out, length(res))
    others = Binomial[]
    sizehint!(others, length(res))
    for i in eachindex(res)
        g = res[i]
        tail = copy(g.tail)
        empty!(others)
        for j in eachindex(res)
            j != i && push!(others, res[j])
        end
        reduce_monomial!(tail, others, K)
        nz, b = make_binomial(g.lead, tail, last_var)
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

function binomial_buchberger!(G::Vector{Binomial}, last_var::Int, K::Int)::Vector{Binomial}
    G = interreduce!(G, last_var, K)
    sort!(G; by = g -> g.deg)
    nG = length(G)
    active = trues(nG)

    # Degree-bucketed critical pairs: O(1) push, O(1) pop of minimum-degree pair.
    buckets = Vector{Vector{Tuple{Int, Int}}}()
    min_d = typemax(Int)
    for i in 1:nG, j in (i + 1):nG
        are_coprime_lead(G[i], G[j], K) && continue
        d = lcm_deg(G[i].lead, G[j].lead, K)
        push_bucket!(buckets, d, (i, j))
        d < min_d && (min_d = d)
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

        (active[i] && active[j]) || continue
        is_chain_redundant(i, j, p_deg, G, active, K) && continue

        s_pair!(uu, vv, G[i], G[j], K)
        reduce_monomial!(uu, G, active, K)
        reduce_monomial!(vv, G, active, K)
        nz, u_leads, deg = make_binomial!(uu, vv, last_var)
        if nz
            r = if u_leads
                Binomial(copy(uu), copy(vv), support_mask(uu), deg)
            else
                Binomial(copy(vv), copy(uu), support_mask(vv), deg)
            end
            # Retire any existing active generator whose leading term is divisible by r.lead
            @inbounds for k in eachindex(G)
                active[k] || continue
                if r.deg <= G[k].deg && divides_lead(r, G[k].lead, G[k].mask, K)
                    active[k] = false
                end
            end
            push!(G, r)
            push!(active, true)
            new_i = length(G)
            for k in 1:(new_i - 1)
                active[k] || continue
                are_coprime_lead(G[k], r, K) && continue
                d = lcm_deg(G[k].lead, r.lead, K)
                push_bucket!(buckets, d, (k, new_i))
                d < min_d && (min_d = d)
            end
        end
    end
    return interreduce!(G[active], last_var, K)
end

function var_appears_in(G::Vector{Binomial}, j::Int)::Bool
    for g in G
        if g.lead[j] > 0 || g.tail[j] > 0
            return true
        end
    end
    return false
end

function reduced_kernel_binomials(A::AbstractMatrix{<:Integer})::Vector{Tuple{Vector{Int}, Vector{Int}}}
    K = size(A, 2)
    B = integer_kernel_basis(A)
    d = size(B, 2)
    d == 0 && return Tuple{Vector{Int}, Vector{Int}}[]

    out = Tuple{Vector{Int}, Vector{Int}}[]
    sizehint!(out, d)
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
    return out
end

function propagate_saturated!(saturated::BitVector, G::Vector{Binomial}, K::Int)::Nothing
    changed = true
    while changed
        changed = false
        for g in G
            lead_sat = true
            tail_sat = true
            @inbounds for i in 1:K
                if g.lead[i] > 0 && !saturated[i]
                    lead_sat = false
                end
                if g.tail[i] > 0 && !saturated[i]
                    tail_sat = false
                end
            end
            if lead_sat && !tail_sat
                @inbounds for i in 1:K
                    g.tail[i] > 0 && (saturated[i] = true)
                end
                changed = true
            elseif tail_sat && !lead_sat
                @inbounds for i in 1:K
                    g.lead[i] > 0 && (saturated[i] = true)
                end
                changed = true
            end
        end
    end
    return nothing
end

function toric_ideal_generators_from_binomials(
        lat_bins::Vector{Tuple{Vector{Int}, Vector{Int}}}, K::Int,
    )::Vector{Tuple{Vector{Int}, Vector{Int}}}
    isempty(lat_bins) && return Tuple{Vector{Int}, Vector{Int}}[]

    G = Binomial[]
    sizehint!(G, length(lat_bins))
    for (u, v) in lat_bins
        nz, b = make_binomial(u, v, K)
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

"""
    toric_ideal_generators(A::AbstractMatrix{<:Integer}) -> Vector{Tuple{Vector{Int}, Vector{Int}}}

Compute a generating set (Markov basis) of the homogeneous toric ideal
`I_A = ker(C[z_1,...,z_K] -> C[x], z_i -> x^{A[:, i]})`. Each element `(u, v)`
represents the binomial `z^u - z^v` with `u, v >= 0` and disjoint support.
"""
function toric_ideal_generators(A::AbstractMatrix{<:Integer})::Vector{Tuple{Vector{Int}, Vector{Int}}}
    return toric_ideal_generators_from_binomials(reduced_kernel_binomials(A), size(A, 2))
end
