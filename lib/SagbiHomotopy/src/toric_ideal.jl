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
    lead_idx::Vector{Int}
    lead_exp::Vector{Int}
    tail_idx::Vector{Int}
    tail_exp::Vector{Int}
    mask::UInt128
    tail_mask::UInt128
    deg::Int
end

function build_binomial(lead::Vector{Int}, tail::Vector{Int}, deg::Int)::Binomial
    K = length(lead)
    l_idx = Int[]
    l_exp = Int[]
    t_idx = Int[]
    t_exp = Int[]
    l_mask = UInt128(0)
    t_mask = UInt128(0)
    @inbounds for i in 1:K
        lv = lead[i]
        if lv > 0
            push!(l_idx, i)
            push!(l_exp, lv)
            i <= 128 && (l_mask |= UInt128(1) << (i - 1))
        end
        tv = tail[i]
        if tv > 0
            push!(t_idx, i)
            push!(t_exp, tv)
            i <= 128 && (t_mask |= UInt128(1) << (i - 1))
        end
    end
    return Binomial(lead, tail, l_idx, l_exp, t_idx, t_exp, l_mask, t_mask, deg)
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
    nz || return false, Binomial(uu, vv, Int[], Int[], Int[], Int[], UInt128(0), UInt128(0), 0)
    if u_leads
        return true, build_binomial(uu, vv, deg)
    else
        return true, build_binomial(vv, uu, deg)
    end
end

@inline function divides_lead(g::Binomial, m::Vector{Int}, m_mask::UInt128, K::Int)::Bool
    if K <= 128 && (g.mask & ~m_mask) != UInt128(0)
        return false
    end
    l_idx = g.lead_idx
    l_exp = g.lead_exp
    @inbounds for p in eachindex(l_idx, l_exp)
        l_exp[p] <= m[l_idx[p]] || return false
    end
    return true
end

@inline function are_coprime_lead(g1::Binomial, g2::Binomial, K::Int)::Bool
    if K <= 128
        return (g1.mask & g2.mask) == UInt128(0)
    end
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
        gk::Binomial, gi::Binomial, gj::Binomial, lcm_mask::UInt128, K::Int,
    )::Bool
    if K <= 128 && (gk.mask & ~lcm_mask) != UInt128(0)
        return false
    end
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

# Zero-allocation Buchberger 2nd (chain) criterion over the active generator list.
function is_chain_redundant(
        i::Int, j::Int, p_deg::Int,
        G::Vector{Binomial}, active_idxs::Vector{Int}, K::Int,
    )::Bool
    gi = G[i]
    gj = G[j]
    lcm_mask = K <= 128 ? (gi.mask | gj.mask) : UInt128(0)
    @inbounds for k in active_idxs
        (k == i || k == j) && continue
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

@inline function apply_binomial_step!(m::Vector{Int}, m_mask::UInt128, g::Binomial, K::Int)::UInt128
    l_idx = g.lead_idx
    l_exp = g.lead_exp
    t_idx = g.tail_idx
    t_exp = g.tail_exp
    if K <= 128
        @inbounds for p in eachindex(l_idx, l_exp)
            i = l_idx[p]
            nv = m[i] - l_exp[p]
            m[i] = nv
            nv == 0 && (m_mask &= ~(UInt128(1) << (i - 1)))
        end
        @inbounds for p in eachindex(t_idx, t_exp)
            i = t_idx[p]
            m[i] += t_exp[p]
        end
        m_mask |= g.tail_mask
    else
        @inbounds for p in eachindex(l_idx, l_exp)
            m[l_idx[p]] -= l_exp[p]
        end
        @inbounds for p in eachindex(t_idx, t_exp)
            m[t_idx[p]] += t_exp[p]
        end
    end
    return m_mask
end

function reduce_monomial!(
        m::Vector{Int}, G::Vector{Binomial}, active_idxs::Vector{Int}, K::Int,
    )::Nothing
    m_mask = K <= 128 ? support_mask(m) : UInt128(0)
    changed = true
    while changed
        changed = false
        @inbounds for idx in active_idxs
            g = G[idx]
            if divides_lead(g, m, m_mask, K)
                m_mask = apply_binomial_step!(m, m_mask, g, K)
                changed = true
                break
            end
        end
    end
    return nothing
end

function reduce_monomial!(
        m::Vector{Int}, G::Vector{Binomial}, K::Int, skip_idx::Int = 0,
    )::Nothing
    m_mask = K <= 128 ? support_mask(m) : UInt128(0)
    changed = true
    while changed
        changed = false
        @inbounds for idx in eachindex(G)
            idx == skip_idx && continue
            g = G[idx]
            if divides_lead(g, m, m_mask, K)
                m_mask = apply_binomial_step!(m, m_mask, g, K)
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
    for i in eachindex(res)
        g = res[i]
        tail = copy(g.tail)
        reduce_monomial!(tail, res, K, i)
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
    active_idxs = collect(1:nG)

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
        is_chain_redundant(i, j, p_deg, G, active_idxs, K) && continue

        s_pair!(uu, vv, G[i], G[j], K)
        reduce_monomial!(uu, G, active_idxs, K)
        reduce_monomial!(vv, G, active_idxs, K)
        nz, u_leads, deg = make_binomial!(uu, vv, last_var)
        if nz
            r = if u_leads
                build_binomial(copy(uu), copy(vv), deg)
            else
                build_binomial(copy(vv), copy(uu), deg)
            end
            # Retire any existing active generator whose leading term is divisible by r.lead
            write_pos = 0
            @inbounds for pos in eachindex(active_idxs)
                k = active_idxs[pos]
                if r.deg <= G[k].deg && divides_lead(r, G[k].lead, G[k].mask, K)
                    active[k] = false
                else
                    write_pos += 1
                    active_idxs[write_pos] = k
                end
            end
            resize!(active_idxs, write_pos)
            push!(G, r)
            push!(active, true)
            new_i = length(G)
            @inbounds for k in active_idxs
                are_coprime_lead(G[k], r, K) && continue
                d = lcm_deg(G[k].lead, r.lead, K)
                push_bucket!(buckets, d, (k, new_i))
                d < min_d && (min_d = d)
            end
            push!(active_idxs, new_i)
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

function propagate_saturated!(saturated::BitVector, G::Vector{Binomial}, K::Int)::Nothing
    if K <= 128
        sat_mask = UInt128(0)
        @inbounds for i in 1:K
            saturated[i] && (sat_mask |= UInt128(1) << (i - 1))
        end
        changed = true
        while changed
            changed = false
            for g in G
                lead_sat = (g.mask & ~sat_mask) == UInt128(0)
                tail_sat = (g.tail_mask & ~sat_mask) == UInt128(0)
                if lead_sat && !tail_sat
                    sat_mask |= g.tail_mask
                    changed = true
                elseif tail_sat && !lead_sat
                    sat_mask |= g.mask
                    changed = true
                end
            end
        end
        @inbounds for i in 1:K
            saturated[i] = !iszero(sat_mask & (UInt128(1) << (i - 1)))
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

function toric_ideal_generators(A::AbstractMatrix{<:Integer})::Vector{Tuple{Vector{Int}, Vector{Int}}}
    return toric_ideal_generators_from_binomials(reduced_kernel_binomials(A), size(A, 2))
end
