const VT_SLAB_SHIFT = 5
const VT_SLAB_NODES = 1 << VT_SLAB_SHIFT
const VT_SLAB_MASK = VT_SLAB_NODES - 1

mutable struct VoronoiTree{T, M}
    const d::Int
    const cap::Int
    nnodes::Int
    nentries::Int
    max_depth::Int
    next_rebalance_n::Int
    const node_len::Vector{Int32}
    const node_size::Vector{Int32}
    const parent::Vector{Int32}
    const ids::Vector{Int}
    const children::Vector{Int32}
    const free_nodes::Vector{Int32}
    const slabs::Vector{Matrix{T}}
    const distance::M
    const scratch::Vector{Vector{Tuple{Float64, Int}}}
    const triangle_inequality::Bool
end

function VoronoiTree{T}(
        d::Int;
        distance = InfNorm(),
        capacity::Int = 8,
    ) where {T}
    node_len = zeros(Int32, VT_SLAB_NODES)
    node_size = zeros(Int32, VT_SLAB_NODES)
    parent = zeros(Int32, VT_SLAB_NODES)
    ids = Vector{Int}(undef, VT_SLAB_NODES * capacity)
    children = zeros(Int32, VT_SLAB_NODES * capacity)
    slabs = Matrix{T}[Matrix{T}(undef, d, VT_SLAB_NODES * capacity)]
    scratch = Vector{Tuple{Float64, Int}}[Vector{Tuple{Float64, Int}}(undef, capacity)]
    return VoronoiTree{T, typeof(distance)}(
        d, capacity, 1, 0, 1, 0, node_len, node_size, parent, ids, children, Int32[], slabs,
        distance, scratch, satisfies_triangle_inequality(distance),
    )
end

Base.length(tree::VoronoiTree) = tree.nentries
Base.broadcastable(tree::VoronoiTree) = Ref(tree)

function Base.empty!(tree::VoronoiTree{T, M}) where {T, M}
    tree.nnodes = 1
    tree.nentries = 0
    tree.max_depth = 1
    tree.next_rebalance_n = 0
    empty!(tree.free_nodes)
    @inbounds begin
        tree.node_len[1] = Int32(0)
        tree.node_size[1] = Int32(0)
        tree.parent[1] = Int32(0)
        for j in 1:tree.cap
            tree.children[j] = Int32(0)
        end
    end
    return tree
end

@inline function vt_slab_col(u::Int, cap::Int)::Tuple{Int, Int}
    u0 = u - 1
    return (u0 >>> VT_SLAB_SHIFT) + 1, (u0 & VT_SLAB_MASK) * cap
end

@inline function reset_vt_node!(tree::VoronoiTree, u::Int)::Nothing
    cap = tree.cap
    @inbounds begin
        tree.node_len[u] = Int32(0)
        tree.node_size[u] = Int32(0)
        tree.parent[u] = Int32(0)
        base = (u - 1) * cap
        for j in 1:cap
            tree.children[base + j] = Int32(0)
        end
    end
    return nothing
end

function alloc_vt_node!(tree::VoronoiTree{T})::Int32 where {T}
    if !isempty(tree.free_nodes)
        u = pop!(tree.free_nodes)
        reset_vt_node!(tree, Int(u))
        return u
    end
    u = (tree.nnodes += 1)
    cap = tree.cap
    if u > length(tree.node_len)
        old_n = length(tree.node_len)
        new_n = old_n + VT_SLAB_NODES
        resize!(tree.node_len, new_n)
        resize!(tree.node_size, new_n)
        resize!(tree.parent, new_n)
        resize!(tree.ids, new_n * cap)
        resize!(tree.children, new_n * cap)
        push!(tree.slabs, Matrix{T}(undef, tree.d, VT_SLAB_NODES * cap))
    end
    reset_vt_node!(tree, u)
    return Int32(u)
end

@inline function scratch_at(
        scratch::Vector{Vector{Tuple{Float64, Int}}}, cap::Int, depth::Int,
    )::Vector{Tuple{Float64, Int}}
    while length(scratch) < depth
        push!(scratch, Vector{Tuple{Float64, Int}}(undef, cap))
    end
    return @inbounds scratch[depth]
end

lt_first(a::Tuple{Float64, Int}, b::Tuple{Float64, Int})::Bool = isless(first(a), first(b))

@inline function compute_distances!(
        distances::Vector{Tuple{Float64, Int}}, distance::M,
        slab::Matrix{T}, col_base::Int, n::Int, x,
    )::Nothing where {T, M}
    @inbounds for j in 1:n
        distances[j] = (Float64(distance(x, view(slab, :, col_base + j))), j)
    end
    return nothing
end

@inline function write_vt_slot!(
        tree::VoronoiTree{T}, u::Int, k::Int, v::AbstractVector, id::Int,
    )::Nothing where {T}
    cap = tree.cap
    slab_idx, col_base = vt_slab_col(u, cap)
    slab = @inbounds tree.slabs[slab_idx]
    col = col_base + k
    base_v = firstindex(v) - 1
    @inbounds for r in 1:tree.d
        slab[r, col] = v[base_v + r]
    end
    @inbounds tree.ids[(u - 1) * cap + k] = id
    return nothing
end

"""
    search_in_radius(tree::VoronoiTree, v::AbstractVector, tol::Real)

Search whether `tree` contains a point with distance at most `tol` from `v`.
Returns its identifier, or `0` if no such point exists. Identifiers are
1-based, so `0` is unambiguous.
"""
function search_in_radius(
        tree::VoronoiTree{T, M}, v::AbstractVector, tol::Real,
    )::Int where {T, M}
    return tree_search_in_radius!(
        tree, 1, v, Float64(tol), 1, accept_any, tree.scratch,
    )
end

accept_any(_, _)::Bool = true

# The first point within `tol` of `v` that `accept(point, distance)` takes, so that a
# rule finer than the distance decides among the candidates the radius lets through.
function search_in_radius(
        tree::VoronoiTree{T, M}, v::AbstractVector, tol::Real, accept::A,
        scratch::Vector{Vector{Tuple{Float64, Int}}} = tree.scratch,
    )::Int where {T, M, A}
    return tree_search_in_radius!(tree, 1, v, Float64(tol), 1, accept, scratch)
end

function foreach_in_radius(
        f::F, tree::VoronoiTree{T, M}, v::AbstractVector, tol::Real, accept::A,
        scratch::Vector{Vector{Tuple{Float64, Int}}} = tree.scratch,
    )::Nothing where {F, T, M, A}
    return tree_foreach_in_radius!(f, tree, 1, v, Float64(tol), 1, accept, scratch)
end

function tree_foreach_in_radius!(
        f::F, tree::VoronoiTree{T, M}, u::Int, v, tol::Float64, depth::Int,
        accept::A, scratch::Vector{Vector{Tuple{Float64, Int}}},
    )::Nothing where {F, T, M, A}
    n = Int(@inbounds tree.node_len[u])
    n == 0 && return nothing

    cap = tree.cap
    slab_idx, col_base = vt_slab_col(u, cap)
    slab = @inbounds tree.slabs[slab_idx]
    slot_base = (u - 1) * cap
    triangle_inequality = tree.triangle_inequality
    distances = scratch_at(scratch, cap, depth)
    compute_distances!(distances, tree.distance, slab, col_base, n, v)
    dmin = Inf
    @inbounds for i in 1:n
        dᵢ = first(distances[i])
        if dᵢ < tol && accept(view(slab, :, col_base + i), dᵢ)
            f(tree.ids[slot_base + i])
        end
        if dᵢ < dmin
            dmin = dᵢ
        end
    end
    n < cap && return nothing
    @inbounds for i in 1:n
        dᵢ = first(distances[i])
        c = Int(tree.children[slot_base + i])
        if c != 0 && (!triangle_inequality || isinf(tol) || !(dᵢ - dmin > 2tol))
            tree_foreach_in_radius!(f, tree, c, v, tol, depth + 1, accept, scratch)
        end
    end
    return nothing
end

function tree_search_in_radius!(
        tree::VoronoiTree{T, M}, u::Int, v, tol::Float64, depth::Int,
        accept::A, scratch::Vector{Vector{Tuple{Float64, Int}}},
    )::Int where {T, M, A}
    n = Int(@inbounds tree.node_len[u])
    n == 0 && return 0

    cap = tree.cap
    slab_idx, col_base = vt_slab_col(u, cap)
    slab = @inbounds tree.slabs[slab_idx]
    slot_base = (u - 1) * cap
    triangle_inequality = tree.triangle_inequality

    # Track the three smallest distances under `isless` (consistent with `lt_first`
    # across finite, `Inf`, and `NaN` distances, with slot `0` as sentinel).
    m₁ = m₂ = m₃ = (NaN, 0)
    distances = scratch_at(scratch, cap, depth)
    compute_distances!(distances, tree.distance, slab, col_base, n, v)
    @inbounds for i in 1:n
        dᵢ = first(distances[i])
        if dᵢ < tol && accept(view(slab, :, col_base + i), dᵢ)
            return tree.ids[slot_base + i]
        end
        if last(m₁) == 0 || isless(dᵢ, first(m₁))
            m₃ = m₂
            m₂ = m₁
            m₁ = (dᵢ, i)
        elseif last(m₂) == 0 || isless(dᵢ, first(m₂))
            m₃ = m₂
            m₂ = (dᵢ, i)
        elseif last(m₃) == 0 || isless(dᵢ, first(m₃))
            m₃ = (dᵢ, i)
        end
    end

    # Nodes only acquire children once full (`n == cap`).
    n < cap && return 0

    c₁ = Int(@inbounds tree.children[slot_base + last(m₁)])
    if c₁ != 0
        retid = tree_search_in_radius!(tree, c₁, v, tol, depth + 1, accept, scratch)
        iszero(retid) || return retid
    end

    last(m₂) == 0 && return 0
    if triangle_inequality && !isinf(tol) && m₂[1] - m₁[1] > 2tol
        return 0
    end

    c₂ = Int(@inbounds tree.children[slot_base + last(m₂)])
    if c₂ != 0
        retid = tree_search_in_radius!(tree, c₂, v, tol, depth + 1, accept, scratch)
        iszero(retid) || return retid
    end

    last(m₃) == 0 && return 0
    if triangle_inequality && !isinf(tol) && m₃[1] - m₁[1] > 2tol
        return 0
    end

    c₃ = Int(@inbounds tree.children[slot_base + last(m₃)])
    if c₃ != 0
        retid = tree_search_in_radius!(tree, c₃, v, tol, depth + 1, accept, scratch)
        iszero(retid) || return retid
    end

    # Child recursions used deeper scratch buffers, so this node's distances are
    # still intact.
    insertion_sort!(distances, 1, n, lt_first)

    for k in 4:n
        dᵢ, i = @inbounds distances[k]
        if !triangle_inequality || isinf(tol) || !(dᵢ - m₁[1] > 2tol)
            c = Int(@inbounds tree.children[slot_base + i])
            if c != 0
                retid = tree_search_in_radius!(tree, c, v, tol, depth + 1, accept, scratch)
                iszero(retid) || return retid
            end
        else
            break
        end
    end

    return 0
end

# Combined search and primary-spine insertion site discovery in one traversal:
# returns `(found_id, target_node, target_slot, leaf_depth)` where `target_slot == 0`
# means `target_node` has spare capacity, and `target_slot > 0` means attach a new
# child at `children[(target_node - 1) * cap + target_slot]`.
function tree_search_and_locate!(
        tree::VoronoiTree{T, M}, u::Int, v, tol::Float64, depth::Int,
        accept::A, scratch::Vector{Vector{Tuple{Float64, Int}}},
    )::Tuple{Int, Int32, Int32, Int} where {T, M, A}
    n = Int(@inbounds tree.node_len[u])
    n == 0 && return (0, Int32(u), Int32(0), depth)

    cap = tree.cap
    slab_idx, col_base = vt_slab_col(u, cap)
    slab = @inbounds tree.slabs[slab_idx]
    slot_base = (u - 1) * cap
    triangle_inequality = tree.triangle_inequality

    m₁ = m₂ = m₃ = (NaN, 0)
    distances = scratch_at(scratch, cap, depth)
    compute_distances!(distances, tree.distance, slab, col_base, n, v)
    @inbounds for i in 1:n
        dᵢ = first(distances[i])
        if dᵢ < tol && accept(view(slab, :, col_base + i), dᵢ)
            return (tree.ids[slot_base + i], Int32(0), Int32(0), 0)
        end
        if last(m₁) == 0 || isless(dᵢ, first(m₁))
            m₃ = m₂
            m₂ = m₁
            m₁ = (dᵢ, i)
        elseif last(m₂) == 0 || isless(dᵢ, first(m₂))
            m₃ = m₂
            m₂ = (dᵢ, i)
        elseif last(m₃) == 0 || isless(dᵢ, first(m₃))
            m₃ = (dᵢ, i)
        end
    end

    n < cap && return (0, Int32(u), Int32(0), depth)

    c₁ = Int(@inbounds tree.children[slot_base + last(m₁)])
    if c₁ == 0
        target_node = Int32(u)
        target_slot = Int32(last(m₁))
        leaf_depth = depth + 1
    else
        retid, target_node, target_slot, leaf_depth = tree_search_and_locate!(
            tree, c₁, v, tol, depth + 1, accept, scratch,
        )
        iszero(retid) || return (retid, Int32(0), Int32(0), 0)
    end

    last(m₂) == 0 && return (0, target_node, target_slot, leaf_depth)
    if triangle_inequality && !isinf(tol) && m₂[1] - m₁[1] > 2tol
        return (0, target_node, target_slot, leaf_depth)
    end

    c₂ = Int(@inbounds tree.children[slot_base + last(m₂)])
    if c₂ != 0
        retid = tree_search_in_radius!(tree, c₂, v, tol, depth + 1, accept, scratch)
        iszero(retid) || return (retid, Int32(0), Int32(0), 0)
    end

    last(m₃) == 0 && return (0, target_node, target_slot, leaf_depth)
    if triangle_inequality && !isinf(tol) && m₃[1] - m₁[1] > 2tol
        return (0, target_node, target_slot, leaf_depth)
    end

    c₃ = Int(@inbounds tree.children[slot_base + last(m₃)])
    if c₃ != 0
        retid = tree_search_in_radius!(tree, c₃, v, tol, depth + 1, accept, scratch)
        iszero(retid) || return (retid, Int32(0), Int32(0), 0)
    end

    insertion_sort!(distances, 1, n, lt_first)

    for k in 4:n
        dᵢ, i = @inbounds distances[k]
        if !triangle_inequality || isinf(tol) || !(dᵢ - m₁[1] > 2tol)
            c = Int(@inbounds tree.children[slot_base + i])
            if c != 0
                retid = tree_search_in_radius!(tree, c, v, tol, depth + 1, accept, scratch)
                iszero(retid) || return (retid, Int32(0), Int32(0), 0)
            end
        else
            break
        end
    end

    return (0, target_node, target_slot, leaf_depth)
end

@inline function commit_at_site!(
        tree::VoronoiTree{T, M}, target_node::Int32, target_slot::Int32,
        leaf_depth::Int, v::AbstractVector, id::Int,
    )::Nothing where {T, M}
    u = Int(target_node)
    leaf = u
    if target_slot == Int32(0)
        k = Int(@inbounds (tree.node_len[u] += Int32(1)))
        write_vt_slot!(tree, u, k, v, id)
    else
        child = alloc_vt_node!(tree)
        @inbounds tree.children[(u - 1) * tree.cap + Int(target_slot)] = child
        cu = Int(child)
        @inbounds begin
            tree.parent[cu] = target_node
            tree.node_len[cu] = Int32(1)
            tree.node_size[cu] = Int32(1)
        end
        write_vt_slot!(tree, cu, 1, v, id)
        leaf = cu
    end
    p = u
    @inbounds while p != 0
        tree.node_size[p] += Int32(1)
        p = Int(tree.parent[p])
    end
    tree.nentries += 1
    if leaf_depth > tree.max_depth
        tree.max_depth = leaf_depth
    end
    maybe_rebalance!(tree, leaf, leaf_depth)
    return nothing
end

function find_or_insert!(
        tree::VoronoiTree{T, M}, v::AbstractVector, id::Int, tol::Float64, accept::A,
    )::Tuple{Int, Bool} where {T, M, A}
    found_id, target_node, target_slot, leaf_depth = tree_search_and_locate!(
        tree, 1, v, tol, 1, accept, tree.scratch,
    )
    iszero(found_id) || return (found_id, false)
    commit_at_site!(tree, target_node, target_slot, leaf_depth, v, id)
    return (id, true)
end

function Base.insert!(tree::VoronoiTree{T, M}, v::AbstractVector, id::Int) where {T, M}
    leaf, depth = insert_point!(tree, 1, v, id, 1)
    tree.nentries += 1
    if depth > tree.max_depth
        tree.max_depth = depth
    end
    maybe_rebalance!(tree, leaf, depth)
    return tree
end

function insert_point!(
        tree::VoronoiTree{T, M}, u::Int, v, id::Int, depth::Int,
    )::Tuple{Int, Int} where {T, M}
    cap = tree.cap
    while true
        @inbounds tree.node_size[u] += Int32(1)
        n = Int(@inbounds tree.node_len[u])
        if n < cap
            k = n + 1
            @inbounds tree.node_len[u] = Int32(k)
            write_vt_slot!(tree, u, k, v, id)
            return (u, depth)
        end

        slab_idx, col_base = vt_slab_col(u, cap)
        slab = @inbounds tree.slabs[slab_idx]
        distances = scratch_at(tree.scratch, cap, depth)
        compute_distances!(distances, tree.distance, slab, col_base, n, v)
        dmin, minᵢ = @inbounds distances[1]
        @inbounds for j in 2:n
            dⱼ = first(distances[j])
            if isless(dⱼ, dmin)
                dmin, minᵢ = dⱼ, j
            end
        end

        slot = (u - 1) * cap + minᵢ
        c = Int(@inbounds tree.children[slot])
        if c == 0
            child = alloc_vt_node!(tree)
            @inbounds tree.children[slot] = child
            cu = Int(child)
            @inbounds begin
                tree.parent[cu] = Int32(u)
                tree.node_len[cu] = Int32(1)
                tree.node_size[cu] = Int32(1)
            end
            write_vt_slot!(tree, cu, 1, v, id)
            return (cu, depth + 1)
        end
        u = c
        depth += 1
    end
    return
end

@inline function vt_depth_limit(tree::VoronoiTree)::Int
    return max(24, 4 * ceil(Int, log(max(tree.cap, 2), max(tree.nentries, tree.cap))))
end

@inline function maybe_rebalance!(tree::VoronoiTree, leaf::Int, depth::Int)::Nothing
    if depth > 24 && tree.nentries >= 32 * tree.cap && tree.nentries >= tree.next_rebalance_n
        limit = vt_depth_limit(tree)
        depth > limit && rebalance_path!(tree, leaf, depth, limit)
    end
    return nothing
end

function collect_subtree_nodes!(
        nodes::Vector{Int32}, tree::VoronoiTree, root::Int,
    )::Int
    stack = Int32[Int32(root)]
    count = 0
    cap = tree.cap
    @inbounds while !isempty(stack)
        u = pop!(stack)
        push!(nodes, u)
        len = Int(tree.node_len[u])
        count += len
        len < cap && continue
        slot_base = (Int(u) - 1) * cap
        for j in 1:len
            c = tree.children[slot_base + j]
            c != Int32(0) && push!(stack, c)
        end
    end
    return count
end

function shuffle_perm!(perm::Vector{Int}, seed::UInt64)::Nothing
    rng = Random.Xoshiro(seed)
    @inbounds for i in length(perm):-1:2
        j = rand(rng, 1:i)
        perm[i], perm[j] = perm[j], perm[i]
    end
    return nothing
end

# Scapegoat subtree rebalance: walk parent pointers from `leaf` to find the highest
# α-unbalanced ancestor (α = 3/4), rebuild that subtree with a shuffled permutation, and
# back off geometrically if even a full rebuild cannot reduce depth (e.g., coincident points).
@noinline function rebalance_path!(
        tree::VoronoiTree{T, M}, leaf::Int, leaf_depth::Int, limit::Int,
    )::Nothing where {T, M}
    scapegoat = 0
    sg_depth = 0
    child = leaf
    u = Int(@inbounds tree.parent[child])
    d_cur = leaf_depth - 1
    @inbounds while u != 0
        if 4 * Int(tree.node_size[child]) > 3 * Int(tree.node_size[u])
            scapegoat = u
            sg_depth = d_cur
        end
        child = u
        u = Int(tree.parent[u])
        d_cur -= 1
    end

    if scapegoat == 0 || scapegoat == 1
        rebalance_full!(tree, limit)
        return nothing
    end

    cap = tree.cap
    sub_root = scapegoat
    sg_parent = @inbounds tree.parent[sub_root]
    nodes = Int32[]
    sub_n = collect_subtree_nodes!(nodes, tree, sub_root)
    if sub_n < 2 * cap
        rebalance_full!(tree, limit)
        return nothing
    end

    d = tree.d
    pts = Matrix{T}(undef, d, sub_n)
    saved_ids = Vector{Int}(undef, sub_n)
    pos = 0
    @inbounds for nu in nodes
        ui = Int(nu)
        len = Int(tree.node_len[ui])
        slab_idx, col_base = vt_slab_col(ui, cap)
        slab = tree.slabs[slab_idx]
        slot_base = (ui - 1) * cap
        for j in 1:len
            pos += 1
            saved_ids[pos] = tree.ids[slot_base + j]
            col = col_base + j
            for r in 1:d
                pts[r, pos] = slab[r, col]
            end
        end
    end

    # Reuse `sub_root` as the rebuilt root and return all other collected nodes to the free list.
    reset_vt_node!(tree, sub_root)
    @inbounds tree.parent[sub_root] = sg_parent
    for nu in nodes
        Int(nu) != sub_root && push!(tree.free_nodes, nu)
    end
    perm = collect(1:sub_n)
    shuffle_perm!(perm, 0x517cc1b727220a95 ⊻ UInt64(sub_root) ⊻ UInt64(sub_n))
    max_sub_depth = sg_depth
    @inbounds for k in 1:sub_n
        idx = perm[k]
        _, d_ins = insert_point!(tree, sub_root, view(pts, :, idx), saved_ids[idx], sg_depth)
        d_ins > max_sub_depth && (max_sub_depth = d_ins)
    end

    if max_sub_depth > limit
        rebalance_full!(tree, limit)
    end
    return nothing
end

@noinline function rebalance_full!(tree::VoronoiTree{T, M}, limit::Int)::Nothing where {T, M}
    N = tree.nentries
    d = tree.d
    cap = tree.cap
    nodes = Int32[]
    collect_subtree_nodes!(nodes, tree, 1)
    pts = Matrix{T}(undef, d, N)
    saved_ids = Vector{Int}(undef, N)
    pos = 0
    @inbounds for nu in nodes
        ui = Int(nu)
        len = Int(tree.node_len[ui])
        len == 0 && continue
        slab_idx, col_base = vt_slab_col(ui, cap)
        slab = tree.slabs[slab_idx]
        slot_base = (ui - 1) * cap
        for j in 1:len
            pos += 1
            saved_ids[pos] = tree.ids[slot_base + j]
            col = col_base + j
            for r in 1:d
                pts[r, pos] = slab[r, col]
            end
        end
    end
    empty!(tree)
    perm = collect(1:N)
    shuffle_perm!(perm, 0x517cc1b727220a95 ⊻ UInt64(N))
    @inbounds for k in 1:N
        idx = perm[k]
        _, depth = insert_point!(tree, 1, view(pts, :, idx), saved_ids[idx], 1)
        tree.nentries += 1
        depth > tree.max_depth && (tree.max_depth = depth)
    end
    if tree.max_depth > limit
        # Irreducible degeneracy (e.g., many coincident points): back off geometrically
        # so total rebuild work stays O(N log N).
        tree.next_rebalance_n = max(2 * N, N + 32 * cap)
    end
    return nothing
end

function identifiers!(ids::Vector{Int}, tree::VoronoiTree, u::Int)::Vector{Int}
    n = Int(@inbounds tree.node_len[u])
    cap = tree.cap
    slot_base = (u - 1) * cap
    for i in 1:n
        push!(ids, @inbounds tree.ids[slot_base + i])
        c = Int(@inbounds tree.children[slot_base + i])
        c != 0 && identifiers!(ids, tree, c)
    end
    return ids
end

Base.collect(tree::VoronoiTree) = identifiers!(Int[], tree, 1)
