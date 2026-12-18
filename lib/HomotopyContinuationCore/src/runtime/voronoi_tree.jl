mutable struct VTNode{T}
    nentries::Int
    const values::Matrix{T}
    const ids::Vector{Int}
    const children::Vector{VTNode{T}}
end

function VTNode{T}(d::Int, capacity::Int) where {T}
    return VTNode{T}(
        0,
        Matrix{T}(undef, d, capacity),
        Vector{Int}(undef, capacity),
        Vector{VTNode{T}}(undef, capacity),
    )
end

function VTNode{T}(v::AbstractVector, id::Int, capacity::Int) where {T}
    node = VTNode{T}(length(v), capacity)
    node.nentries = 1
    node.values[:, 1] .= v
    node.ids[1] = id
    return node
end

Base.length(node::VTNode) = node.nentries
Base.isempty(node::VTNode) = length(node) == 0
capacity(node::VTNode) = length(node.children)

mutable struct VoronoiTree{T, M}
    root::VTNode{T}
    nentries::Int
    const distance::M
    const scratch::Vector{Vector{Tuple{Float64, Int}}}
    const triangle_inequality::Bool
end

function VoronoiTree{T}(
        d::Int;
        distance = InfNorm(),
        capacity::Int = 8,
    ) where {T}
    root = VTNode{T}(d, capacity)
    scratch = [Vector{Tuple{Float64, Int}}(undef, capacity)]
    return VoronoiTree{T, typeof(distance)}(
        root, 0, distance, scratch, satisfies_triangle_inequality(distance),
    )
end

Base.length(tree::VoronoiTree) = tree.nentries
Base.broadcastable(tree::VoronoiTree) = Ref(tree)

function Base.empty!(tree::VoronoiTree{T, M}) where {T, M}
    tree.root = VTNode{T}(size(tree.root.values, 1), capacity(tree.root))
    tree.nentries = 0
    return tree
end

@inline function scratch_at(tree::VoronoiTree, depth::Int)::Vector{Tuple{Float64, Int}}
    while length(tree.scratch) < depth
        push!(tree.scratch, Vector{Tuple{Float64, Int}}(undef, capacity(tree.root)))
    end
    return @inbounds tree.scratch[depth]
end

lt_first(a::Tuple{Float64, Int}, b::Tuple{Float64, Int})::Bool = isless(first(a), first(b))

function compute_distances!(
        distances::Vector{Tuple{Float64, Int}}, tree::VoronoiTree, node::VTNode, x,
    )::Nothing
    for j in 1:length(node)
        distances[j] = (tree.distance(x, view(node.values, :, j)), j)
    end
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
    return tree_search_in_radius!(tree, tree.root, v, Float64(tol), 1, accept_any)
end

accept_any(_, _)::Bool = true

# The first point within `tol` of `v` that `accept(point, distance)` takes, so that a
# rule finer than the distance decides among the candidates the radius lets through.
function search_in_radius(
        tree::VoronoiTree{T, M}, v::AbstractVector, tol::Real, accept::A,
    )::Int where {T, M, A}
    return tree_search_in_radius!(tree, tree.root, v, Float64(tol), 1, accept)
end

function foreach_in_radius(
        f::F, tree::VoronoiTree{T, M}, v::AbstractVector, tol::Real, accept::A,
    )::Nothing where {F, T, M, A}
    return tree_foreach_in_radius!(f, tree, tree.root, v, Float64(tol), 1, accept)
end

function tree_foreach_in_radius!(
        f::F, tree::VoronoiTree{T, M}, node::VTNode{T}, v, tol::Float64, depth::Int,
        accept::A,
    )::Nothing where {F, T, M, A}
    !isempty(node) || return nothing

    n = length(node)
    triangle_inequality = tree.triangle_inequality
    distances = scratch_at(tree, depth)
    compute_distances!(distances, tree, node, v)
    dmin = Inf
    for i in 1:n
        dᵢ = first(distances[i])
        if dᵢ < tol && accept(view(node.values, :, i), dᵢ)
            f(node.ids[i])
        end
        if dᵢ < dmin
            dmin = dᵢ
        end
    end
    for i in 1:n
        dᵢ = first(distances[i])
        if (!triangle_inequality || isinf(tol) || dᵢ - dmin <= 2tol) &&
                isassigned(node.children, i)
            tree_foreach_in_radius!(f, tree, node.children[i], v, tol, depth + 1, accept)
        end
    end
    return nothing
end

function tree_search_in_radius!(
        tree::VoronoiTree{T, M}, node::VTNode{T}, v, tol::Float64, depth::Int,
        accept::A,
    )::Int where {T, M, A}
    !isempty(node) || return 0

    n = length(node)
    triangle_inequality = tree.triangle_inequality

    # With the triangle inequality only children with dᵢ - d_min < 2 tol can hold
    # the point.
    m₁ = m₂ = m₃ = (Inf, 1)
    distances = scratch_at(tree, depth)
    compute_distances!(distances, tree, node, v)
    for i in 1:n
        dᵢ = first(distances[i])
        if dᵢ < tol && accept(view(node.values, :, i), dᵢ)
            return node.ids[i]
        end
        if dᵢ < first(m₁)
            m₃ = m₂
            m₂ = m₁
            m₁ = (dᵢ, i)
        elseif dᵢ < first(m₂)
            m₃ = m₂
            m₂ = (dᵢ, i)
        elseif dᵢ < first(m₃)
            m₃ = (dᵢ, i)
        end
    end

    if isassigned(node.children, last(m₁))
        retid = tree_search_in_radius!(tree, node.children[last(m₁)], v, tol, depth + 1, accept)
        iszero(retid) || return retid
    end

    if m₂[1] - m₁[1] > 2tol && triangle_inequality
        return 0
    end

    if isassigned(node.children, last(m₂))
        retid = tree_search_in_radius!(tree, node.children[last(m₂)], v, tol, depth + 1, accept)
        iszero(retid) || return retid
    end

    if m₃[1] - m₁[1] > 2tol && triangle_inequality
        return 0
    end

    if isassigned(node.children, last(m₃))
        retid = tree_search_in_radius!(tree, node.children[last(m₃)], v, tol, depth + 1, accept)
        iszero(retid) || return retid
    end

    # Child recursions used deeper scratch buffers, so this node's distances are
    # still intact.
    insertion_sort!(distances, 1, n, lt_first)

    for k in 4:n
        dᵢ, i = distances[k]
        if dᵢ - m₁[1] < 2tol || !triangle_inequality
            if isassigned(node.children, i)
                retid = tree_search_in_radius!(tree, node.children[i], v, tol, depth + 1, accept)
                iszero(retid) || return retid
            end
        else
            break
        end
    end

    return 0
end

function Base.insert!(tree::VoronoiTree{T, M}, v::AbstractVector, id::Int) where {T, M}
    insert_point!(tree, tree.root, v, id, 1)
    tree.nentries += 1
    return tree
end

function insert_point!(
        tree::VoronoiTree{T, M}, node::VTNode{T}, v, id::Int, depth::Int,
    )::Nothing where {T, M}
    if length(node) < capacity(node)
        k = (node.nentries += 1)
        node.values[:, k] .= v
        node.ids[k] = id
        return nothing
    end

    distances = scratch_at(tree, depth)
    compute_distances!(distances, tree, node, v)
    dmin, minᵢ = distances[1]
    for j in 2:length(node)
        dⱼ = first(distances[j])
        if dⱼ < dmin || (isnan(dmin) && !isnan(dⱼ))
            dmin, minᵢ = dⱼ, j
        end
    end

    if !isassigned(node.children, minᵢ)
        node.children[minᵢ] = VTNode{T}(v, id, capacity(node))
    else
        insert_point!(tree, node.children[minᵢ], v, id, depth + 1)
    end

    return nothing
end

function identifiers!(ids::Vector{Int}, node::VTNode)::Vector{Int}
    for i in 1:length(node)
        push!(ids, node.ids[i])
        if isassigned(node.children, i)
            identifiers!(ids, node.children[i])
        end
    end
    return ids
end

Base.collect(tree::VoronoiTree) = identifiers!(Int[], tree.root)
