# The generators of a symmetry group and the cap on the orbits they generate.
"""
    GroupActions()
    GroupActions(actions, max_orbit_size = 10_000)

Normalized tuple of symmetry-group action callables together with `max_orbit_size`,
used to expand orbits of solutions during monodromy or clustering. `GroupActions()`
holds no actions (`isempty(ga) == true`); passing an existing `GroupActions` returns
it unchanged.
"""
struct GroupActions{T <: Tuple}
    generators::T
    max_orbit_size::Int
    function GroupActions{T}(generators::T, max_orbit_size::Int) where {T <: Tuple}
        return new{T}(generators, max_orbit_size)
    end
end

const DEFAULT_MAX_ORBIT_SIZE = 10_000

function check_generators(::Tuple{})::Nothing
    return nothing
end
function check_generators(generators::Tuple)::Nothing
    g = first(generators)
    if g isa AbstractArray || g isa Number || g isa AbstractString || g isa Symbol
        throw(
            ArgumentError(
                "pass `group_actions` as a function or a tuple of functions, got $(typeof(g)).",
            ),
        )
    end
    return check_generators(Base.tail(generators))
end

generator_tuple(actions::Tuple)::Tuple = actions
generator_tuple(action)::Tuple = (action,)

GroupActions()::GroupActions{Tuple{}} = GroupActions{Tuple{}}((), DEFAULT_MAX_ORBIT_SIZE)
GroupActions(ga::GroupActions, ::Integer = DEFAULT_MAX_ORBIT_SIZE)::GroupActions = ga
function GroupActions(actions, max_orbit_size::Integer = DEFAULT_MAX_ORBIT_SIZE)::GroupActions
    max_orbit_size >= 1 || throw(
        ArgumentError("`max_orbit_size` must be at least 1, got $max_orbit_size."),
    )
    gens = generator_tuple(actions)
    check_generators(gens)
    return GroupActions{typeof(gens)}(gens, Int(max_orbit_size))
end

Base.isempty(::GroupActions{Tuple{}})::Bool = true
Base.isempty(::GroupActions)::Bool = false

# Recursing over the tuple keeps each generator call statically dispatched.
@inline foreach_generator(f::F, ::Tuple{}, x) where {F} = nothing
@inline function foreach_generator(f::F, generators::Tuple, x) where {F}
    f(first(generators)(x))
    return foreach_generator(f, Base.tail(generators), x)
end

# Lists the orbit of `x`, `x` first, by closing it under the generators. An image is
# moved onto `chart` when that is not empty, dropped when it is not finite, and a
# repeat when it matches a listed point by the rule of `clusters`.
function list_orbit!(
        out::Vector{Vector{ComplexF64}}, A::GroupActions, x::AbstractVector,
        chart::AffineChart, distance::D, atol::Float64, rtol::Float64,
    )::Vector{Vector{ComplexF64}} where {D}
    empty!(out)
    n = length(x)
    push!(out, Vector{ComplexF64}(x))
    (!isempty(A) && all(isfinite, x)) || return out
    return list_orbit_with_scratch!(
        out, A, chart, atol, rtol,
        VoronoiTree{ComplexF64}(n; distance), zeros(ComplexF64, n),
    )
end

function list_orbit!(
        out::Vector{Vector{ComplexF64}}, A::GroupActions, x::AbstractVector,
        chart::AffineChart, tree::VT, zero_vec::Vector{ComplexF64},
        atol::Float64, rtol::Float64,
    )::Vector{Vector{ComplexF64}} where {VT}
    empty!(out)
    push!(out, Vector{ComplexF64}(x))
    (!isempty(A) && all(isfinite, x)) || return out
    length(tree) > 0 && empty!(tree)
    return list_orbit_with_scratch!(out, A, chart, atol, rtol, tree, zero_vec)
end

function list_orbit_with_scratch!(
        out::Vector{Vector{ComplexF64}}, A::GroupActions,
        chart::AffineChart, atol::Float64, rtol::Float64,
        tree::VT, zero_vec::Vector{ComplexF64},
    )::Vector{Vector{ComplexF64}} where {VT}
    n = length(zero_vec)
    insert!(tree, first(out), 1)
    i = 1
    while i <= length(out)
        foreach_generator(A.generators, out[i]) do image
            image isa AbstractVector{<:Number} || throw(
                ArgumentError(
                    "a function of `group_actions` must map a point to a point, but it " *
                        "returned a $(typeof(image)); pass one function per generator.",
                ),
            )
            length(image) == n || throw(
                ArgumentError(
                    "a function of `group_actions` mapped a point of length $n to one " *
                        "of length $(length(image)).",
                ),
            )
            w = Vector{ComplexF64}(image)
            all(isfinite, w) || return
            # An image orthogonal to the chart has no point on it.
            if !isempty(chart)
                chart_nonorthogonal(w, chart) || return
                on_chart!(w, chart)
                all(isfinite, w) || return
            end
            iszero(find_match(tree, w, atol, rtol, zero_vec)) || return
            length(out) < A.max_orbit_size || throw(
                ArgumentError(
                    "`group_actions` generate an orbit of more than $(A.max_orbit_size) " *
                        "points; pass generators of a finite group, or raise " *
                        "`max_orbit_size`.",
                ),
            )
            push!(out, w)
            insert!(tree, w, length(out))
        end
        i += 1
    end
    return out
end

"""
    orbit(x; group_actions, distance = InfNorm(), max_orbit_size = 10_000,
          atol = 1e-14, rtol = 1e-8) -> Vector{Vector{ComplexF64}}

The orbit of the point `x` under the group generated by `group_actions`, `x` first.
`group_actions` is one function or a tuple of functions, each mapping a point to a
point; the group is their closure under composition, so pass generators (two
transpositions for a symmetric group), not every element. An image that is not finite
is dropped, and one that matches a listed point by the rule of [`clusters`](@ref) is a
repeat. An orbit of more than `max_orbit_size` points is an `ArgumentError`.

This lists every solution from the representatives a symmetric run returns:

```julia
julia> swap(s) = [s[2], s[1]];

julia> orbit([1, 2]; group_actions = swap)
2-element Vector{Vector{ComplexF64}}:
 [1.0 + 0.0im, 2.0 + 0.0im]
 [2.0 + 0.0im, 1.0 + 0.0im]
```
"""
function orbit(
        x::AbstractVector{<:Number};
        group_actions,
        distance = InfNorm(),
        max_orbit_size::Integer = DEFAULT_MAX_ORBIT_SIZE,
        atol::Real = DEFAULT_CLUSTER_ATOL,
        rtol::Real = DEFAULT_CLUSTER_RTOL,
    )::Vector{Vector{ComplexF64}}
    check_option(0 <= atol < Inf, :atol, atol, "non-negative and finite")
    check_option(0 <= rtol < Inf, :rtol, rtol, "non-negative and finite")
    all(isfinite, x) || throw(ArgumentError("`orbit` requires finite coordinates."))
    A = GroupActions(group_actions, max_orbit_size)
    return list_orbit!(
        Vector{ComplexF64}[], A, x, AffineChart(), distance, Float64(atol), Float64(rtol),
    )
end
