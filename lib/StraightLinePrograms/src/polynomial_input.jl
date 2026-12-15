# Canonical order is creation order, which DynamicPolynomials exposes as the reverse
# of `isless`.
@inline function lt_variable(a, b)
    if applicable(isless, a, b)
        return isless(b, a)
    end
    return string(Symbol(a)) < string(Symbol(b))
end

function append_unique!(
        acc::Vector{V}, seen::Set{V}, items::AbstractVector,
    )::Vector{V} where {V}
    for v in items
        v in seen && continue
        push!(seen, v)
        push!(acc, v)
    end
    return acc
end

@inline empty_poly_vars(p::MP.RationalPoly) = empty(MP.variables(numerator(p)))
@inline empty_poly_vars(p) = empty(MP.variables(p))

# `MP.variables` is undefined on `MP.RationalPoly`.
@inline function collect_poly_vars!(all_vars, seen, p::MP.RationalPoly)
    append_unique!(all_vars, seen, MP.variables(numerator(p)))
    return append_unique!(all_vars, seen, MP.variables(denominator(p)))
end
@inline collect_poly_vars!(all_vars, seen, p) = append_unique!(all_vars, seen, MP.variables(p))

default_variables(
    exprs::AbstractVector{Expression}, parameters::AbstractVector,
)::Vector{Expression} = variables(exprs; parameters = as_variables(parameters))

# Converting to `Expression` variables matches `parameters` by name whether they arrive as
# MultivariatePolynomials variables or as `Expression`s.
@noinline function default_variables(
        polys::AbstractVector, parameters::AbstractVector,
    )::Vector{Expression}
    Base.@nospecialize polys parameters
    isempty(polys) && return Expression[]
    all_vars = empty_poly_vars(first(polys))
    seen = Set(all_vars)
    for p in polys
        collect_poly_vars!(all_vars, seen, p)
    end
    stable_sort!(all_vars, lt_variable)
    vars = as_variables(all_vars)
    isempty(parameters) && return vars
    param_set = Set{Expression}(as_variables(parameters))
    filter!(v -> !(v in param_set), vars)
    return vars
end

"""
    as_variables(vars) -> Vector{Expression}

`vars` as [`Expression`](@ref) variables, converting MultivariatePolynomials variables by name.
"""
function as_variables(vars::AbstractVector)::Vector{Expression}
    Base.@nospecialize vars
    out = Vector{Expression}(undef, length(vars))
    for (i, v) in enumerate(vars)
        out[i] = v isa Expression ? v : polynomial_variable(v)
    end
    return out
end

as_variables(vars::Vector{Expression})::Vector{Expression} = vars

"""
    as_expressions(polys) -> Vector{Expression}

`polys`, MultivariatePolynomials polynomials or [`Expression`](@ref)s, converted to `Expression`s.
"""
function as_expressions(polys::AbstractVector)::Vector{Expression}
    Base.@nospecialize polys
    out = Vector{Expression}(undef, length(polys))
    for (i, p) in enumerate(polys)
        out[i] = convert(Expression, p)
    end
    return out
end
