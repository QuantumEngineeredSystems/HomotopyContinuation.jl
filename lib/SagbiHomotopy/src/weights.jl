# Weight evaluations, initial forms, leading monomials, and weight deformations.
#
# Convention (min-convention, matching the SAGBI homotopy literature):
# Given weight vector w in Z^n, the initial form in_w(f) consists of all terms
# c_alpha x^alpha minimizing <w, alpha>. The weight deformation is
#     f_t^w(x) = sum_alpha c_alpha * t^(<w, alpha> - min_beta <w, beta>) * x^alpha,
# so f_0^w(x) = in_w(f)(x) and f_1^w(x) = f(x).

"""
    weighted_degree(exponent::AbstractVector{<:Integer}, weight::AbstractVector{<:Integer}) -> Int

Return the inner product `<exponent, weight>`.
"""
function weighted_degree(
        exponent::AbstractVector{<:Integer}, weight::AbstractVector{<:Integer},
    )::Int
    length(exponent) == length(weight) || throw(
        ArgumentError(
            "exponent length ($(length(exponent))) does not match weight length ($(length(weight))).",
        ),
    )
    s = 0
    @inbounds for i in eachindex(exponent, weight)
        s += Int(exponent[i]) * Int(weight[i])
    end
    return s
end

function check_weight_length(vars::AbstractVector{Expression}, weight::AbstractVector{<:Integer})::Nothing
    length(vars) == length(weight) || throw(
        ArgumentError(
            "weight length ($(length(weight))) does not match number of variables ($(length(vars))).",
        ),
    )
    return nothing
end

function monomial_expression(vars::Vector{Expression}, exp_col::AbstractVector{<:Integer})::Expression
    acc = Expression(1)
    first_factor = true
    @inbounds for j in eachindex(vars)
        e = Int(exp_col[j])
        e == 0 && continue
        term = e == 1 ? vars[j] : vars[j]^e
        if first_factor
            acc = term
            first_factor = false
        else
            acc = acc * term
        end
    end
    return acc
end

function polynomial_from_terms(
        vars::Vector{Expression}, E::Matrix{Int32}, C::Vector{ComplexF64}, indices::Vector{Int},
    )::Expression
    isempty(indices) && return Expression(0)
    acc = Expression(0)
    first_term = true
    for idx in indices
        c = C[idx]
        c_expr = isreal(c) ? Expression(real(c)) : Expression(c)
        m = monomial_expression(vars, @view E[:, idx])
        term = c == 1 ? m : (m == Expression(1) ? c_expr : c_expr * m)
        if first_term
            acc = term
            first_term = false
        else
            acc = acc + term
        end
    end
    return acc
end

"""
    initial_form(poly, vars, weight) -> Expression

Return the initial form `in_w(poly)` with respect to `weight` under the
min-convention (all terms minimizing `<weight, alpha>`).
"""
function initial_form(
        poly, vars::AbstractVector, weight::AbstractVector{<:Integer},
    )::Expression
    v = collect(Expression, as_variables(vars))
    check_weight_length(v, weight)
    p = convert(Expression, poly)
    E, C = exponents_coefficients(p, v)
    nterms = size(E, 2)
    nterms == 0 && return Expression(0)

    w = Int[Int(wi) for wi in weight]
    min_w = typemax(Int)
    min_idx = Int[]
    for j in 1:nterms
        d = weighted_degree(@view(E[:, j]), w)
        if d < min_w
            min_w = d
            empty!(min_idx)
            push!(min_idx, j)
        elseif d == min_w
            push!(min_idx, j)
        end
    end
    return polynomial_from_terms(v, E, C, min_idx)
end

"""
    is_monomial_initial(poly, vars, weight) -> Bool

Return `true` if `initial_form(poly, vars, weight)` is a single nonzero monomial.
"""
function is_monomial_initial(
        poly, vars::AbstractVector, weight::AbstractVector{<:Integer},
    )::Bool
    v = collect(Expression, as_variables(vars))
    check_weight_length(v, weight)
    p = convert(Expression, poly)
    E, _ = exponents_coefficients(p, v)
    nterms = size(E, 2)
    nterms == 0 && return false

    w = Int[Int(wi) for wi in weight]
    min_w = typemax(Int)
    count = 0
    for j in 1:nterms
        d = weighted_degree(@view(E[:, j]), w)
        if d < min_w
            min_w = d
            count = 1
        elseif d == min_w
            count += 1
        end
    end
    return count == 1
end

function leading_monomial_from_ec(
        E::Matrix{Int32}, C::Vector{ComplexF64}, v::Vector{Expression},
        w::Vector{Int}, p::Expression,
    )::Expression
    nterms = size(E, 2)
    nterms == 0 && throw(ArgumentError("zero polynomial has no leading monomial."))

    min_w = typemax(Int)
    min_idx = 0
    count = 0
    for j in 1:nterms
        d = weighted_degree(@view(E[:, j]), w)
        if d < min_w
            min_w = d
            min_idx = j
            count = 1
        elseif d == min_w
            count += 1
        end
    end
    count == 1 || throw(
        ArgumentError(
            "initial form of `$p` with respect to weight $w is not a monomial ($count tied terms).",
        ),
    )
    return polynomial_from_terms(v, E, C, [min_idx])
end

"""
    leading_monomial(poly, vars, weight) -> Expression

Return the unique `weight`-leading term of `poly` (minimizing `<weight, alpha>`).
Throws an `ArgumentError` if `poly` is zero or has multiple terms achieving the
minimum weight.
"""
function leading_monomial(
        poly, vars::AbstractVector, weight::AbstractVector{<:Integer},
    )::Expression
    v = collect(Expression, as_variables(vars))
    check_weight_length(v, weight)
    p = convert(Expression, poly)
    E, C = exponents_coefficients(p, v)
    w = Int[Int(wi) for wi in weight]
    return leading_monomial_from_ec(E, C, v, w, p)
end

function weight_deformation_from_ec(
        E::Matrix{Int32}, C::Vector{ComplexF64}, v::Vector{Expression},
        w::Vector{Int}, t::Expression,
    )::Expression
    nterms = size(E, 2)
    nterms == 0 && return Expression(0)

    degs = Vector{Int}(undef, nterms)
    min_w = typemax(Int)
    @inbounds for j in 1:nterms
        d = weighted_degree(@view(E[:, j]), w)
        degs[j] = d
        if d < min_w
            min_w = d
        end
    end

    acc = Expression(0)
    first_term = true
    for j in 1:nterms
        c = C[j]
        c_expr = isreal(c) ? Expression(real(c)) : Expression(c)
        m = monomial_expression(v, @view E[:, j])
        dt = degs[j] - min_w
        term = c == 1 ? m : (m == Expression(1) ? c_expr : c_expr * m)
        if dt > 0
            tpow = dt == 1 ? t : t^dt
            term = term == Expression(1) ? tpow : tpow * term
        end
        if first_term
            acc = term
            first_term = false
        else
            acc = acc + term
        end
    end
    return acc
end

"""
    weight_deformation(poly, vars, weight, t) -> Expression

Return the weight homogenization `poly_t^w` with parameter expression `t`:
`sum_alpha c_alpha * t^(<weight, alpha> - min_beta <weight, beta>) * x^alpha`.
Evaluating at `t = 0` yields `initial_form(poly, vars, weight)` and evaluating
at `t = 1` recovers `poly`.
"""
function weight_deformation(
        poly, vars::AbstractVector, weight::AbstractVector{<:Integer}, t::Expression,
    )::Expression
    v = collect(Expression, as_variables(vars))
    check_weight_length(v, weight)
    p = convert(Expression, poly)
    E, C = exponents_coefficients(p, v)
    w = Int[Int(wi) for wi in weight]
    return weight_deformation_from_ec(E, C, v, w, t)
end
