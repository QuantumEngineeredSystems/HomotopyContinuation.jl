expression_summands(e::SymExprT)::Vector{SymExprT} = @match e begin
    SymExpr.EAdd(args, _) => args::Vector{SymExprT}
    _ => SymExprT[e]
end

expression_factors(e::SymExprT)::Vector{SymExprT} = @match e begin
    SymExpr.EMul(args, _) => args::Vector{SymExprT}
    _ => SymExprT[e]
end

function split_expand_term(e::SymExprT)::Tuple{SymExprT, ExactConstant}
    v = expr_number(e)
    v.found && return ONE_NODE, v.val
    return split_coefficient(e)
end

function split_terms_vec(node::SymExprT)::Vector{Tuple{SymExprT, ExactConstant}}
    return @match node begin
        SymExpr.EAdd(args, _) => Tuple{SymExprT, ExactConstant}[split_expand_term(a) for a in args]
        _ => Tuple{SymExprT, ExactConstant}[split_expand_term(node)]
    end
end

function add_term_coeff!(
        out::Dict{SymExprT, ExactConstant}, base::SymExprT, c::ExactConstant,
    )::Nothing
    iszero(c) && return nothing
    old = get(out, base, ZERO_EXACT)
    new_c = exact_add(old, c)
    if iszero(new_c)
        delete!(out, base)
    else
        out[base] = new_c
    end
    return nothing
end

function has_add_factor(e::SymExprT)::Bool
    return @match e begin
        SymExpr.EMul(args, _) => begin
            @inbounds for a in args
                isa_variant(a, SymExpr.EAdd) && return true
            end
            false
        end
        _ => false
    end
end

function add_expanded_product!(
        out::Dict{SymExprT, ExactConstant}, prod_b::SymExprT, prod_c::ExactConstant,
    )::Nothing
    iszero(prod_c) && return nothing
    if isa_variant(prod_b, SymExpr.EAdd)
        for (sb, sc) in split_terms_vec(prod_b)
            add_term_coeff!(out, sb, exact_mul(prod_c, sc))
        end
        return nothing
    elseif has_add_factor(prod_b)
        for (sb, sc) in split_terms_vec(expand_node(prod_b))
            add_term_coeff!(out, sb, exact_mul(prod_c, sc))
        end
        return nothing
    end
    sb, sc = split_expand_term(prod_b)
    add_term_coeff!(out, sb, exact_mul(prod_c, sc))
    return nothing
end

function expand_terms_dict(
        terms::Dict{SymExprT, ExactConstant},
        factor_terms,
    )::Dict{SymExprT, ExactConstant}
    out = Dict{SymExprT, ExactConstant}()
    sizehint!(out, length(terms) * length(factor_terms))
    for (b1, c1) in terms
        for (b2, c2) in factor_terms
            prod_c = exact_mul(c1, c2)
            iszero(prod_c) && continue
            prod_b = if b1 === ONE_NODE
                b2
            elseif b2 === ONE_NODE
                b1
            else
                emul_node(SymExprT[b1, b2])
            end
            add_expanded_product!(out, prod_b, prod_c)
        end
    end
    return out
end

function dict_to_eadd(d::Dict{SymExprT, ExactConstant})::SymExprT
    isempty(d) && return zero_node()
    out = SymExprT[]
    sizehint!(out, length(d))
    const_sum = ZERO_EXACT
    nested = false
    for (base, c) in d
        iszero(c) && continue
        if base === ONE_NODE
            const_sum = exact_add(const_sum, c)
        elseif isone(c)
            nested |= isa_variant(base, SymExpr.EAdd)
            push!(out, base)
        else
            push!(out, emul_node(SymExprT[SymExpr.ENum(c), base]))
        end
    end
    if nested
        !iszero(const_sum) && push!(out, SymExpr.ENum(const_sum))
        return eadd_node(out)
    end
    stable_sort!(out, expr_lt)
    !iszero(const_sum) && pushfirst!(out, SymExpr.ENum(const_sum))
    isempty(out) && return zero_node()
    length(out) == 1 && return @inbounds out[1]
    return eadd_owned(out)
end

function expand_node(e::SymExprT)::SymExprT
    return @match e begin
        SymExpr.ENum(_) => e
        SymExpr.EVar(_) => e
        SymExpr.EAdd(args, _) => begin
            first_diff = 0
            first_val = e
            @inbounds for i in eachindex(args)
                a = args[i]
                ea = expand_node(a)
                if ea !== a
                    first_diff = i
                    first_val = ea
                    break
                end
            end
            first_diff == 0 && return e
            out = Vector{SymExprT}(undef, length(args))
            @inbounds for j in 1:(first_diff - 1)
                out[j] = args[j]
            end
            @inbounds out[first_diff] = first_val
            @inbounds for j in (first_diff + 1):length(args)
                out[j] = expand_node(args[j])
            end
            eadd_node(out)
        end
        SymExpr.EMul(args, _) => begin
            has_add = false
            changed = false
            exps = SymExprT[]
            @inbounds for i in eachindex(args)
                a = args[i]
                ea = expand_node(a)
                ea !== a && (changed = true)
                isa_variant(ea, SymExpr.EAdd) && (has_add = true)
                if changed || has_add
                    if isempty(exps)
                        sizehint!(exps, length(args))
                        for j in 1:(i - 1)
                            push!(exps, args[j])
                        end
                    end
                    push!(exps, ea)
                end
            end
            !has_add && !changed && return e
            if !has_add
                res = emul_node(exps)
                return has_add_factor(res) ? expand_node(res) : res
            end
            non_adds = SymExprT[]
            adds = SymExprT[]
            for f in exps
                if isa_variant(f, SymExpr.EAdd)
                    push!(adds, f)
                else
                    push!(non_adds, f)
                end
            end
            acc = Dict{SymExprT, ExactConstant}()
            if isempty(non_adds)
                acc[ONE_NODE] = ONE_EXACT
            else
                prod_non = length(non_adds) == 1 ? non_adds[1] : emul_node(non_adds)
                add_expanded_product!(acc, prod_non, ONE_EXACT)
            end
            for f in adds
                acc = expand_terms_dict(acc, split_terms_vec(f))
            end
            dict_to_eadd(acc)
        end
        SymExpr.EPow(base, exp, _) => begin
            eb = expand_node(base)
            if exp <= 0 || !isa_variant(eb, SymExpr.EAdd)
                return eb === base ? e : epow_node(eb, exp)
            end
            exp == 1 && return eb
            base_d = Dict{SymExprT, ExactConstant}()
            for (b, c) in split_terms_vec(eb)
                base_d[b] = exact_add(get(base_d, b, ZERO_EXACT), c)
            end
            res_d = Dict{SymExprT, ExactConstant}(ONE_NODE => ONE_EXACT)
            p = exp
            while p > 0
                if isodd(p)
                    res_d = expand_terms_dict(res_d, base_d)
                end
                p >>= 1
                if p > 0
                    base_d = expand_terms_dict(base_d, base_d)
                end
            end
            dict_to_eadd(res_d)
        end
        SymExpr.ERPow(base, exp, _) => begin
            eb = expand_node(base)
            eb === base ? e : erpow_node(eb, exp)
        end
        SymExpr.EFn(kind, arg, _) => begin
            ea = expand_node(arg)
            ea === arg ? e : efn_node(kind, ea)
        end
    end
end

"""
    expand(e::Expression) -> Expression

Distribute products over sums, so that a polynomial becomes a sum of monomials.
A negative power, or a sum under one, is left alone.

```julia
@var x y
expand((x + y)^2)   # 2*x*y + x^2 + y^2
```
"""
expand(e::Expression)::Expression = Expression(expand_node(e.node))

expand(exprs::AbstractArray{Expression}) = map(expand, exprs)

const ExprTermDict = Dict{Vector{Int}, Expression}

var_index(vars::AbstractVector{Expression})::Dict{Symbol, Int} =
    Dict{Symbol, Int}(Symbol(v) => i for (i, v) in enumerate(vars))

function depends_on(e::SymExprT, var_to_idx::Dict{Symbol, Int})::Bool
    return @match e begin
        SymExpr.EVar(name) => haskey(var_to_idx, name)
        SymExpr.EAdd(args, _) => any_depends_on(args, var_to_idx)
        SymExpr.EMul(args, _) => any_depends_on(args, var_to_idx)
        SymExpr.EPow(base, _, _) => depends_on(base, var_to_idx)
        SymExpr.ERPow(base, _, _) => depends_on(base, var_to_idx)
        SymExpr.EFn(_, arg, _) => depends_on(arg, var_to_idx)
        _ => false
    end
end

function any_depends_on(args::Vector{SymExprT}, var_to_idx::Dict{Symbol, Int})::Bool
    for a in args
        depends_on(a, var_to_idx) && return true
    end
    return false
end

@inline function accumulate_term!(acc::ExprTermDict, m::Vector{Int}, c::Expression)::Nothing
    if haskey(acc, m)
        acc[m] = acc[m] + c
    else
        acc[m] = c
    end
    return nothing
end

@inline function accumulate_term_copy!(acc::ExprTermDict, m::Vector{Int}, c::Expression)::Nothing
    existing = getkey(acc, m, m)
    if existing === m
        acc[copy(m)] = c
    else
        acc[existing] = acc[existing] + c
    end
    return nothing
end

function add_expr_terms!(acc::ExprTermDict, other::ExprTermDict)::Nothing
    for (m, c) in other
        accumulate_term!(acc, m, c)
    end
    return nothing
end

function multiply_expr_terms(a::ExprTermDict, b::ExprTermDict)::ExprTermDict
    out = ExprTermDict()
    sizehint!(out, length(a) * length(b))
    for (ma, ca) in a, (mb, cb) in b
        accumulate_term!(out, ma .+ mb, ca * cb)
    end
    return out
end

struct ExprTerms
    found::Bool
    terms::ExprTermDict
end

const NOT_POLYNOMIAL_TERMS = ExprTerms(false, ExprTermDict())
polynomial_terms(t::ExprTermDict)::ExprTerms = ExprTerms(true, t)

function extract_monomial_factor!(
        exp_buf::Vector{Int},
        coeff_factors::Vector{SymExprT},
        e::SymExprT,
        var_to_idx::Dict{Symbol, Int},
    )::Bool
    return @match e begin
        SymExpr.ENum(_) => (push!(coeff_factors, e); true)
        SymExpr.EVar(name) => begin
            idx = get(var_to_idx, name, 0)
            if idx == 0
                push!(coeff_factors, e)
            else
                @inbounds exp_buf[idx] += 1
            end
            true
        end
        SymExpr.EPow(SymExpr.EVar(name), k, _) => begin
            idx = get(var_to_idx, name, 0)
            if idx == 0
                push!(coeff_factors, e)
                true
            elseif k > 0
                @inbounds exp_buf[idx] += k
                true
            else
                false
            end
        end
        SymExpr.EMul(args, _) => begin
            for a in args
                extract_monomial_factor!(exp_buf, coeff_factors, a, var_to_idx) || return false
            end
            true
        end
        _ => begin
            depends_on(e, var_to_idx) && return false
            push!(coeff_factors, e)
            true
        end
    end
end

function expr_terms(
        e::SymExprT, var_to_idx::Dict{Symbol, Int}, n::Int,
    )::ExprTerms
    constant() = polynomial_terms(ExprTermDict(zeros(Int, n) => Expression(e)))
    return @match e begin
        SymExpr.ENum(_) => constant()
        SymExpr.EVar(name) => begin
            idx = get(var_to_idx, name, 0)
            if idx == 0
                constant()
            else
                m = zeros(Int, n)
                @inbounds m[idx] = 1
                polynomial_terms(ExprTermDict(m => one(Expression)))
            end
        end
        SymExpr.EAdd(args, _) => begin
            acc = ExprTermDict()
            sizehint!(acc, length(args))
            exp_buf = zeros(Int, n)
            coeff_factors = SymExprT[]
            for a in args
                fill!(exp_buf, 0)
                empty!(coeff_factors)
                if extract_monomial_factor!(exp_buf, coeff_factors, a, var_to_idx)
                    c = isempty(coeff_factors) ? one(Expression) :
                        length(coeff_factors) == 1 ? Expression(@inbounds coeff_factors[1]) :
                        Expression(emul_node(coeff_factors))
                    accumulate_term_copy!(acc, exp_buf, c)
                else
                    terms = expr_terms(a, var_to_idx, n)
                    terms.found || return NOT_POLYNOMIAL_TERMS
                    add_expr_terms!(acc, terms.terms)
                end
            end
            polynomial_terms(acc)
        end
        SymExpr.EMul(args, _) => begin
            exp_buf = zeros(Int, n)
            coeff_factors = SymExprT[]
            if extract_monomial_factor!(exp_buf, coeff_factors, e, var_to_idx)
                c = isempty(coeff_factors) ? one(Expression) :
                    length(coeff_factors) == 1 ? Expression(@inbounds coeff_factors[1]) :
                    Expression(emul_node(coeff_factors))
                return polynomial_terms(ExprTermDict(exp_buf => c))
            end
            acc = ExprTermDict(zeros(Int, n) => one(Expression))
            for a in args
                terms = expr_terms(a, var_to_idx, n)
                terms.found || return NOT_POLYNOMIAL_TERMS
                acc = multiply_expr_terms(acc, terms.terms)
            end
            polynomial_terms(acc)
        end
        SymExpr.EPow(base, exp, _) => begin
            depends_on(e, var_to_idx) || return constant()
            exp > 0 || return NOT_POLYNOMIAL_TERMS
            exp_buf = zeros(Int, n)
            coeff_factors = SymExprT[]
            if extract_monomial_factor!(exp_buf, coeff_factors, base, var_to_idx)
                @inbounds for i in 1:n
                    exp_buf[i] *= exp
                end
                c = isempty(coeff_factors) ? one(Expression) :
                    Expression(
                        epow_node(
                            length(coeff_factors) == 1 ? @inbounds(coeff_factors[1]) :
                            emul_node(coeff_factors),
                            exp,
                        ),
                    )
                return polynomial_terms(ExprTermDict(exp_buf => c))
            end
            b = expr_terms(base, var_to_idx, n)
            b.found || return NOT_POLYNOMIAL_TERMS
            res = ExprTermDict(zeros(Int, n) => one(Expression))
            cur = b.terms
            p = exp
            while p > 0
                if isodd(p)
                    res = multiply_expr_terms(res, cur)
                end
                p >>= 1
                if p > 0
                    cur = multiply_expr_terms(cur, cur)
                end
            end
            polynomial_terms(res)
        end
        SymExpr.ERPow(base, _, _) => begin
            depends_on(base, var_to_idx) && return NOT_POLYNOMIAL_TERMS
            constant()
        end
        SymExpr.EFn(_, arg, _) => begin
            depends_on(arg, var_to_idx) && return NOT_POLYNOMIAL_TERMS
            constant()
        end
    end
end

# Coefficients accumulate as sums of products, so a cancellation shows only after
# expanding.
function clean_terms!(terms::ExprTermDict)::ExprTermDict
    for (m, c) in terms
        if !isa_variant(c.node, SymExpr.ENum)
            ec = expand(c)
            ec.node !== c.node && (terms[m] = ec)
        end
    end
    filter!(entry -> !iszero(entry[2]), terms)
    return terms
end

function terms_or_throw(f::Expression, vars::AbstractVector{Expression})::ExprTermDict
    terms = expr_terms(f.node, var_index(vars), length(vars))
    terms.found || throw(
        ArgumentError("`" * string(f) * "` is not polynomial in the given variables"),
    )
    return clean_terms!(terms.terms)
end

"""
    to_dict(f::Expression, vars) -> Dict{Vector{Int}, Expression}

Coefficients of `f` with respect to `vars`, keyed by exponent vector. Variables
outside `vars` become part of the coefficient. Throws an `ArgumentError` if `f`
is not polynomial in `vars`.

```julia
@var x y a
to_dict(x^2 + y * x * a + y * x, [x, y])   # Dict([2, 0] => 1, [1, 1] => a + 1)
```
"""
to_dict(f::Expression, vars::AbstractVector{Expression})::Dict{Vector{Int}, Expression} =
    terms_or_throw(f, vars)

# Shared, so `monomials`, `coefficients` and `coeffs_as_dense_poly` agree column for column.
function sorted_td(exponents::Vector{Vector{Int}})::Vector{Vector{Int}}
    keyed = Tuple{Int, Vector{Int}}[(sum(e; init = 0), e) for e in exponents]
    stable_sort!(keyed, (a, b) -> a[1] == b[1] ? a[2] > b[2] : a[1] > b[1])
    return Vector{Int}[e for (_, e) in keyed]
end

sorted_terms(terms::ExprTermDict)::Tuple{Vector{Vector{Int}}, Vector{Expression}} =
let exponents = sorted_td(collect(keys(terms)))
    (exponents, Expression[terms[e] for e in exponents])
end

sorted_terms(
    f::Expression, vars::AbstractVector{Expression},
)::Tuple{Vector{Vector{Int}}, Vector{Expression}} =
    sorted_terms(terms_or_throw(f, vars))

function exponent_matrix(
        ::Type{T}, exponents::Vector{Vector{Int}}, n::Int,
    )::Matrix{T} where {T <: Integer}
    M = zeros(T, n, length(exponents))
    for (j, e) in enumerate(exponents)
        @inbounds for i in 1:n
            M[i, j] = e[i]
        end
    end
    return M
end

function numeric_coefficients(c::Vector{Expression})::Vector{ComplexF64}
    out = Vector{ComplexF64}(undef, length(c))
    for (i, e) in enumerate(c)
        is_constant_node(e.node) || throw(
            ArgumentError(
                "the coefficient `" * string(e) *
                    "` is not a number; use `to_dict` for symbolic coefficients",
            ),
        )
        out[i] = evaluate(e)
    end
    return out
end

"""
    exponents_coefficients(f::Expression, vars) -> (Matrix{Int32}, Vector{ComplexF64})

Exponent matrix of the terms of `f` in `vars`, one term per column, and the
corresponding coefficients. Columns are ordered by descending total degree, ties
broken by descending lexicographic order.

Every coefficient must be a number; use [`to_dict`](@ref) for symbolic ones.
[`poly_from_exponents_coefficients`](@ref) is the inverse.
"""
function exponents_coefficients(
        f::Expression, vars::AbstractVector{Expression},
    )::Tuple{Matrix{Int32}, Vector{ComplexF64}}
    exponents, c = sorted_terms(f, vars)
    return exponent_matrix(Int32, exponents, length(vars)), numeric_coefficients(c)
end

exponents_coefficients(
    f::Expression, var::Expression,
)::Tuple{Matrix{Int32}, Vector{ComplexF64}} =
    exponents_coefficients(f, Expression[var])

"""
    support_coefficients(polys, variables) -> (supports, coefficients)

[`exponents_coefficients`](@ref) of each polynomial in `polys`.
"""
function support_coefficients(
        polys::AbstractVector{Expression},
        variables::AbstractVector{Expression},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
    supports = Vector{Matrix{Int32}}(undef, length(polys))
    coeffs = Vector{Vector{ComplexF64}}(undef, length(polys))
    for (k, p) in enumerate(polys)
        supports[k], coeffs[k] = exponents_coefficients(p, variables)
    end
    return supports, coeffs
end

"""
    coefficients(f::Expression, vars) -> Vector{ComplexF64}

Coefficients of the terms of `f` in `vars`, in the order
[`exponents_coefficients`](@ref) uses. Every coefficient must be a number; use
[`to_dict`](@ref) for symbolic ones.
"""
coefficients(f::Expression, vars::AbstractVector{Expression})::Vector{ComplexF64} =
    numeric_coefficients(last(sorted_terms(f, vars)))

coefficients(f::Expression, var::Expression)::Vector{ComplexF64} =
    coefficients(f, Expression[var])

"""
    poly_from_exponents_coefficients(M, c, vars) -> Expression

Polynomial with exponent matrix `M` (one term per column) and coefficients `c`.
Inverse of [`exponents_coefficients`](@ref).
"""
function poly_from_exponents_coefficients(
        M::AbstractMatrix{<:Integer}, c::AbstractVector{<:Number},
        vars::AbstractVector{Expression},
    )::Expression
    n, m = size(M)
    length(c) == m || throw(
        ArgumentError(
            string(
                "the exponent matrix has ", m,
                " columns but the coefficient vector has length ", length(c),
            ),
        ),
    )
    length(vars) == n || throw(
        ArgumentError(
            string(
                "the exponent matrix has ", n,
                " rows but the variable vector has length ", length(vars),
            ),
        ),
    )
    terms = Vector{Expression}(undef, m)
    for j in 1:m
        terms[j] = expression_term(Expression(c[j]), vars, @view M[:, j])
    end
    return eadd(terms)
end

function monomial_exponents!(
        E::Vector{Vector{Int}}, e::Vector{Int}, i::Int, rest::Int, homogeneous::Bool,
    )::Nothing
    if i > length(e)
        (!homogeneous || rest == 0) && push!(E, copy(e))
        return nothing
    end
    # Only the last coordinate absorbing everything left is homogeneous, so that walk
    # never descends the branches whose leaves it would discard.
    if i == length(e) && homogeneous
        e[i] = rest
        push!(E, copy(e))
        e[i] = 0
        return nothing
    end
    for k in 0:rest
        e[i] = k
        monomial_exponents!(E, e, i + 1, rest - k, homogeneous)
    end
    e[i] = 0
    return nothing
end

function monomial_exponents(n::Int, d::Int, homogeneous::Bool)::Vector{Vector{Int}}
    E = Vector{Int}[]
    monomial_exponents!(E, zeros(Int, n), 1, d, homogeneous)
    return sorted_td(E)
end

function expression_monomial(
        vars::AbstractVector{Expression}, e::AbstractVector{<:Integer},
    )::Expression
    factors = Expression[]
    for i in eachindex(e)
        iszero(e[i]) && continue
        push!(factors, epow(vars[i], Int(e[i])))
    end
    return emul(factors)
end

expression_term(
    c::Expression, vars::AbstractVector{Expression}, e::AbstractVector{<:Integer},
)::Expression = emul(Expression[c, expression_monomial(vars, e)])

linear_combination(c::Vector{Expression}, M::Vector{Expression})::Expression =
    eadd(Expression[emul(Expression[c[i], M[i]]) for i in eachindex(M)])

"""
    monomials(vars, d::Integer; homogeneous = false)
    monomials(vars, degrees::AbstractVector{<:Integer})

All monomials in `vars` of degree at most `d`, or of degree exactly `d` when
`homogeneous = true`. Given a vector of degrees, the homogeneous monomials of
each, highest degree first.

```julia
@var x y
monomials([x, y], 2; homogeneous = true)   # [x^2, x*y, y^2]
```
"""
function monomials(
        vars::AbstractVector{Expression}, d::Integer;
        homogeneous::Bool = false,
    )::Vector{Expression}
    exponents = monomial_exponents(length(vars), Int(d), homogeneous)
    return Expression[expression_monomial(vars, e) for e in exponents]
end

function monomials(
        vars::AbstractVector{Expression}, degrees::AbstractVector{<:Integer},
    )::Vector{Expression}
    out = Expression[]
    for d in stable_sort!(collect(Int, degrees), isgreater_than)
        append!(out, monomials(vars, d; homogeneous = true))
    end
    return out
end

"""
    dense_poly(vars, d::Integer; homogeneous = false, coeff_name = gensym(:c))

The dense polynomial of degree `d` in `vars` whose coefficients are fresh
variables, and those coefficients. [`coeffs_as_dense_poly`](@ref) produces the
values that specialize it to a given polynomial.

```julia
@var x y
f, c = dense_poly([x, y], 2; coeff_name = :q)
```
"""
function dense_poly(
        vars::AbstractVector{Expression}, d::Integer;
        homogeneous::Bool = false, coeff_name::Symbol = gensym(:c),
    )::Tuple{Expression, Vector{Expression}}
    M = monomials(vars, d; homogeneous = homogeneous)
    c = Expression[variable(coeff_name, i) for i in eachindex(M)]
    return linear_combination(c, M), c
end

"""
    coeffs_as_dense_poly(f::Expression, vars, d::Integer; homogeneous = false)

Coefficients `c` of `f` laid out so that substituting them into
`dense_poly(vars, d; homogeneous)` returns `f`. Monomials of `f` that the dense
polynomial does not carry make it an error; missing ones give a zero.

```julia
@var x[1:3]
f, c = dense_poly(x, 3; coeff_name = :c)
g = x[1]^3 + x[2]^3 + x[3]^3 - 1
subs(f, c => coeffs_as_dense_poly(g, x, 3)) == g
```
"""
function coeffs_as_dense_poly(
        f::Expression, vars::AbstractVector{Expression}, d::Integer;
        homogeneous::Bool = false,
    )::Vector{ComplexF64}
    exponents = monomial_exponents(length(vars), Int(d), homogeneous)
    terms = terms_or_throw(f, vars)
    out = zeros(ComplexF64, length(exponents))
    for (i, e) in enumerate(exponents)
        haskey(terms, e) || continue
        c = terms[e]
        is_constant_node(c.node) || throw(
            ArgumentError("the coefficient `" * string(c) * "` is not a number"),
        )
        out[i] = evaluate(c)
        delete!(terms, e)
    end
    isempty(terms) || throw(
        ArgumentError(
            string(
                "the polynomial has ", length(terms),
                " term(s) the dense polynomial of degree ", d, " does not carry",
            ),
        ),
    )
    return out
end

"""
    rand_poly([T = ComplexF64], vars, d::Integer; homogeneous = false, seed)

Dense polynomial of degree `d` in `vars` with coefficients drawn from
`randn(T)`. Every draw descends from `seed`, an integer in `0:typemax(UInt32)`
drawn from the system's entropy when not given, so the same `seed` gives the same
polynomial. The global random number generator is never used.
"""
function rand_poly(
        ::Type{T}, vars::AbstractVector{Expression}, d::Integer;
        homogeneous::Bool = false, seed::Integer = rand(Random.RandomDevice(), UInt32),
    )::Expression where {T <: Number}
    0 <= seed <= typemax(UInt32) ||
        throw(ArgumentError("`seed` must be in 0:typemax(UInt32), got $seed."))
    M = monomials(vars, d; homogeneous = homogeneous)
    rng = Random.MersenneTwister(UInt32(seed))
    c = Expression[Expression(z) for z in randn(rng, T, length(M))]
    return linear_combination(c, M)
end

rand_poly(
    vars::AbstractVector{Expression}, d::Integer;
    homogeneous::Bool = false, seed::Integer = rand(Random.RandomDevice(), UInt32),
)::Expression = rand_poly(ComplexF64, vars, d; homogeneous, seed)

function univariate_horner(c::Vector{Expression}, var::Expression)::Expression
    h = c[end]
    for k in (length(c) - 1):-1:1
        h = eadd(Expression[emul(Expression[h, var]), c[k]])
    end
    return h
end

function multivariate_horner(
        M::Matrix{Int}, c::Vector{Expression}, vars::AbstractVector{Expression},
    )::Expression
    n, m = size(M)
    m == 1 && return expression_term(c[1], vars, @view M[:, 1])

    counts = zeros(Int, n)
    for j in 1:m, i in 1:n
        counts[i] += M[i, j] > 0
    end
    pivot = argmax(counts)
    d = maximum(@view M[pivot, :])

    groups = [Int[] for _ in 0:d]
    for j in 1:m
        push!(groups[M[pivot, j] + 1], j)
    end
    keep = [i for i in 1:n if i != pivot]
    reduced_vars = vars[keep]

    var_coeffs = Vector{Expression}(undef, d + 1)
    for k in 0:d
        js = groups[k + 1]
        var_coeffs[k + 1] = if isempty(js)
            zero(Expression)
        else
            multivariate_horner(M[keep, js], c[js], reduced_vars)
        end
    end
    return univariate_horner(var_coeffs, vars[pivot])
end

"""
    horner(f::Expression, vars = variables(f)) -> Expression

Rewrite `f` in a multivariate Horner scheme, which evaluates in fewer
operations. Returns `f` unchanged if it is not polynomial in `vars`.

```julia
@var u v c[1:3]
f = c[1] + c[2] * v + c[3] * u^2 * v^2 + c[3] * u^3 * v
horner(f)   # c₁ + v*(c₂ + u^3*c₃ + u^2*v*c₃)
```
"""
function horner(
        f::Expression, vars::AbstractVector{Expression} = variables(f),
    )::Expression
    raw = expr_terms(f.node, var_index(vars), length(vars))
    raw.found || return f
    terms = clean_terms!(raw.terms)
    isempty(terms) && return zero(Expression)
    exponents, c = sorted_terms(terms)
    return multivariate_horner(exponent_matrix(Int, exponents, length(vars)), c, vars)
end

horner(f::Expression, var::Expression)::Expression = horner(f, Expression[var])

function is_constant_node(e::SymExprT)::Bool
    return @match e begin
        SymExpr.ENum(_) => true
        SymExpr.EVar(_) => false
        SymExpr.EAdd(args, _) => all(is_constant_node, args)
        SymExpr.EMul(args, _) => all(is_constant_node, args)
        SymExpr.EPow(base, _, _) => is_constant_node(base)
        SymExpr.ERPow(base, _, _) => is_constant_node(base)
        SymExpr.EFn(_, arg, _) => is_constant_node(arg)
    end
end

function numeric_value(e::SymExprT, whole::Expression)::ComplexF64
    return @match e begin
        SymExpr.ENum(val) => to_complex_f64(val)
        SymExpr.EVar(_) => throw(ArgumentError("`" * string(whole) * "` is not a number"))
        SymExpr.EAdd(args, _) => begin
            acc = zero(ComplexF64)
            for a in args
                acc += numeric_value(a, whole)
            end
            acc
        end
        SymExpr.EMul(args, _) => begin
            acc = one(ComplexF64)
            for a in args
                acc *= numeric_value(a, whole)
            end
            acc
        end
        SymExpr.EPow(base, exp, _) => numeric_value(base, whole)^exp
        SymExpr.ERPow(base, exp, _) => numeric_value(base, whole)^to_complex_f64(exp)
        SymExpr.EFn(kind, arg, _) => apply_unary(kind, numeric_value(arg, whole))
    end
end

function eval_value_c64(r)::Tuple{Bool, ComplexF64}
    if r isa Expression
        is_constant_node(r.node) || return (false, zero(ComplexF64))
        return (true, evaluate(r))
    end
    (r isa Number && !(r isa AbstractIrrational)) || return (false, zero(ComplexF64))
    z = ComplexF64(r)
    isfinite(z) || return (false, zero(ComplexF64))
    return (true, z)
end

function eval_value_map(pairs)::Tuple{Bool, Dict{Symbol, ComplexF64}}
    vals = Dict{Symbol, ComplexF64}()
    for pair in pairs
        lhs = first(pair)
        rhs = last(pair)
        if lhs isa Expression
            ok, z = eval_value_c64(rhs)
            ok || return (false, vals)
            vals[Symbol(lhs)] = z
        else
            length(lhs) == length(rhs) ||
                throw(ArgumentError("substitution lhs and rhs must have equal length"))
            sizehint!(vals, length(vals) + length(lhs))
            for (l, r) in zip(lhs, rhs)
                ok, z = eval_value_c64(r)
                ok || return (false, vals)
                vals[Symbol(l)] = z
            end
        end
    end
    return (true, vals)
end

function try_eval_node_c64(
        e::SymExprT, vals::Dict{Symbol, ComplexF64},
    )::Tuple{Bool, ComplexF64}
    return @match e begin
        SymExpr.ENum(val) => (true, to_complex_f64(val))
        SymExpr.EVar(name) => begin
            z = get(vals, name, ComplexF64(NaN, NaN))
            (haskey(vals, name), z)
        end
        SymExpr.EAdd(args, _) => begin
            acc = zero(ComplexF64)
            for a in args
                ok, v = try_eval_node_c64(a, vals)
                ok || return (false, zero(ComplexF64))
                acc += v
            end
            (true, acc)
        end
        SymExpr.EMul(args, _) => begin
            acc = one(ComplexF64)
            for a in args
                ok, v = try_eval_node_c64(a, vals)
                ok || return (false, zero(ComplexF64))
                acc *= v
            end
            (true, acc)
        end
        SymExpr.EPow(base, exp, _) => begin
            ok, v = try_eval_node_c64(base, vals)
            ok || return (false, zero(ComplexF64))
            (exp < 0 && iszero(v)) && return (false, zero(ComplexF64))
            res = v^exp
            isfinite(res) ? (true, res) : (false, zero(ComplexF64))
        end
        SymExpr.ERPow(base, exp, _) => begin
            ok, v = try_eval_node_c64(base, vals)
            ok ? (true, v^to_complex_f64(exp)) : (false, zero(ComplexF64))
        end
        SymExpr.EFn(kind, arg, _) => begin
            ok, v = try_eval_node_c64(arg, vals)
            ok ? (true, apply_unary(kind, v)) : (false, zero(ComplexF64))
        end
    end
end

# A broad `convert(::Type{T}, ::Expression) where T <: Number` invalidates
# `Base.convert(::Type{T}, ::Number)`, so conversions go through concrete constructors.
Base.Float64(e::Expression) = Float64(evaluate(e))
Base.Float32(e::Expression) = Float32(evaluate(e))
Base.Float16(e::Expression) = Float16(evaluate(e))
Base.BigFloat(e::Expression) = BigFloat(evaluate(e))
Base.Int8(e::Expression) = Int8(evaluate(e))
Base.Int16(e::Expression) = Int16(evaluate(e))
Base.Int32(e::Expression) = Int32(evaluate(e))
Base.Int64(e::Expression) = Int64(evaluate(e))
Base.Int128(e::Expression) = Int128(evaluate(e))
Base.UInt8(e::Expression) = UInt8(evaluate(e))
Base.UInt16(e::Expression) = UInt16(evaluate(e))
Base.UInt32(e::Expression) = UInt32(evaluate(e))
Base.UInt64(e::Expression) = UInt64(evaluate(e))
Base.UInt128(e::Expression) = UInt128(evaluate(e))
Base.BigInt(e::Expression) = BigInt(evaluate(e))
Base.Integer(e::Expression) = Int64(e)
Base.Signed(e::Expression) = Int64(e)
Base.Unsigned(e::Expression) = UInt64(e)
Base.Complex{T}(e::Expression) where {T <: Real} = Complex{T}(evaluate(e))
Base.Complex(e::Expression) = evaluate(e)

function evaluate_with_pairs(f::Expression, pairs)::ComplexF64
    ok_map, vals = eval_value_map(pairs)
    if ok_map
        ok, z = try_eval_node_c64(f.node, vals)
        ok && return z
    end
    return evaluate(substitute_symbols(f, substitution_map(pairs)))
end

function evaluate_array_with_pairs(f::AbstractArray{Expression}, pairs)
    ok_map, vals = eval_value_map(pairs)
    if ok_map
        out = similar(f, ComplexF64)
        all_ok = true
        @inbounds for i in eachindex(f, out)
            ok, z = try_eval_node_c64(f[i].node, vals)
            if ok
                out[i] = z
            else
                all_ok = false
                break
            end
        end
        all_ok && return out
    end
    smap = substitution_map(pairs)
    return map(fi -> evaluate(substitute_symbols(fi, smap)), f)
end

"""
    evaluate(f, subs...)

Substitute into the expression or array of expressions `f` and return the
resulting numbers. Every variable must be given a value, either as
`variables => values` pairs or as one dictionary; a constant expression or array
needs no substitutions.

Always complex, including when every value comes out real: narrowing to `Float64`
would make the return type depend on the values rather than on the argument types.
Call `real.` on the result when a real answer is wanted.

```julia
@var x y
evaluate([x^2, x * y], [x, y] => [2, 3])   # ComplexF64[4.0 + 0.0im, 6.0 + 0.0im]
```
"""
evaluate(f::Expression)::ComplexF64 = numeric_value(f.node, f)
evaluate(f::Expression, pairs::Pair...)::ComplexF64 = evaluate_with_pairs(f, pairs)
evaluate(f::Expression, pairs::AbstractDict)::ComplexF64 = evaluate_with_pairs(f, pairs)

evaluate(f::AbstractArray{Expression}) = map(evaluate, f)
evaluate(f::AbstractArray{Expression}, pairs::Pair...) =
    evaluate_array_with_pairs(f, pairs)
evaluate(f::AbstractArray{Expression}, pairs::AbstractDict) =
    evaluate_array_with_pairs(f, pairs)

(f::Expression)(pairs::Pair...) = evaluate(f, pairs...)
(f::Expression)(pairs::AbstractDict) = evaluate(f, pairs)
