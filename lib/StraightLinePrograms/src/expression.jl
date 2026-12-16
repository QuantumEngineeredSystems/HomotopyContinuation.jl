# Trees are canonicalized on construction, so structurally equal expressions are `==`
# and hash equal.

@data SymExpr begin
    struct ENum
        val::ExactConstant
    end

    struct EVar
        name::Symbol
    end

    # at least two args
    struct EAdd
        args::Vector{SymExpr}
    end

    # at least two args
    struct EMul
        args::Vector{SymExpr}
    end

    # `exp` is never 0 or 1
    struct EPow
        base::SymExpr
        exp::Int
    end

    struct ERPow
        base::SymExpr
        exp::ExactConstant
    end

    struct EFn
        kind::SUnaryKind.T
        arg::SymExpr
    end
end

@derive SymExpr[Eq]

const SymExprT = typeof(SymExpr.ENum(ZERO_EXACT))
const ZERO_NODE = SymExpr.ENum(ZERO_EXACT)
const ONE_NODE = SymExpr.ENum(ONE_EXACT)
const MINUS_ONE_NODE = SymExpr.ENum(MINUS_ONE_EXACT)
const HALF_NODE = SymExpr.ENum(HALF_EXACT)
@inline zero_node()::SymExprT = ZERO_NODE
@inline one_node()::SymExprT = ONE_NODE

"""
    Expression

A symbolic expression in variables declared with [`@var`](@ref): a number, a
variable, or sums, products and powers of expressions and the functions `sqrt`,
`exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh` and `tanh`
applied to them. An `Expression` is a `Number`, so ordinary arithmetic,
broadcasting and matrix products build expressions. Numeric constants are kept
exactly, as complex rationals; sums, products and integer powers of them are
computed exactly, and functions and rational powers of them are left unevaluated.
Construction brings each expression to a canonical form, so
structurally equal expressions are `==` and hash alike.

`Expression(x)` converts a number or a MultivariatePolynomials polynomial. A
[`System`](@ref) and a [`Homotopy`](@ref) are built from expressions, and
[`variables`](@ref), [`parameters`](@ref) and [`expressions`](@ref) report
them as expressions.
"""
struct Expression <: Number
    node::SymExprT
    Expression(node::SymExprT) = new(node)
end

Base.:(==)(a::Expression, b::Expression)::Bool = a.node == b.node

# Compound nodes are hashed structurally and used as Dict keys, so these take
# ownership of `args`; the caller must not touch it again.
@inline eadd_owned(args::Vector{SymExprT})::SymExprT =
    invoke(SymExpr.EAdd, Tuple{Any}, args)
@inline emul_owned(args::Vector{SymExprT})::SymExprT =
    invoke(SymExpr.EMul, Tuple{Any}, args)

function fold_expr_hash(tag::UInt64, args)::UInt64
    h = mix_u64(STRUCT_HASH_OFFSET, tag)
    for a in args
        h = expr_struct_hash(a, h)
    end
    return h
end

function expr_struct_hash(e::SymExprT, h::UInt64)::UInt64
    return @match e begin
        SymExpr.ENum(val) => mix_exact_constant(mix_u64(h, UInt64(1)), val)
        SymExpr.EVar(name) => mix_symbol(mix_u64(h, UInt64(2)), name)
        SymExpr.EAdd(args) => mix_u64(h, fold_expr_hash(UInt64(3), args))
        SymExpr.EMul(args) => mix_u64(h, fold_expr_hash(UInt64(4), args))
        SymExpr.EPow(base, exp) => mix_int(expr_struct_hash(base, mix_u64(h, UInt64(5))), exp)
        SymExpr.ERPow(base, exp) => mix_exact_constant(
            expr_struct_hash(base, mix_u64(h, UInt64(6))), exp,
        )
        SymExpr.EFn(kind, arg) => expr_struct_hash(arg, mix_int(mix_u64(h, UInt64(7)), Int8(kind)))
    end
end

expr_struct_hash(e::SymExprT)::UInt64 = finalize_u64(expr_struct_hash(e, STRUCT_HASH_OFFSET))

Base.hash(e::SymExprT, h::UInt)::UInt = hash(expr_struct_hash(e), h)
Base.hash(e::Expression, h::UInt)::UInt = hash(e.node, h)

expr_lt(a::SymExprT, b::SymExprT)::Bool = expr_struct_hash(a) < expr_struct_hash(b)

struct ExprNumber
    found::Bool
    val::ExactConstant
end

@inline function expr_number(e::SymExprT)::ExprNumber
    return @match e begin
        SymExpr.ENum(val) => ExprNumber(true, val)
        _ => ExprNumber(false, ZERO_EXACT)
    end
end

@inline expr_number(e::Expression)::ExprNumber = expr_number(e.node)

"""
    is_variable(e::Expression) -> Bool

Whether `e` is a single variable.
"""
is_variable(e::Expression)::Bool = isa_variant(e.node, SymExpr.EVar)

function Base.Symbol(e::Expression)::Symbol
    return @match e.node begin
        SymExpr.EVar(name) => name
        _ => throw(ArgumentError("expression $(e) is not a variable"))
    end
end

@inline iszero_node(e::SymExprT)::Bool = @match e begin
    SymExpr.ENum(val) => iszero(val)
    _ => false
end

Base.iszero(e::Expression)::Bool = iszero_node(e.node)
Base.isone(e::Expression)::Bool = @match e.node begin
    SymExpr.ENum(val) => isone(val)
    _ => false
end

Base.zero(::Type{Expression})::Expression = Expression(zero_node())
Base.one(::Type{Expression})::Expression = Expression(one_node())
Base.zero(::Expression)::Expression = zero(Expression)
Base.one(::Expression)::Expression = one(Expression)

# Numeric literals are conjugated; variables stand for real symbols, since the
# tape has no conjugation instruction.
function conj_node(e::SymExprT)::SymExprT
    return @match e begin
        SymExpr.ENum(val) => SymExpr.ENum(conj(val))
        SymExpr.EVar(_) => e
        SymExpr.EAdd(args) => eadd_node(SymExprT[conj_node(a) for a in args])
        SymExpr.EMul(args) => emul_node(SymExprT[conj_node(a) for a in args])
        SymExpr.EPow(base, exp) => epow_node(conj_node(base), exp)
        SymExpr.ERPow(base, exp) => erpow_node(conj_node(base), conj(exp))
        SymExpr.EFn(kind, arg) => efn_node(kind, conj_node(arg))
    end
end

Base.conj(e::Expression)::Expression = Expression(conj_node(e.node))
Base.adjoint(e::Expression)::Expression = conj(e)
Base.transpose(e::Expression)::Expression = e

Base.promote_rule(::Type{Expression}, ::Type{<:Real}) = Expression
Base.promote_rule(::Type{Expression}, ::Type{<:Complex}) = Expression
# More specific than Base's rule for irrationals, which asks for `real(Expression)`;
# `promote_type` reads both orders.
Base.promote_rule(::Type{Expression}, ::Type{<:AbstractIrrational}) = Expression
Base.promote_rule(::Type{<:AbstractIrrational}, ::Type{Expression}) = Expression
Expression(x::Expression)::Expression = x
Expression(x::Number)::Expression = Expression(SymExpr.ENum(checked_constant(x)))

# An expression holds exact constants, which an irrational is not.
checked_constant(x::AbstractIrrational) = throw(
    ArgumentError(
        "an irrational constant has no exact value; use a rational or Float64 " *
            "approximation such as $(Float64(x)) instead of $x",
    ),
)

# The tape evaluates in `ComplexF64`, so a constant must round to a finite one.
function checked_constant(x::Number)::ExactConstant
    isfinite(ComplexF64(x)) ||
        throw(ArgumentError("a constant must be finite in ComplexF64, got $x"))
    return exact_constant(x)
end

# Beyond this many distinct keys a linear scan stops beating a hash lookup.
const LINEAR_SCAN_MAX = 8

@inline function find_expr(keys::Vector{SymExprT}, e::SymExprT)::Int
    for i in eachindex(keys)
        @inbounds keys[i] == e && return i
    end
    return 0
end

function flatten_eadd!(
        terms::Vector{SymExprT}, const_sum::ExactConstant, e::SymExprT,
    )::ExactConstant
    @match e begin
        SymExpr.EAdd(args) => for child in args
            const_sum = flatten_eadd!(terms, const_sum, child)
        end
        SymExpr.ENum(val) => (const_sum = exact_add(const_sum, val))
        _ => push!(terms, e)
    end
    return const_sum
end

struct LinearScan end
const BaseIndex = Dict{SymExprT, Int}

find_base(::LinearScan, bases::Vector{SymExprT}, base::SymExprT)::Int =
    find_expr(bases, base)
find_base(index::BaseIndex, ::Vector{SymExprT}, base::SymExprT)::Int =
    get(index, base, 0)
index_base!(::LinearScan, ::SymExprT, ::Int)::Nothing = nothing
index_base!(index::BaseIndex, base::SymExprT, k::Int)::Nothing = (index[base] = k; nothing)

function tally!(
        split::F, bases::Vector{SymExprT}, vals::Vector{ExactConstant},
        terms::Vector{SymExprT},
    )::Nothing where {F}
    length(terms) > LINEAR_SCAN_MAX ?
        tally!(split, bases, vals, terms, BaseIndex()) :
        tally!(split, bases, vals, terms, LinearScan())
    return nothing
end

function tally!(
        split::F, bases::Vector{SymExprT}, vals::Vector{ExactConstant},
        terms::Vector{SymExprT}, index::Union{LinearScan, BaseIndex},
    )::Nothing where {F}
    for t in terms
        (base, v) = split(t)
        k = find_base(index, bases, base)
        if k == 0
            push!(bases, base)
            push!(vals, v)
            index_base!(index, base, length(bases))
        else
            @inbounds vals[k] = exact_add(vals[k], v)
        end
    end
    return nothing
end

function split_coefficient(e::SymExprT)::Tuple{SymExprT, ExactConstant}
    @match e begin
        SymExpr.EMul(args) => begin
            xs = args
            @match xs[1] begin
                SymExpr.ENum(val) => begin
                    rest = xs[2:end]
                    return (length(rest) == 1 ? rest[1] : emul_owned(rest)), val
                end
                _ => nothing
            end
        end
        _ => nothing
    end
    return e, ONE_EXACT
end

function eadd_node(args::Vector{SymExprT})::SymExprT
    terms = SymExprT[]
    const_sum = ZERO_EXACT
    for a in args
        const_sum = flatten_eadd!(terms, const_sum, a)
    end

    bases = SymExprT[]
    coeffs = ExactConstant[]
    tally!(split_coefficient, bases, coeffs, terms)

    collected = SymExprT[]
    nested = false
    for i in eachindex(bases)
        @inbounds (base, c) = (bases[i], coeffs[i])
        iszero(c) && continue
        if isone(c)
            # `base` can be a sum (`2 * (x + y)` splits to `x + y`), which has to
            # be re-flattened rather than nested.
            nested |= isa_variant(base, SymExpr.EAdd)
            push!(collected, base)
        else
            push!(collected, emul_node(SymExprT[SymExpr.ENum(c), base]))
        end
    end
    if nested
        !iszero(const_sum) && push!(collected, SymExpr.ENum(const_sum))
        return eadd_node(collected)
    end

    stable_sort!(collected, expr_lt)
    !iszero(const_sum) && pushfirst!(collected, SymExpr.ENum(const_sum))
    isempty(collected) && return zero_node()
    length(collected) == 1 && return @inbounds collected[1]
    return eadd_owned(collected)
end

eadd(args::Vector{Expression})::Expression = Expression(eadd_node(SymExprT[a.node for a in args]))

function flatten_emul!(
        factors::Vector{SymExprT}, coeff::ExactConstant, e::SymExprT,
    )::ExactConstant
    @match e begin
        SymExpr.EMul(args) => for child in args
            coeff = flatten_emul!(factors, coeff, child)
        end
        SymExpr.ENum(val) => (coeff = exact_mul(coeff, val))
        _ => push!(factors, e)
    end
    return coeff
end

@inline function split_power(e::SymExprT)::Tuple{SymExprT, ExactConstant}
    return @match e begin
        SymExpr.EPow(base, exp) => (base, exact_constant(exp))
        SymExpr.ERPow(base, exp) => (base, exp)
        _ => (e, ONE_EXACT)
    end
end

function emul_node(args::Vector{SymExprT})::SymExprT
    factors = SymExprT[]
    coeff = ONE_EXACT
    for a in args
        coeff = flatten_emul!(factors, coeff, a)
    end
    iszero(coeff) && return zero_node()

    bases = SymExprT[]
    exps = ExactConstant[]
    tally!(split_power, bases, exps, factors)

    # `erpow_node` folds a literal base to an integer power (e.g. (1/2)^-1), so
    # re-absorb them, and returns an `EPow` for an integer sum, which keeps `x * x` an
    # integer power.
    kept = SymExprT[]
    for i in eachindex(bases)
        @inbounds k = exps[i]
        iszero(k) && continue
        @inbounds p = erpow_node(bases[i], k)
        v = expr_number(p)
        if !v.found
            push!(kept, p)
        else
            coeff = exact_mul(coeff, v.val)
        end
    end
    iszero(coeff) && return zero_node()

    stable_sort!(kept, expr_lt)
    isone(coeff) || pushfirst!(kept, SymExpr.ENum(coeff))
    isempty(kept) && return one_node()
    length(kept) == 1 && return @inbounds kept[1]
    return emul_owned(kept)
end

emul(args::Vector{Expression})::Expression = Expression(emul_node(SymExprT[a.node for a in args]))

function checked_exponent(k::Real)::Int
    typemin(Int) < k <= typemax(Int) || throw(
        ArgumentError("an integer exponent must fit in an `Int`, got $k"),
    )
    return Int(k)
end

function epow_node(base::SymExprT, k::Int)::SymExprT
    k == 0 && return one_node()
    k == 1 && return base
    return @match base begin
        SymExpr.ENum(val) => SymExpr.ENum(exact_power(val, k))
        SymExpr.EPow(b, exp) => epow_node(b, checked_exponent(widemul(exp, k)))
        # (a*b)^k = a^k * b^k keeps powers next to their base for CSE.
        SymExpr.EMul(args) =>
            emul_node(SymExprT[epow_node(a, k) for a in args])
        _ => SymExpr.EPow(base, k)
    end
end

epow(base::Expression, k::Int)::Expression = Expression(epow_node(base.node, k))

# The exact power has about `|k|` times the bits of `val`, so a power whose `ComplexF64`
# rounding overflows, or whose exact value outgrows `MAX_CONSTANT_BITS`, is rejected
# before it is computed.
const MAX_CONSTANT_BITS = 1 << 16

function exact_power(val::ExactConstant, k::Int)::ExactConstant
    k < 0 && iszero(val) && throw(ArgumentError("a negative power of zero is not finite"))
    (iszero(val) || isone(val) || k == 0) && return k == 0 ? ONE_EXACT : val
    if is_minus_one(val)
        return isodd(k) ? val : ONE_EXACT
    elseif val == IM_EXACT || val == MINUS_IM_EXACT
        r = mod(val == IM_EXACT ? k : -k, 4)
        r == 0 && return ONE_EXACT
        r == 1 && return IM_EXACT
        r == 2 && return MINUS_ONE_EXACT
        return MINUS_IM_EXACT
    end
    scale = log2(abs(to_complex_f64(val)))
    k * scale > 1025 && throw(
        ArgumentError("the constant $(show_number_string(val))^$k is not finite in ComplexF64"),
    )
    abs(widen(k)) * constant_bits(val) > MAX_CONSTANT_BITS && throw(
        ArgumentError(
            "the constant $(show_number_string(val))^$k has more than " *
                "$MAX_CONSTANT_BITS bits and is not kept exactly",
        ),
    )
    big_val = to_big_exact(val)
    big_res = k < 0 ? inv(big_val)^(-widen(k)) : big_val^widen(k)
    res = exact_from_big(big_res)
    isfinite(to_complex_f64(res)) || throw(
        ArgumentError("the constant $(show_number_string(val))^$k is not finite in ComplexF64"),
    )
    return res
end

show_number_string(val::ExactConstant)::String = sprint(show_number, val, 3)

# A rational power of a constant has no exact value in general, so it stays unevaluated.
function erpow_node(base::SymExprT, r::ExactConstant)::SymExprT
    # An integer-valued exponent belongs in `EPow`, which the degree, numerator
    # and power-collection paths all read.
    is_real_integer(r) && return epow_node(base, checked_real_int(r))
    return SymExpr.ERPow(base, r)
end

function unary_name(kind::SUnaryKind.T)::String
    kind == SUnaryKind.UNARY_SQRT && return "sqrt"
    kind == SUnaryKind.UNARY_SIN && return "sin"
    kind == SUnaryKind.UNARY_COS && return "cos"
    kind == SUnaryKind.UNARY_EXP && return "exp"
    kind == SUnaryKind.UNARY_LOG && return "log"
    kind == SUnaryKind.UNARY_TAN && return "tan"
    kind == SUnaryKind.UNARY_ASIN && return "asin"
    kind == SUnaryKind.UNARY_ACOS && return "acos"
    kind == SUnaryKind.UNARY_ATAN && return "atan"
    kind == SUnaryKind.UNARY_SINH && return "sinh"
    kind == SUnaryKind.UNARY_COSH && return "cosh"
    return "tanh"
end

# A function of a constant is evaluated only where its value is exact; elsewhere it stays
# unevaluated, so that no rounding enters the expression.
function efn_node(kind::SUnaryKind.T, arg::SymExprT)::SymExprT
    v = expr_number(arg)
    v.found || return SymExpr.EFn(kind, arg)
    value = exact_unary(kind, v.val)
    value.found || return SymExpr.EFn(kind, arg)
    return SymExpr.ENum(value.val)
end

function exact_unary(kind::SUnaryKind.T, val::ExactConstant)::ExprNumber
    if kind == SUnaryKind.UNARY_SQRT
        ok, root = exact_sqrt_real(val)
        return ExprNumber(ok, root)
    end
    if iszero(val)
        kind in (SUnaryKind.UNARY_COS, SUnaryKind.UNARY_COSH, SUnaryKind.UNARY_EXP) &&
            return ExprNumber(true, ONE_EXACT)
        kind in (SUnaryKind.UNARY_LOG, SUnaryKind.UNARY_ACOS) || return ExprNumber(true, val)
    end
    isone(val) && kind in (SUnaryKind.UNARY_LOG, SUnaryKind.UNARY_ACOS) &&
        return ExprNumber(true, ZERO_EXACT)
    return ExprNumber(false, val)
end

Base.:+(a::Expression, b::Expression)::Expression =
    Expression(eadd_node(SymExprT[a.node, b.node]))
Base.:*(a::Expression, b::Expression)::Expression =
    Expression(emul_node(SymExprT[a.node, b.node]))
Base.:-(a::Expression)::Expression =
    Expression(emul_node(SymExprT[MINUS_ONE_NODE, a.node]))
Base.:-(a::Expression, b::Expression)::Expression =
    Expression(eadd_node(SymExprT[a.node, (-b).node]))
Base.:/(a::Expression, b::Expression)::Expression =
    Expression(emul_node(SymExprT[a.node, epow_node(b.node, -1)]))
Base.inv(a::Expression)::Expression = Expression(epow_node(a.node, -1))
Base.:^(a::Expression, k::Integer)::Expression =
    Expression(epow_node(a.node, checked_exponent(k)))
Base.literal_pow(::typeof(^), a::Expression, ::Val{K}) where {K} =
    Expression(epow_node(a.node, checked_exponent(K)))
Base.sqrt(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_SQRT, a.node))
Base.sin(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_SIN, a.node))
Base.cos(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_COS, a.node))
# The coupled sin/cos Taylor recurrence asks for both at once, and Base's generic
# `sincos` would route a symbolic argument through `float`.
Base.sincos(a::Expression)::Tuple{Expression, Expression} = (sin(a), cos(a))
Base.exp(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_EXP, a.node))
Base.log(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_LOG, a.node))
Base.tan(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_TAN, a.node))
Base.asin(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_ASIN, a.node))
Base.acos(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_ACOS, a.node))
Base.atan(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_ATAN, a.node))
Base.sinh(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_SINH, a.node))
Base.cosh(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_COSH, a.node))
Base.tanh(a::Expression)::Expression = Expression(efn_node(SUnaryKind.UNARY_TANH, a.node))

Base.:^(a::Expression, r::Real)::Expression = Expression(erpow_node(a.node, checked_constant(r)))
Base.:^(a::Expression, r::Complex)::Expression =
    Expression(erpow_node(a.node, checked_constant(r)))
# Disambiguates against `^(::Number, ::Rational)`.
Base.:^(a::Expression, r::Rational)::Expression =
    Expression(erpow_node(a.node, checked_constant(r)))

# The exponent has to be numeric: the tape has no instruction for a symbolic one.
function Base.:^(a::Expression, b::Expression)::Expression
    v = expr_number(b.node)
    v.found || throw(ArgumentError("only numeric exponents are supported, got $(b)"))
    return Expression(erpow_node(a.node, v.val))
end

# Laplace expansion along the first row: the generic `det` needs `abs` to pick a
# pivot, which a symbolic entry has no method for.
function LinearAlgebra.det(A::AbstractMatrix{Expression})::Expression
    m, n = size(A)
    m == n || throw(DimensionMismatch("matrix is not square: dimensions are $(size(A))"))
    n == 0 && return one(Expression)
    n == 1 && return @inbounds A[1, 1]
    if n == 2
        @inbounds return A[1, 1] * A[2, 2] - A[2, 1] * A[1, 2]
    end
    terms = SymExprT[]
    rows = 2:n
    for j in 1:n
        @inbounds a = A[1, j]
        iszero(a) && continue
        cols = [k for k in 1:n if k != j]
        minor = LinearAlgebra.det(@view A[rows, cols])
        push!(terms, (isodd(j) ? a * minor : -(a * minor)).node)
    end
    isempty(terms) && return zero(Expression)
    return Expression(eadd_node(terms))
end

const SUBSCRIPTS = ('₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉')
const SUBSCRIPT_MAP = Dict{Char, Char}(first(string(i)) => SUBSCRIPTS[i + 1] for i in 0:9)
const SUBSCRIPT_TO_INT = Dict{Char, Int}(SUBSCRIPTS[i + 1] => i for i in 0:9)

"""
    map_subscripts(index) -> String

The digits of `index` as Unicode subscripts, as in `"₁₂"` for `12`.
"""
map_subscripts(index)::String = join(SUBSCRIPT_MAP[c] for c in string(index))

"""
    variable(name)
    variable(name, indices::Integer...)

The variable called `name`, with the `indices` appended as subscripts separated by `₋`.
"""
variable(name::Union{Symbol, AbstractString})::Expression =
    Expression(SymExpr.EVar(Symbol(name)))
function variable(name::Union{Symbol, AbstractString}, indices::Integer...)::Expression
    return Expression(SymExpr.EVar(Symbol(name, join(map_subscripts.(indices), "₋"))))
end

"""
    variable_array(prefix, indices...) -> Array{Expression}

The array of [`variable`](@ref)`(prefix, i...)` over the product of the index ranges `indices`.
"""
function variable_array(prefix::Union{Symbol, AbstractString}, indices...)
    return map(i -> variable(prefix, i...), Iterators.product(indices...))
end

function build_var(var, unique::Bool)::Tuple{Symbol, Expr}
    if var isa Symbol
        name = unique ? Symbol(String(gensym(var))[3:end]) : var
        return var, :($(esc(var)) = $(variable)($(QuoteNode(name))))
    end
    var isa Base.Expr ||
        throw(ArgumentError("expected $(var) to be a variable name"))
    Base.Meta.isexpr(var, :ref) ||
        throw(ArgumentError("expected $(var) to be of the form varname[idxset]"))
    length(var.args) >= 2 ||
        throw(ArgumentError("expected $(var) to have at least one index set"))
    varname = var.args[1]
    varname isa Symbol ||
        throw(ArgumentError("expected $(varname) to be a variable name"))
    prefix = unique ? String(gensym(varname))[3:end] : string(varname)
    return varname,
        :($(esc(varname)) = $(variable_array)($prefix, $(esc.(var.args[2:end])...)))
end

function build_vars(args, unique::Bool)
    names = Symbol[]
    exprs = Any[]
    for arg in args
        subargs = (arg isa Base.Expr && arg.head === :tuple) ? arg.args : (arg,)
        for sub in subargs
            (name, ex) = build_var(sub, unique)
            push!(names, name)
            push!(exprs, ex)
        end
    end
    return names, exprs
end

"""
    @var variable1 variable2 ...

Declare symbolic variables and bind them to the given names. Indexing notation
creates arrays of variables.

```julia-repl
julia> @var a x[1:2];

julia> a * x[1] + x[2]^2
a*x₁ + x₂^2
```
"""
macro var(args...)
    names, exprs = build_vars(args, false)
    return Base.Expr(:block, exprs..., Base.Expr(:tuple, esc.(names)...))
end

"""
    @unique_var variable1 variable2 ...

Like [`@var`](@ref), but the generated names are made unique so they cannot
collide with user variables. The Julia bindings still use the declared names.
"""
macro unique_var(args...)
    names, exprs = build_vars(args, true)
    return Base.Expr(:block, exprs..., Base.Expr(:tuple, esc.(names)...))
end

"""
    unique_variable(name, vars, params) -> Expression

A variable called `name`, or `name##k` for the smallest `k ≥ 0`, that occurs in neither `vars` nor `params`.
"""
function unique_variable(
        name::Union{Symbol, AbstractString},
        vars::AbstractVector{Expression},
        params::AbstractVector{Expression},
    )::Expression
    v = variable(name)
    k = 0
    while v in vars || v in params
        v = variable(string(name, "##", k))
        k += 1
    end
    return v
end

function variable_sort_key(e::Expression)::Tuple{String, Vector{Int}}
    name = string(Symbol(e))
    sub_start = findfirst(c -> c in SUBSCRIPTS, name)
    sub_start === nothing && return (name, Int[])
    base = name[1:prevind(name, sub_start)]
    indices = Int[]
    for part in split(name[sub_start:end], "₋")
        value = 0
        for c in part
            digit = get(SUBSCRIPT_TO_INT, c, -1)
            digit < 0 && return (name, Int[])
            value = 10 * value + digit
        end
        push!(indices, value)
    end
    return (base, indices)
end

variable_key_lt(
    a::Tuple{Tuple{String, Vector{Int}}, Expression},
    b::Tuple{Tuple{String, Vector{Int}}, Expression},
)::Bool = isless(a[1], b[1])

function collect_expr_variables!(
        acc::Vector{Expression}, seen::Set{Symbol}, e::SymExprT,
    )::Nothing
    @match e begin
        SymExpr.EVar(name) => if !(name in seen)
            push!(seen, name)
            push!(acc, Expression(e))
        end
        SymExpr.EAdd(args) => for a in args
            collect_expr_variables!(acc, seen, a)
        end
        SymExpr.EMul(args) => for a in args
            collect_expr_variables!(acc, seen, a)
        end
        SymExpr.EPow(base, _) => collect_expr_variables!(acc, seen, base)
        SymExpr.ERPow(base, _) => collect_expr_variables!(acc, seen, base)
        SymExpr.EFn(_, arg) => collect_expr_variables!(acc, seen, arg)
        _ => nothing
    end
    return nothing
end

"""
    variables(expr; parameters = Expression[]) -> Vector{Expression}
    variables(exprs::AbstractVector; parameters = Expression[]) -> Vector{Expression}

All variables occurring in `expr`, sorted by name and index, with `parameters`
removed.
"""
function variables(
        e::Expression; parameters::AbstractVector{Expression} = Expression[],
    )::Vector{Expression}
    return variables(Expression[e]; parameters = parameters)
end

function variables(
        exprs::AbstractVector{Expression};
        parameters::AbstractVector{Expression} = Expression[],
    )::Vector{Expression}
    acc = Expression[]
    seen = Set{Symbol}()
    for e in exprs
        collect_expr_variables!(acc, seen, e.node)
    end
    if !isempty(parameters)
        param_names = Set{Symbol}(Symbol(p) for p in parameters)
        filter!(v -> !(Symbol(v) in param_names), acc)
    end
    if length(acc) > 1
        keyed = Tuple{Tuple{String, Vector{Int}}, Expression}[
            (variable_sort_key(v), v) for v in acc
        ]
        stable_sort!(keyed, variable_key_lt)
        for i in eachindex(acc)
            acc[i] = keyed[i][2]
        end
    end
    return acc
end

# Named wrapper for callers whose `variables` keyword shadows the `variables` function.
"""
    default_variables(exprs, params) -> Vector{Expression}

The variables of `exprs` (symbolic [`Expression`](@ref)s or MultivariatePolynomials
polynomials or rational functions) other than `params`, in canonical order.
"""
default_variables(
    exprs::AbstractVector{Expression}, params::AbstractVector{Expression},
)::Vector{Expression} = variables(exprs; parameters = params)

function differentiate_node(e::SymExprT, v::Symbol)::SymExprT
    return @match e begin
        SymExpr.ENum(_) => zero_node()
        SymExpr.EVar(name) => name === v ? one_node() : zero_node()
        SymExpr.EAdd(args) =>
            eadd_node(SymExprT[differentiate_node(a, v) for a in args])
        SymExpr.EMul(args) => begin
            xs = args
            terms = SymExprT[]
            for i in eachindex(xs)
                da = differentiate_node(xs[i], v)
                iszero_node(da) && continue
                factors = SymExprT[da]
                for j in eachindex(xs)
                    j == i && continue
                    push!(factors, xs[j])
                end
                push!(terms, emul_node(factors))
            end
            eadd_node(terms)
        end
        SymExpr.EPow(base, exp) => begin
            b = base
            db = differentiate_node(b, v)
            iszero_node(db) && return zero_node()
            emul_node(SymExprT[SymExpr.ENum(exact_constant(exp)), epow_node(b, exp - 1), db])
        end
        SymExpr.ERPow(base, exp) => begin
            b = base
            db = differentiate_node(b, v)
            iszero_node(db) && return zero_node()
            emul_node(
                SymExprT[
                    SymExpr.ENum(exp), erpow_node(b, exact_sub(exp, ONE_EXACT)), db,
                ],
            )
        end
        SymExpr.EFn(kind, arg) => begin
            a = arg
            da = differentiate_node(a, v)
            iszero_node(da) && return zero_node()
            emul_node(SymExprT[unary_derivative(kind, a), da])
        end
    end
end

differentiate_expression(e::Expression, v::Symbol)::Expression =
    Expression(differentiate_node(e.node, v))

function unary_derivative(kind::SUnaryKind.T, a::SymExprT)::SymExprT
    neg_one = MINUS_ONE_NODE
    if kind == SUnaryKind.UNARY_SQRT
        return emul_node(
            SymExprT[
                HALF_NODE, epow_node(efn_node(SUnaryKind.UNARY_SQRT, a), -1),
            ],
        )
    elseif kind == SUnaryKind.UNARY_SIN
        return efn_node(SUnaryKind.UNARY_COS, a)
    elseif kind == SUnaryKind.UNARY_COS
        return emul_node(SymExprT[neg_one, efn_node(SUnaryKind.UNARY_SIN, a)])
    elseif kind == SUnaryKind.UNARY_EXP
        return efn_node(SUnaryKind.UNARY_EXP, a)
    elseif kind == SUnaryKind.UNARY_LOG
        return epow_node(a, -1)
    elseif kind == SUnaryKind.UNARY_TAN
        return eadd_node(
            SymExprT[one_node(), epow_node(efn_node(SUnaryKind.UNARY_TAN, a), 2)],
        )
    elseif kind == SUnaryKind.UNARY_ASIN
        return epow_node(efn_node(SUnaryKind.UNARY_SQRT, one_minus_square(a)), -1)
    elseif kind == SUnaryKind.UNARY_ACOS
        return emul_node(
            SymExprT[
                neg_one,
                epow_node(efn_node(SUnaryKind.UNARY_SQRT, one_minus_square(a)), -1),
            ],
        )
    elseif kind == SUnaryKind.UNARY_ATAN
        return epow_node(eadd_node(SymExprT[one_node(), epow_node(a, 2)]), -1)
    elseif kind == SUnaryKind.UNARY_SINH
        return efn_node(SUnaryKind.UNARY_COSH, a)
    elseif kind == SUnaryKind.UNARY_COSH
        return efn_node(SUnaryKind.UNARY_SINH, a)
    end
    return eadd_node(
        SymExprT[
            one_node(),
            emul_node(SymExprT[neg_one, epow_node(efn_node(SUnaryKind.UNARY_TANH, a), 2)]),
        ],
    )
end

one_minus_square(a::SymExprT)::SymExprT =
    eadd_node(SymExprT[ONE_NODE, emul_node(SymExprT[MINUS_ONE_NODE, epow_node(a, 2)])])

"""
    differentiate(f::Expression, v::Expression) -> Expression
    differentiate(f::Expression, v::AbstractVector{Expression}) -> Vector{Expression}
    differentiate(f::AbstractVector{Expression}, v::AbstractVector{Expression}) -> Matrix{Expression}

Symbolic derivative of `f` with respect to the variable(s) `v`.
"""
differentiate(f::Expression, v::Expression)::Expression = differentiate_expression(f, Symbol(v))

differentiate(f::Expression, v::AbstractVector{Expression})::Vector{Expression} =
    Expression[differentiate_expression(f, Symbol(vi)) for vi in v]

function differentiate(
        f::AbstractVector{Expression}, v::Expression,
    )::Vector{Expression}
    return Expression[differentiate_expression(fi, Symbol(v)) for fi in f]
end

function differentiate(
        f::AbstractVector{Expression}, v::AbstractVector{Expression},
    )::Matrix{Expression}
    return Expression[differentiate_expression(f[i], Symbol(v[j])) for i in eachindex(f), j in eachindex(v)]
end

function substitute_node(e::SymExprT, map::Dict{Symbol, SymExprT})::SymExprT
    return @match e begin
        SymExpr.ENum(_) => e
        SymExpr.EVar(name) => get(map, name, e)
        SymExpr.EAdd(args) =>
            eadd_node(SymExprT[substitute_node(a, map) for a in args])
        SymExpr.EMul(args) =>
            emul_node(SymExprT[substitute_node(a, map) for a in args])
        SymExpr.EPow(base, exp) => epow_node(substitute_node(base, map), exp)
        SymExpr.ERPow(base, exp) => erpow_node(substitute_node(base, map), exp)
        SymExpr.EFn(kind, arg) => efn_node(kind, substitute_node(arg, map))
    end
end

substitute_symbols(e::Expression, map::Dict{Symbol, SymExprT})::Expression =
    Expression(substitute_node(e.node, map))

function substitution_map(pairs)::Dict{Symbol, SymExprT}
    map = Dict{Symbol, SymExprT}()
    for pair in pairs
        lhs = first(pair)
        rhs = last(pair)
        if lhs isa Expression
            map[Symbol(lhs)] = convert(Expression, rhs).node
        else
            length(lhs) == length(rhs) ||
                throw(ArgumentError("substitution lhs and rhs must have equal length"))
            for (l, r) in zip(lhs, rhs)
                map[Symbol(l)] = convert(Expression, r).node
            end
        end
    end
    return map
end

"""
    subs(f, pairs...)

Substitute variables in `f`. Each pair maps either a single variable or a vector
of variables to replacement expressions or numbers.

A dictionary of the same pairs is accepted in place of the pair arguments.

```julia
@var x y
subs(x^2 + y, x => y + 1)
subs([x / y], [x, y] => [1, 2])
subs(x^2 + y, Dict(x => 2, y => 3))
```
"""
subs(f::Expression, pairs::Pair...)::Expression = substitute_symbols(f, substitution_map(pairs))

function subs(f::AbstractArray{Expression}, pairs::Pair...)
    map = substitution_map(pairs)
    return Base.map(fi -> substitute_symbols(fi, map), f)
end

subs(f::Expression, pairs::AbstractDict)::Expression = substitute_symbols(f, substitution_map(pairs))

function subs(f::AbstractArray{Expression}, pairs::AbstractDict)
    map = substitution_map(pairs)
    return Base.map(fi -> substitute_symbols(fi, map), f)
end

@inline function split_int_power(e::SymExprT)::Tuple{SymExprT, Int}
    return @match e begin
        SymExpr.EPow(base, exp) => (base, exp)
        _ => (e, 1)
    end
end

# Denominators built here are products of integer powers of atomic factors (including
# non-integer powers like `x^1.5`), so only `EPow` splits into `base^k`.
function den_powers(d::SymExprT)::Tuple{ExactConstant, Dict{SymExprT, Int}}
    coeff = ONE_EXACT
    powers = Dict{SymExprT, Int}()
    factors = @match d begin
        SymExpr.EMul(args) => args
        _ => SymExprT[d]
    end
    for f in factors
        v = expr_number(f)
        if v.found
            coeff = exact_mul(coeff, v.val)
            continue
        end
        (base, k) = split_int_power(f)
        powers[base] = get(powers, base, 0) + k
    end
    return coeff, powers
end

function num_den_add(args::Vector{SymExprT})::Tuple{SymExprT, SymExprT}
    nums = Vector{SymExprT}(undef, length(args))
    dens = Vector{Dict{SymExprT, Int}}(undef, length(args))
    max_powers = Dict{SymExprT, Int}()
    for (i, a) in enumerate(args)
        (p, q) = num_den_node(a)
        (c, powers) = den_powers(q)
        nums[i] = isone(c) ? p : emul_node(SymExprT[SymExpr.ENum(inv(c)), p])
        dens[i] = powers
        for (base, k) in powers
            max_powers[base] = max(get(max_powers, base, 0), k)
        end
    end
    isempty(max_powers) && return eadd_node(nums), one_node()

    for i in eachindex(nums)
        factors = SymExprT[nums[i]]
        for (base, k) in max_powers
            missing_power = k - get(dens[i], base, 0)
            missing_power > 0 && push!(factors, epow_node(base, missing_power))
        end
        nums[i] = emul_node(factors)
    end
    return eadd_node(nums), emul_node(SymExprT[epow_node(b, k) for (b, k) in max_powers])
end

function num_den_node(f::SymExprT)::Tuple{SymExprT, SymExprT}
    return @match f begin
        SymExpr.EAdd(args) => num_den_add(args)
        SymExpr.EMul(args) => begin
            num = one_node()
            den = one_node()
            for a in args
                (p, q) = num_den_node(a)
                num = emul_node(SymExprT[num, p])
                den = emul_node(SymExprT[den, q])
            end
            (num, den)
        end
        SymExpr.EPow(base, exp) => begin
            (p, q) = num_den_node(base)
            exp > 0 ? (epow_node(p, exp), epow_node(q, exp)) :
                (epow_node(q, -exp), epow_node(p, -exp))
        end
        # Literals, variables, a non-integer power and the unary functions have no
        # rational normal form, so they are their own numerator.
        _ => (f, one_node())
    end
end

"""
    num_den(f::Expression) -> (num, den)

Numerator and denominator of `f`, such that `f` equals `num / den`.

Denominator bases are compared structurally and never factored, so `(x - 1)^2`
and `x^2 - 2x + 1` count as different bases: `num_den((x - 1)^2 / (x^2 - 2x + 1))`
returns `x^2 - 2x + 1` as its denominator.

```julia
@var x y
num_den(x / (y - 1) + y)   # (x + y*(-1 + y), -1 + y)
```
"""
function num_den(f::Expression)::Tuple{Expression, Expression}
    num, den = num_den_node(f.node)
    return Expression(num), Expression(den)
end

# `NOT_POLYNOMIAL` marks an expression not polynomial in the weighted variables or using
# one of unknown (negative) weight; real degree bounds are non-negative.
const NOT_POLYNOMIAL = (-1, -1)

function degree_bounds(
        e::SymExprT, weights::Dict{Symbol, Int},
    )::Tuple{Int, Int}
    return @match e begin
        SymExpr.ENum(_) => (0, 0)
        SymExpr.EVar(name) => begin
            w = get(weights, name, 0)
            w < 0 ? NOT_POLYNOMIAL : (w, w)
        end
        SymExpr.EAdd(args) => begin
            lo = typemax(Int)
            hi = 0
            for a in args
                bounds = degree_bounds(a, weights)
                bounds == NOT_POLYNOMIAL && return NOT_POLYNOMIAL
                lo = min(lo, bounds[1])
                hi = max(hi, bounds[2])
            end
            (lo, hi)
        end
        SymExpr.EMul(args) => begin
            lo = 0
            hi = 0
            for a in args
                bounds = degree_bounds(a, weights)
                bounds == NOT_POLYNOMIAL && return NOT_POLYNOMIAL
                lo += bounds[1]
                hi += bounds[2]
            end
            (lo, hi)
        end
        SymExpr.EPow(base, exp) => begin
            bounds = degree_bounds(base, weights)
            bounds == NOT_POLYNOMIAL && return NOT_POLYNOMIAL
            bounds == (0, 0) && return (0, 0)
            exp < 0 && return NOT_POLYNOMIAL
            (exp * bounds[1], exp * bounds[2])
        end
        SymExpr.ERPow(base, _) => begin
            bounds = degree_bounds(base, weights)
            bounds == NOT_POLYNOMIAL && return NOT_POLYNOMIAL
            bounds == (0, 0) ? (0, 0) : NOT_POLYNOMIAL
        end
        SymExpr.EFn(_, arg) => begin
            bounds = degree_bounds(arg, weights)
            bounds == NOT_POLYNOMIAL && return NOT_POLYNOMIAL
            bounds == (0, 0) ? (0, 0) : NOT_POLYNOMIAL
        end
    end
end

unit_weights(vars::AbstractVector{Expression})::Dict{Symbol, Int} =
    Dict{Symbol, Int}(Symbol(v) => 1 for v in vars)

"""
    is_polynomial(f::Expression, vars) -> Bool

Whether `f` is a polynomial in `vars`, whose coefficients may be any expressions
free of `vars`. [`degree`](@ref) is defined exactly when this holds.
"""
is_polynomial(f::Expression, vars::AbstractVector{Expression})::Bool =
    degree_bounds(f.node, unit_weights(vars)) != NOT_POLYNOMIAL

"""
    degree(f::Expression, vars) -> Int

Upper bound on the total degree of `f` in `vars`. Throws an `ArgumentError` when
`f` is not polynomial in `vars`; [`is_polynomial`](@ref) tests for that.
"""
function degree(f::Expression, vars::AbstractVector{Expression})::Int
    bounds = degree_bounds(f.node, unit_weights(vars))
    bounds == NOT_POLYNOMIAL &&
        throw(ArgumentError("`$f` is not polynomial in $(join(vars, ", "))."))
    return bounds[2]
end

"""
    expression_degrees(exprs, vars) -> (degrees, homogeneous)

The total degree of each expression in `vars`, and whether every expression is homogeneous in them. Throws an `ArgumentError` for an expression that is not polynomial in `vars`.
"""
expression_degrees(
    exprs::AbstractVector{Expression}, vars::AbstractVector{Expression},
)::Tuple{Vector{Int}, Bool} = weighted_degrees(exprs, unit_weights(vars))

"""
    variable_group_degrees(polys, variables, groups) -> (D, group_homogeneous)

The degree `D[j, i]` of `polys[i]` in the variables `variables[groups[j]]`, and a
`Vector{Bool}` whose `j`-th entry is whether every polynomial is homogeneous in group `j`.
"""
@noinline function variable_group_degrees(
        polys::Vector{Expression}, variables::Vector{Expression},
        groups::Vector{Vector{Int}},
    )::Tuple{Matrix{Int}, Vector{Bool}}
    D = Matrix{Int}(undef, length(groups), length(polys))
    group_homogeneous = Vector{Bool}(undef, length(groups))
    for (j, group) in enumerate(groups)
        degs, hom = expression_degrees(polys, variables[group])
        D[j, :] .= degs
        group_homogeneous[j] = hom
    end
    return D, group_homogeneous
end

"""
    weighted_degrees(exprs, weights) -> (degrees, homogeneous)

The degree of each expression when the variable named `v` has degree `weights[v]` and every other symbol degree 0, and whether every expression is weighted homogeneous.
"""
function weighted_degrees(
        exprs::AbstractVector{Expression}, weights::Dict{Symbol, Int},
    )::Tuple{Vector{Int}, Bool}
    degs = Vector{Int}(undef, length(exprs))
    homogeneous = true
    for i in eachindex(exprs)
        bounds = degree_bounds(exprs[i].node, weights)
        if bounds == NOT_POLYNOMIAL
            degs[i] = -1
            homogeneous = false
        else
            degs[i] = bounds[2]
            homogeneous &= bounds[1] == bounds[2]
        end
    end
    return degs, homogeneous
end

function has_real_coefficients_node(e::SymExprT)::Bool
    return @match e begin
        SymExpr.ENum(val) => isreal(val)
        SymExpr.EVar(_) => true
        SymExpr.EAdd(args) => all(has_real_coefficients_node, args)
        SymExpr.EMul(args) => all(has_real_coefficients_node, args)
        SymExpr.EPow(base, _) => has_real_coefficients_node(base)
        SymExpr.ERPow(base, exp) => isreal(exp) && (
            is_constant_node(base) ? number_in(base, is_real_positive) :
                has_real_coefficients_node(base)
        )
        SymExpr.EFn(kind, arg) => is_constant_node(arg) ?
            real_function_of_constant(kind, arg) : has_real_coefficients_node(arg)
    end
end

# A function or rational power of a constant is left unevaluated, so its value is
# real only where its argument provably lies in the function's real domain; a
# nested constant is not decided and counts as not real.
function real_function_of_constant(kind::SUnaryKind.T, arg::SymExprT)::Bool
    kind == SUnaryKind.UNARY_SQRT && return number_in(arg, is_real_nonnegative)
    kind == SUnaryKind.UNARY_LOG && return number_in(arg, is_real_positive)
    (kind == SUnaryKind.UNARY_ASIN || kind == SUnaryKind.UNARY_ACOS) &&
        return number_in(arg, is_real_in_unit_interval)
    return has_real_coefficients_node(arg)
end

number_in(e::SymExprT, accepts::F) where {F} = @match e begin
    SymExpr.ENum(val) => accepts(val)
    _ => false
end

"""
    has_real_coefficients(e::Expression) -> Bool
    has_real_coefficients(exprs::AbstractVector{Expression}) -> Bool

Whether every numeric coefficient of `e`, or of every expression in `exprs`, is real.
A function or rational power of a constant counts only when the constant lies in its
real domain, and every symbol is taken to be a real variable: substitute the values of
parameters first, since a function of a real parameter can leave the reals.
"""
has_real_coefficients(e::Expression)::Bool = has_real_coefficients_node(e.node)

function has_real_coefficients(exprs::AbstractVector{Expression})::Bool
    for e in exprs
        has_real_coefficients(e) || return false
    end
    return true
end

# Bounds the ℓ1 norm of the coefficients of a polynomial from above, exactly when nothing cancels.
function expression_scale_node(e::SymExprT)::Float64
    return @match e begin
        SymExpr.ENum(val) => abs(to_complex_f64(val))
        SymExpr.EVar(_) => 1.0
        SymExpr.EAdd(args) => begin
            s = 0.0
            for a in args
                s += expression_scale_node(a)
            end
            s
        end
        SymExpr.EMul(args) => begin
            s = 1.0
            for a in args
                s *= expression_scale_node(a)
            end
            s
        end
        SymExpr.EPow(base, exp) => expression_scale_node(base)^exp
        SymExpr.ERPow(base, exp) => expression_scale_node(base)^real_to_f64(exp)
        SymExpr.EFn(kind, arg) =>
            kind == SUnaryKind.UNARY_SQRT ? sqrt(expression_scale_node(arg)) : 1.0
    end
end

"""
    expression_scale(e::Expression) -> Float64

An upper bound on the ℓ¹ norm of the coefficients of `e`, exact when no terms cancel.
"""
expression_scale(e::Expression)::Float64 = expression_scale_node(e.node)

function divide_coefficient_node(term::SymExprT, scale::Float64)::SymExprT
    scale_exact = exact_constant(scale)
    @match term begin
        SymExpr.ENum(val) => return SymExpr.ENum(exact_div(val, scale_exact))
        _ => nothing
    end
    base, c = split_coefficient(term)
    return emul_node(SymExprT[SymExpr.ENum(exact_div(c, scale_exact)), base])
end

"""
    divide_coefficients(e::Expression, scale::Float64) -> Expression

`e` with the coefficient of every term divided by `scale`.
"""
function divide_coefficients(e::Expression, scale::Float64)::Expression
    (isfinite(scale) && !iszero(scale)) ||
        throw(ArgumentError("scale must be finite and nonzero, got $scale"))
    isone(scale) && return e
    terms = @match e.node begin
        SymExpr.EAdd(args) => args::Vector{SymExprT}
        _ => SymExprT[e.node]
    end
    return Expression(eadd_node(SymExprT[divide_coefficient_node(t, scale) for t in terms]))
end

# `prec` is the binding of the surrounding operator, as in `show_expr`: a power's base
# or exponent (3) parenthesizes a negative or a quotient.
function show_number(io::IO, val::ExactConstant, prec::Int = 0)::Nothing
    z = to_big_exact(val)
    if iszero(imag(z))
        show_real(io, real(z), prec)
    else
        print(io, "(")
        show_real(io, real(z), 1)
        print(io, " + ")
        show_real(io, imag(z), 2)
        print(io, "*im)")
    end
    return nothing
end

# A value a `Float64` holds exactly prints as one, so that `0.1` reads back as typed.
function show_real(io::IO, r::Rational{BigInt}, prec::Int)::Nothing
    quotient = !isinteger(r) && Float64(r) != r
    wrap = prec >= 3 && (r < 0 || quotient)
    wrap && print(io, "(")
    if isinteger(r)
        print(io, numerator(r))
    elseif !quotient
        print(io, Float64(r))
    else
        print(io, numerator(r), "//", denominator(r))
    end
    wrap && print(io, ")")
    return nothing
end

function show_expr(io::IO, e::SymExprT, prec::Int)::Nothing
    @match e begin
        SymExpr.ENum(val) => show_number(io, val, prec)
        SymExpr.EVar(name) => print(io, name)
        SymExpr.EAdd(args) => begin
            prec > 1 && print(io, "(")
            for (i, a) in enumerate(args)
                i > 1 && print(io, " + ")
                show_expr(io, a, 1)
            end
            prec > 1 && print(io, ")")
        end
        SymExpr.EMul(args) => begin
            prec > 2 && print(io, "(")
            for (i, a) in enumerate(args)
                i > 1 && print(io, "*")
                show_expr(io, a, 2)
            end
            prec > 2 && print(io, ")")
        end
        SymExpr.EPow(base, exp) => begin
            show_expr(io, base, 3)
            print(io, "^", exp)
        end
        SymExpr.ERPow(base, exp) => begin
            show_expr(io, base, 3)
            print(io, "^")
            show_number(io, exp, 3)
        end
        SymExpr.EFn(kind, arg) => begin
            print(io, unary_name(kind), "(")
            show_expr(io, arg, 0)
            print(io, ")")
        end
    end
    return nothing
end

Base.show(io::IO, e::Expression) = show_expr(io, e.node, 0)

function expression_to_sexpr(
        g::SGraph,
        e::SymExprT,
        var_to_idx::Dict{Symbol, Int},
        param_to_idx::Dict{Symbol, Int},
    )::Int32
    return @match e begin
        SymExpr.ENum(val) => sconst!(g, val)
        SymExpr.EVar(name) => begin
            idx = get(var_to_idx, name, 0)
            idx > 0 && return svar!(g, idx)
            idx = get(param_to_idx, name, 0)
            idx > 0 && return sparam!(g, idx)
            throw(unknown_symbol_error(name))
        end
        SymExpr.EAdd(args) => canonical_add(
            g, Int32[expression_to_sexpr(g, a, var_to_idx, param_to_idx) for a in args],
        )
        SymExpr.EMul(args) => canonical_mul(
            g, Int32[expression_to_sexpr(g, a, var_to_idx, param_to_idx) for a in args],
        )
        SymExpr.EPow(base, exp) =>
            spow!(g, expression_to_sexpr(g, base, var_to_idx, param_to_idx), exp)
        SymExpr.ERPow(base, exp) =>
            srpow!(g, expression_to_sexpr(g, base, var_to_idx, param_to_idx), exp)
        SymExpr.EFn(kind, arg) =>
            sunary!(g, kind, expression_to_sexpr(g, arg, var_to_idx, param_to_idx))
    end
end

function Expression(poly::MP.AbstractPolynomialLike)::Expression
    Base.@nospecialize poly
    terms = SymExprT[]
    for term in MP.terms(poly)
        coeff = checked_constant(MP.coefficient(term))
        iszero(coeff) && continue
        factors = SymExprT[SymExpr.ENum(coeff)]
        mono = MP.monomial(term)
        for (var, exp) in zip(MP.variables(mono), MP.exponents(mono))
            exp == 0 && continue
            push!(factors, epow_node(polynomial_variable(var).node, checked_exponent(exp)))
        end
        push!(terms, emul_node(factors))
    end
    return Expression(eadd_node(terms))
end

Expression(v::MP.AbstractVariable)::Expression = polynomial_variable(v)

polynomial_variable(v)::Expression = variable(Symbol(v))

function Expression(r::MP.RationalPoly)::Expression
    Base.@nospecialize r
    return Expression(numerator(r)) / Expression(denominator(r))
end

Base.convert(::Type{Expression}, p::MP.AbstractPolynomialLike)::Expression = Expression(p)
Base.convert(::Type{Expression}, r::MP.RationalPoly)::Expression = Expression(r)
