function expression_index_map(values::AbstractVector{Expression})::Dict{Symbol, Int}
    index_map = Dict{Symbol, Int}()
    for (i, value) in enumerate(values)
        index_map[Symbol(value)] = i
    end
    return index_map
end

# A sum of monomials lowers term by term in monomial order: the general lowering orders
# by full term hash, which separates products the tape compiler would fuse into a muladd.

# A monomial as `(symbol, exponent)` pairs in ascending symbol order.
const SparseMonomial = Vector{Tuple{Int, Int32}}

function monomial_coefficient!(
        exps::SparseMonomial, e::SymExprT, index::Dict{Symbol, Int},
    )::ExprNumber
    return @match e begin
        SymExpr.ENum(val) => ExprNumber(true, val)
        SymExpr.EVar(name) => add_exponent!(exps, index, name, 1)
        SymExpr.EPow(SymExpr.EVar(name), k, _) =>
            k > 0 ? add_exponent!(exps, index, name, k) : ExprNumber(false, ZERO_EXACT)
        SymExpr.EMul(args, _) => begin
            coeff = ONE_EXACT
            for a in args
                c = monomial_coefficient!(exps, a, index)
                c.found || return c
                coeff = exact_mul(coeff, c.val)
            end
            ExprNumber(true, coeff)
        end
        _ => ExprNumber(false, ZERO_EXACT)
    end
end

function add_exponent!(
        exps::SparseMonomial, index::Dict{Symbol, Int}, name::Symbol, k::Int,
    )::ExprNumber
    i = get(index, name, 0)
    i == 0 && return ExprNumber(false, ZERO_EXACT)
    push!(exps, (i, Int32(k)))
    return ExprNumber(true, ONE_EXACT)
end

function canonical_monomial(exps::SparseMonomial)::SparseMonomial
    sort!(exps)
    out = SparseMonomial()
    for (i, k) in exps
        if !isempty(out) && out[end][1] == i
            out[end] = (i, out[end][2] + k)
        else
            push!(out, (i, k))
        end
    end
    return out
end

struct MonomialSum
    found::Bool
    monomials::Vector{SparseMonomial}
    coefficients::Vector{ExactConstant}
end

not_a_monomial_sum()::MonomialSum = MonomialSum(false, SparseMonomial[], ExactConstant[])

function monomial_sum(e::Expression, index::Dict{Symbol, Int})::MonomialSum
    root = e.node
    scale = ONE_EXACT
    body = root
    nsums = 0
    for a in expression_factors(root)
        v = expr_number(a)
        if v.found
            scale = exact_mul(scale, v.val)
        elseif isa_variant(a, SymExpr.EAdd)
            nsums += 1
            body = a
        else
            nsums = 2
        end
    end
    if nsums != 1
        body = root
        scale = ONE_EXACT
    end
    terms = expression_summands(body)
    monomials = Vector{SparseMonomial}(undef, length(terms))
    c = Vector{ExactConstant}(undef, length(terms))
    exps = SparseMonomial()
    for (k, t) in enumerate(terms)
        empty!(exps)
        v = monomial_coefficient!(exps, t, index)
        v.found || return not_a_monomial_sum()
        monomials[k] = canonical_monomial(exps)
        c[k] = exact_mul(scale, v.val)
    end
    return MonomialSum(true, monomials, c)
end

# Symbols `1:nvars` are variables, the rest parameters.
function monomial_sum_sexpr(g::SGraph, s::MonomialSum, nvars::Int)::Int32
    terms = Int32[]
    for k in eachindex(s.coefficients)
        coeff = s.coefficients[k]
        iszero(coeff) && continue
        factors = Int32[]
        for (i, e32) in s.monomials[k]
            e = Int(e32)
            e == 0 && continue
            base = i <= nvars ? svar!(g, i) : sparam!(g, i - nvars)
            push!(factors, e == 1 ? base : spow!(g, base, e))
        end
        if isempty(factors)
            push!(terms, sconst!(g, coeff))
        elseif isone(coeff)
            push!(terms, length(factors) == 1 ? factors[1] : smul!(g, factors))
        else
            pushfirst!(factors, sconst!(g, coeff))
            push!(terms, smul!(g, factors))
        end
    end
    if length(terms) > 1
        keyed = Tuple{UInt64, Int32}[(monomial_hash(g, t), t) for t in terms]
        stable_sort!(keyed, isless)
        for i in eachindex(terms)
            terms[i] = keyed[i][2]
        end
    end
    return wrap_args(g, terms, sconst!(g, 0), sadd!)
end

function monomial_hash(g::SGraph, t::Int32)::UInt64
    if is_kind(g, t, SKind.S_MUL) && node_nargs(g, t) > 0 &&
            is_kind(g, node_arg(g, t, 1), SKind.S_CONST)
        args = view_args(g, t)
        length(args) == 2 && return node_hash(g, args[2])
        return mul_node_hash(g, @view args[2:end])
    end
    return node_hash(g, t)
end

function differentiate_monomials(s::MonomialSum, nvars::Int)::Vector{MonomialSum}
    derivatives = MonomialSum[MonomialSum(true, SparseMonomial[], ExactConstant[]) for _ in 1:nvars]
    for (mono, coeff) in zip(s.monomials, s.coefficients)
        for (pos, (j, e)) in enumerate(mono)
            j <= nvars || continue
            d = derivatives[j]
            dmono = copy(mono)
            if e == 1
                deleteat!(dmono, pos)
            else
                dmono[pos] = (j, e - Int32(1))
            end
            push!(d.monomials, dmono)
            push!(d.coefficients, exact_mul_int(coeff, e))
        end
    end
    return derivatives
end

function build_instruction_sequence_from_expressions(
        exprs::AbstractVector{Expression},
        variables::AbstractVector{Expression},
        parameters::AbstractVector{Expression},
        include_jacobian::Bool,
    )::InstructionSequence
    nvars = length(variables)
    nparams = length(parameters)
    output_dim = length(exprs)

    var_to_idx = expression_index_map(variables)
    param_to_idx = expression_index_map(parameters)

    symbol_index = copy(var_to_idx)
    for (name, i) in param_to_idx
        haskey(var_to_idx, name) && throw(
            ArgumentError("`$name` is declared both as a variable and as a parameter."),
        )
        symbol_index[name] = nvars + i
    end
    sums = MonomialSum[monomial_sum(e, symbol_index) for e in exprs]

    g = SGraph()
    all_exprs = Vector{Int32}(undef, output_dim)
    for i in eachindex(exprs)
        s = sums[i]
        all_exprs[i] = s.found ? monomial_sum_sexpr(g, s, nvars) :
            expression_to_sexpr(g, exprs[i].node, var_to_idx, param_to_idx)
    end

    if include_jacobian
        derivatives = Vector{MonomialSum}[
            s.found ? differentiate_monomials(s, nvars) : MonomialSum[] for s in sums
        ]
        # Column-major: all equations for variable 1, then variable 2, ...
        for (j, v) in enumerate(variables)
            sym = Symbol(v)
            for (i, f) in enumerate(exprs)
                push!(
                    all_exprs, if sums[i].found
                        monomial_sum_sexpr(g, derivatives[i][j], nvars)
                    else
                        expression_to_sexpr(g, differentiate_node(f.node, sym), var_to_idx, param_to_idx)
                    end,
                )
            end
        end
    end

    replacements, reduced_exprs = cse(g, all_exprs)
    return compile_to_instructions(g, replacements, reduced_exprs, nvars, nparams, output_dim)
end
