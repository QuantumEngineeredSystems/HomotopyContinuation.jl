# Nodes are interned in one `SGraph`, so structurally equal expressions share one
# `Int32` id and CSE compares, hashes and collects integers.

@enumx SFuncKind::Int8 begin
    SFUNC_ADD
    SFUNC_MUL
end

@enumx SUnaryKind::Int8 begin
    UNARY_SQRT
    UNARY_SIN
    UNARY_COS
    UNARY_EXP
    UNARY_LOG
    UNARY_TAN
    UNARY_ASIN
    UNARY_ACOS
    UNARY_ATAN
    UNARY_SINH
    UNARY_COSH
    UNARY_TANH
end

@inline function unary_op_type(kind::SUnaryKind.T)::OpType.T
    kind == SUnaryKind.UNARY_SQRT && return OpType.OP_SQRT
    kind == SUnaryKind.UNARY_SIN && return OpType.OP_SIN
    kind == SUnaryKind.UNARY_COS && return OpType.OP_COS
    kind == SUnaryKind.UNARY_EXP && return OpType.OP_EXP
    kind == SUnaryKind.UNARY_LOG && return OpType.OP_LOG
    kind == SUnaryKind.UNARY_TAN && return OpType.OP_TAN
    kind == SUnaryKind.UNARY_ASIN && return OpType.OP_ASIN
    kind == SUnaryKind.UNARY_ACOS && return OpType.OP_ACOS
    kind == SUnaryKind.UNARY_ATAN && return OpType.OP_ATAN
    kind == SUnaryKind.UNARY_SINH && return OpType.OP_SINH
    kind == SUnaryKind.UNARY_COSH && return OpType.OP_COSH
    return OpType.OP_TANH
end

@inline function apply_unary(kind::SUnaryKind.T, val::ComplexF64)::ComplexF64
    kind == SUnaryKind.UNARY_SQRT && return sqrt(val)
    kind == SUnaryKind.UNARY_SIN && return sin(val)
    kind == SUnaryKind.UNARY_COS && return cos(val)
    kind == SUnaryKind.UNARY_EXP && return exp(val)
    kind == SUnaryKind.UNARY_LOG && return log(val)
    kind == SUnaryKind.UNARY_TAN && return tan(val)
    kind == SUnaryKind.UNARY_ASIN && return asin(val)
    kind == SUnaryKind.UNARY_ACOS && return acos(val)
    kind == SUnaryKind.UNARY_ATAN && return atan(val)
    kind == SUnaryKind.UNARY_SINH && return sinh(val)
    kind == SUnaryKind.UNARY_COSH && return cosh(val)
    return tanh(val)
end

@enumx SKind::UInt8 begin
    S_CONST
    S_VAR
    S_PARAM
    S_TMP
    S_ADD
    S_MUL
    S_POW
    S_RPOW
    S_NEG
    S_UNARY
    S_FUNCSYM
end

# `int`, `val` and `sub` hold the kind-specific payload; children are
# `args[first:first+nargs-1]`. `hash` is the seed-free part of the structural hash.
struct SNode
    kind::SKind.T
    sub::Int8
    first::Int32
    nargs::Int32
    int::Int
    val::ComplexF64
    hash::UInt64
end

struct SKey
    kind::SKind.T
    sub::Int8
    int::Int
    val::ComplexF64
    args::Vector{Int32}
end

Base.hash(k::SKey, h::UInt) =
    hash(k.args, hash(k.val, hash(k.int, hash(k.sub, hash(UInt8(k.kind), h)))))
Base.isequal(a::SKey, b::SKey) =
    a.kind == b.kind && a.sub == b.sub && a.int == b.int && isequal(a.val, b.val) &&
    a.args == b.args

# A node id is only meaningful in its graph. A constant node, and the exponent of a
# rational power, carry their `ComplexF64` rounding in `val` and the position of their
# exact value in `constants` in `int`.
struct SGraph
    nodes::Vector{SNode}
    args::Vector{Int32}
    intern::Dict{SKey, Int32}
    constants::Vector{ExactConstant}
    constant_index::Dict{ExactConstant, Int}
end

SGraph() = SGraph(
    SNode[], Int32[], Dict{SKey, Int32}(), ExactConstant[], Dict{ExactConstant, Int}(),
)

@inline node_kind(g::SGraph, e::Int32)::SKind.T = g.nodes[e].kind
@inline node_int(g::SGraph, e::Int32)::Int = g.nodes[e].int
@inline node_val(g::SGraph, e::Int32)::ComplexF64 = g.nodes[e].val
@inline node_exact(g::SGraph, e::Int32)::ExactConstant = g.constants[g.nodes[e].int]
@inline node_unary_kind(g::SGraph, e::Int32)::SUnaryKind.T = SUnaryKind.T(g.nodes[e].sub)
@inline node_func_kind(g::SGraph, e::Int32)::SFuncKind.T = SFuncKind.T(g.nodes[e].sub)
@inline node_nargs(g::SGraph, e::Int32)::Int = Int(g.nodes[e].nargs)
@inline node_arg(g::SGraph, e::Int32, i::Int)::Int32 = g.args[g.nodes[e].first + i - 1]
@inline is_kind(g::SGraph, e::Int32, kind::SKind.T)::Bool = node_kind(g, e) == kind

@inline function view_args(g::SGraph, e::Int32)
    node = @inbounds g.nodes[e]
    return @view g.args[node.first:(node.first + node.nargs - 1)]
end

function get_args(g::SGraph, e::Int32)::Vector{Int32}
    node = g.nodes[e]
    return g.args[node.first:(node.first + node.nargs - 1)]
end

@inline function is_atom(g::SGraph, e::Int32)::Bool
    k = node_kind(g, e)
    return k == SKind.S_CONST || k == SKind.S_VAR || k == SKind.S_PARAM ||
        k == SKind.S_TMP
end

@inline function mix_symbol(h::UInt64, s::Symbol)::UInt64
    p = Base.unsafe_convert(Ptr{UInt8}, s)
    i = 1
    while true
        b = unsafe_load(p, i)
        b == 0x00 && break
        h = mix_u64(h, UInt64(b))
        i += 1
    end
    return mix_u64(h, UInt64(0xff))
end

function fold_hash(g::SGraph, tag::UInt64, args::AbstractVector{Int32})::UInt64
    h = mix_u64(STRUCT_HASH_OFFSET, tag)
    for a in args
        h = node_hash(g, a, h)
    end
    return h
end

function node_hash(g::SGraph, e::Int32, h::UInt64)::UInt64
    node = g.nodes[e]
    k = node.kind
    k == SKind.S_CONST && return mix_complex(mix_u64(h, UInt64(1)), node.val)
    k == SKind.S_VAR && return mix_int(mix_u64(h, UInt64(2)), node.int)
    k == SKind.S_PARAM && return mix_int(mix_u64(h, UInt64(3)), node.int)
    k == SKind.S_TMP && return mix_int(mix_u64(h, UInt64(4)), node.int)
    k == SKind.S_NEG && return node_hash(g, node_arg(g, e, 1), mix_u64(h, UInt64(5)))
    k == SKind.S_UNARY && return node_hash(
        g, node_arg(g, e, 1), mix_int(mix_u64(h, UInt64(6)), node.sub),
    )
    return mix_u64(h, node.hash)
end

struct NodeRef
    graph::SGraph
    id::Int32
end

Base.hash(n::NodeRef, h::UInt) = hash(node_hash(n.graph, n.id), h)

node_hash(g::SGraph, e::Int32)::UInt64 = finalize_u64(node_hash(g, e, STRUCT_HASH_OFFSET))

mul_fold_hash(g::SGraph, args::AbstractVector{Int32})::UInt64 =
    fold_hash(g, UInt64(8), args)

mul_node_hash(g::SGraph, args::AbstractVector{Int32})::UInt64 =
    finalize_u64(mix_u64(STRUCT_HASH_OFFSET, mul_fold_hash(g, args)))

function intern!(
        g::SGraph, kind::SKind.T, sub::Int8, int::Int, val::ComplexF64,
        args::Vector{Int32},
    )::Int32
    key = SKey(kind, sub, int, val, args)
    existing = get(g.intern, key, Int32(0))
    existing != Int32(0) && return existing
    first = Int32(length(g.args) + 1)
    append!(g.args, args)
    h = if kind == SKind.S_ADD
        fold_hash(g, UInt64(7), args)
    elseif kind == SKind.S_MUL
        mul_fold_hash(g, args)
    elseif kind == SKind.S_FUNCSYM
        fold_hash(g, mix_int(UInt64(9), sub), args)
    elseif kind == SKind.S_POW
        mix_int(node_hash(g, args[1], mix_u64(STRUCT_HASH_OFFSET, UInt64(10))), int)
    elseif kind == SKind.S_RPOW
        mix_complex(node_hash(g, args[1], mix_u64(STRUCT_HASH_OFFSET, UInt64(11))), val)
    else
        zero(UInt64)
    end
    push!(g.nodes, SNode(kind, sub, first, Int32(length(args)), int, val, h))
    id = Int32(length(g.nodes))
    g.intern[key] = id
    return id
end

const NO_ARGS = Int32[]

function constant_position!(g::SGraph, val::ExactConstant)::Int
    return get!(g.constant_index, val) do
        push!(g.constants, val)
        length(g.constants)
    end
end

sconst!(g::SGraph, val::ExactConstant)::Int32 = intern!(
    g, SKind.S_CONST, Int8(0), constant_position!(g, val), to_complex_f64(val), NO_ARGS,
)
sconst!(g::SGraph, val::Integer)::Int32 = sconst!(g, exact_constant(val))
svar!(g::SGraph, idx::Int)::Int32 =
    intern!(g, SKind.S_VAR, Int8(0), idx, zero(ComplexF64), NO_ARGS)
sparam!(g::SGraph, idx::Int)::Int32 =
    intern!(g, SKind.S_PARAM, Int8(0), idx, zero(ComplexF64), NO_ARGS)
stmp!(g::SGraph, id::Int)::Int32 =
    intern!(g, SKind.S_TMP, Int8(0), id, zero(ComplexF64), NO_ARGS)
sadd!(g::SGraph, args::Vector{Int32})::Int32 =
    intern!(g, SKind.S_ADD, Int8(0), 0, zero(ComplexF64), args)
smul!(g::SGraph, args::Vector{Int32})::Int32 =
    intern!(g, SKind.S_MUL, Int8(0), 0, zero(ComplexF64), args)
spow!(g::SGraph, base::Int32, exp::Int)::Int32 =
    intern!(g, SKind.S_POW, Int8(0), exp, zero(ComplexF64), Int32[base])
srpow!(g::SGraph, base::Int32, exp::ExactConstant)::Int32 = intern!(
    g, SKind.S_RPOW, Int8(0), constant_position!(g, exp), to_complex_f64(exp), Int32[base],
)
sneg!(g::SGraph, arg::Int32)::Int32 =
    intern!(g, SKind.S_NEG, Int8(0), 0, zero(ComplexF64), Int32[arg])
sunary!(g::SGraph, kind::SUnaryKind.T, arg::Int32)::Int32 =
    intern!(g, SKind.S_UNARY, Int8(kind), 0, zero(ComplexF64), Int32[arg])
sfuncsym!(g::SGraph, kind::SFuncKind.T, args::Vector{Int32})::Int32 =
    intern!(g, SKind.S_FUNCSYM, Int8(kind), 0, zero(ComplexF64), args)

function sort_by_hash!(g::SGraph, ids::Vector{Int32})::Vector{Int32}
    keyed = Tuple{UInt64, Int32}[(node_hash(g, e), e) for e in ids]
    stable_sort!(keyed, isless)
    for i in eachindex(ids)
        ids[i] = keyed[i][2]
    end
    return ids
end

function rebuild_funcsym(g::SGraph, kind::SFuncKind.T, args::Vector{Int32})::Int32
    kind == SFuncKind.SFUNC_ADD && return canonical_add(g, args)
    return canonical_mul(g, args)
end

function rebuild_expr(g::SGraph, expr::Int32, args::Vector{Int32})::Int32
    k = node_kind(g, expr)
    k == SKind.S_ADD && return canonical_add(g, args)
    k == SKind.S_MUL && return canonical_mul(g, args)
    k == SKind.S_POW && return spow!(g, args[1], node_int(g, expr))
    k == SKind.S_RPOW && return srpow!(g, args[1], node_exact(g, expr))
    k == SKind.S_NEG && return sneg!(g, args[1])
    k == SKind.S_UNARY && return sunary!(g, node_unary_kind(g, expr), args[1])
    k == SKind.S_FUNCSYM && return rebuild_funcsym(g, node_func_kind(g, expr), args)
    return expr
end

function wrap_args(
        g::SGraph, args::Vector{Int32}, empty_val::Int32, constructor::F,
    )::Int32 where {F}
    isempty(args) && return empty_val
    length(args) == 1 && return args[1]
    return constructor(g, args)
end

function flatten_add_arg!(
        g::SGraph, flat_args::Vector{Int32}, const_sum::Base.RefValue{ExactConstant},
        arg::Int32,
    )::Nothing
    k = node_kind(g, arg)
    if k == SKind.S_ADD
        for child in view_args(g, arg)
            flatten_add_arg!(g, flat_args, const_sum, child)
        end
    elseif k == SKind.S_CONST
        const_sum[] = exact_add(const_sum[], node_exact(g, arg))
    else
        push!(flat_args, arg)
    end
    return nothing
end

function canonical_add(g::SGraph, args::Vector{Int32})::Int32
    flat_args = Int32[]
    const_sum = Ref(ZERO_EXACT)
    for arg in args
        flatten_add_arg!(g, flat_args, const_sum, arg)
    end
    sort_by_hash!(g, flat_args)
    !iszero(const_sum[]) && pushfirst!(flat_args, sconst!(g, const_sum[]))
    return wrap_args(g, flat_args, sconst!(g, 0), sadd!)
end

function flatten_mul_arg!(
        g::SGraph, flat_args::Vector{Int32}, coeff::Base.RefValue{ExactConstant},
        arg::Int32,
    )::Nothing
    k = node_kind(g, arg)
    if k == SKind.S_MUL
        for child in view_args(g, arg)
            flatten_mul_arg!(g, flat_args, coeff, child)
        end
    elseif k == SKind.S_CONST
        coeff[] = exact_mul(coeff[], node_exact(g, arg))
    elseif k == SKind.S_NEG
        coeff[] = -coeff[]
        flatten_mul_arg!(g, flat_args, coeff, node_arg(g, arg, 1))
    else
        push!(flat_args, arg)
    end
    return nothing
end

function canonical_mul(g::SGraph, args::Vector{Int32})::Int32
    flat_args = Int32[]
    coeff = Ref(ONE_EXACT)
    for arg in args
        flatten_mul_arg!(g, flat_args, coeff, arg)
    end
    iszero(coeff[]) && return sconst!(g, 0)
    sort_by_hash!(g, flat_args)
    isone(coeff[]) || pushfirst!(flat_args, sconst!(g, coeff[]))
    return wrap_args(g, flat_args, sconst!(g, 1), smul!)
end

@noinline unknown_symbol_error(sym::Symbol)::ArgumentError = ArgumentError(
    "symbol $sym is neither a variable nor a parameter of the system",
)
