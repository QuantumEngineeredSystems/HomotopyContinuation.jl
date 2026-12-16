# Isolated in a submodule at `@optlevel 0` so downstream precompilation of
# `CompileMode.INTERPRETED` paths does not spend LLVM `-O2` time optimizing AST builders.
module Codegen

Base.Experimental.@compiler_options compile = min optimize = 0

using ..StraightLinePrograms: OpType, op_call, arity, should_use_index_not_reference,
    Instruction, InstructionSequence, JacobianAssignment,
    instruction_op, instruction_input, instruction_output,
    CODEGEN_MAX_INSTRUCTIONS

function op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), op_call(op))
end

inverts(instr::Instruction)::Bool = instruction_op(instr) == OpType.OP_INV

const WINDOWED_OP_INV = GlobalRef(parentmodule(OpType), :windowed_op_inv)
const COMPLEX_F64_REF = GlobalRef(Base, :ComplexF64)

const_complex_expr(c::ComplexF64)::Expr = Expr(:call, COMPLEX_F64_REF, real(c), imag(c))
zero_complex_expr()::Expr = const_complex_expr(zero(ComplexF64))

function taylor_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:taylor_, op_call(op)))
end

function taylor_step_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:taylor_step_, op_call(op)))
end

taylor_series_globalref()::GlobalRef = GlobalRef(parentmodule(OpType), :TruncatedTaylorSeries)

function max_sequence_slot(seq::InstructionSequence)::Int
    input_end = max(
        isempty(seq.constants_range) ? 0 : last(seq.constants_range),
        isempty(seq.parameters_range) ? 0 : last(seq.parameters_range),
        isempty(seq.variables_range) ? 0 : last(seq.variables_range),
    )
    return max(seq.tape_space_needed, input_end)
end

function active_instruction_count(instructions::Vector{Instruction})::Int
    n = length(instructions)
    for i in 1:n
        instruction_op(instructions[i]) == OpType.OP_STOP && return i - 1
    end
    return n
end

const TAYLOR_SLOT_SCALAR = 0x00
const TAYLOR_SLOT_AFFINE = 0x01
const TAYLOR_SLOT_FULL = 0x02

@inline function kind_avail_mask(kind::UInt8, N::Int)::UInt8
    kind == TAYLOR_SLOT_SCALAR && return 0x01
    kind == TAYLOR_SLOT_AFFINE && return 0x03
    return UInt8((1 << N) - 1)
end

@inline max_needed_order(mask::UInt8)::Int = 7 - leading_zeros(mask)

@inline full_order_mask(mask::UInt8)::UInt8 =
    UInt8((1 << (max_needed_order(mask) + 1)) - 1)

@inline function mul_pair_kind(k1::UInt8, k2::UInt8, N::Int)::UInt8
    if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
        return TAYLOR_SLOT_FULL
    end
    return max(k1, k2)
end

@inline function node_kind_at(node_kind::Vector{UInt8}, cid::Int32)::UInt8
    return cid == Int32(0) ? TAYLOR_SLOT_SCALAR : node_kind[cid]
end

@inline function node_avail_at(node_avail::Vector{UInt8}, cid::Int32)::UInt8
    return cid == Int32(0) ? 0x00 : node_avail[cid]
end

@inline function mark_needed!(
        needed_mask::Vector{UInt8}, node_avail::Vector{UInt8}, cid::Int32, mask::UInt8,
    )::Nothing
    if cid > Int32(0)
        needed_mask[cid] |= mask & node_avail[cid]
    end
    return nothing
end

@inline function mark_mul_pair_needed!(
        needed_mask::Vector{UInt8}, node_kind::Vector{UInt8}, node_avail::Vector{UInt8},
        c1::Int32, c2::Int32, needed::UInt8, N::Int,
    )::Nothing
    k1 = node_kind_at(node_kind, c1)
    k2 = node_kind_at(node_kind, c2)
    p_avail = kind_avail_mask(mul_pair_kind(k1, k2, N), N)
    iszero(needed & p_avail) && return nothing
    if k1 == TAYLOR_SLOT_SCALAR
        mark_needed!(needed_mask, node_avail, c1, 0x01)
        mark_needed!(needed_mask, node_avail, c2, needed)
    elseif k2 == TAYLOR_SLOT_SCALAR
        mark_needed!(needed_mask, node_avail, c1, needed)
        mark_needed!(needed_mask, node_avail, c2, 0x01)
    elseif k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_FULL
        mark_needed!(needed_mask, node_avail, c1, full_order_mask(needed))
        mark_needed!(needed_mask, node_avail, c2, needed | (needed >> 1))
    elseif k1 == TAYLOR_SLOT_FULL && k2 == TAYLOR_SLOT_AFFINE
        mark_needed!(needed_mask, node_avail, c1, needed | (needed >> 1))
        mark_needed!(needed_mask, node_avail, c2, full_order_mask(needed))
    else
        fmask = full_order_mask(needed)
        mark_needed!(needed_mask, node_avail, c1, fmask)
        mark_needed!(needed_mask, node_avail, c2, fmask)
    end
    return nothing
end

# Two affine (`TTS{2}`) factors multiplied together have degree 2, so when `N > 2` one
# factor is widened to `TTS{N}` to keep the `t^2` coefficient exact.
function taylor_mul_promotion_mask(
        op::OpType.T, in_tup::NTuple{4, Int32}, node_kind::Vector{UInt8}, N::Int,
    )::UInt8
    N <= 2 && return 0x00
    k1 = node_kind_at(node_kind, in_tup[1])
    k2 = node_kind_at(node_kind, in_tup[2])
    if op == OpType.OP_MUL
        return (k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE) ? 0x01 : 0x00
    elseif op == OpType.OP_MUL3
        k3 = node_kind_at(node_kind, in_tup[3])
        if k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
            return 0x01
        elseif max(k1, k2) == TAYLOR_SLOT_AFFINE && k3 == TAYLOR_SLOT_AFFINE
            return 0x04
        end
        return 0x00
    else # OpType.OP_MUL4
        k3 = node_kind_at(node_kind, in_tup[3])
        k4 = node_kind_at(node_kind, in_tup[4])
        mask = 0x00
        if k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
            mask |= 0x01
            k1 = TAYLOR_SLOT_FULL
        end
        if k3 == TAYLOR_SLOT_AFFINE && k4 == TAYLOR_SLOT_AFFINE
            mask |= 0x04
            k3 = TAYLOR_SLOT_FULL
        end
        if max(k1, k2) == TAYLOR_SLOT_AFFINE && max(k3, k4) == TAYLOR_SLOT_AFFINE
            mask |= k1 == TAYLOR_SLOT_AFFINE ? 0x01 : 0x02
        end
        return mask
    end
end

function ensure_eval_input!(
        body::Vector{Expr}, emitted_in::BitVector, cid::Int32,
        n_const::Int, n_var::Int, n_inputs::Int, node_sym::Vector{Symbol},
    )::Nothing
    if n_const < cid <= n_inputs && !emitted_in[cid]
        emitted_in[cid] = true
        sym = node_sym[cid]
        if cid <= n_const + n_var
            i = Int(cid) - n_const
            push!(body, :($sym = unsafe_load(x_ptr, $i)))
        else
            j = Int(cid) - n_const - n_var
            push!(body, :($sym = unsafe_load(p_ptr, $j)))
        end
    end
    return nothing
end

function build_eval_ssa(
        seq::InstructionSequence, include_jac::Bool,
    )::Tuple{Vector{Expr}, Vector{Int32}, Vector{Symbol}}
    n_const = length(seq.constants_range)
    n_var = length(seq.variables_range)
    n_param = length(seq.parameters_range)
    n_inputs = n_const + n_var + n_param
    ninstr = active_instruction_count(seq.instructions)
    n_total = n_inputs + ninstr
    nslots = max_sequence_slot(seq)

    slot_node = zeros(Int32, nslots)
    for (i, k) in enumerate(seq.constants_range)
        slot_node[k] = Int32(i)
    end
    for (i, k) in enumerate(seq.variables_range)
        slot_node[k] = Int32(n_const + i)
    end
    for (i, k) in enumerate(seq.parameters_range)
        slot_node[k] = Int32(n_const + n_var + i)
    end

    instr_node = zeros(Int32, ninstr)
    instr_in = Vector{NTuple{4, Int32}}(undef, ninstr)
    for t in 1:ninstr
        instr = seq.instructions[t]
        op = instruction_op(instr)
        inp = instruction_input(instr)
        out = Int(instruction_output(instr))
        if op == OpType.OP_IDENTITY
            slot_node[out] = slot_node[Int(inp[1])]
            instr_in[t] = (Int32(0), Int32(0), Int32(0), Int32(0))
            continue
        end
        a = arity(op)
        in_tup = ntuple(Val(4)) do k
            k > a && return Int32(0)
            should_use_index_not_reference(op, k) && return inp[k]
            return slot_node[Int(inp[k])]
        end
        instr_in[t] = in_tup
        id = Int32(n_inputs + t)
        instr_node[t] = id
        slot_node[out] = id
    end

    live = falses(n_total)
    for (_, k) in seq.u_assignments
        cid = slot_node[k]
        cid > Int32(0) && (live[cid] = true)
    end
    if include_jac
        for a in seq.U_assignments
            cid = slot_node[Int(a.slot)]
            cid > Int32(0) && (live[cid] = true)
        end
    end
    for t in ninstr:-1:1
        id = instr_node[t]
        (id == Int32(0) || !live[id]) && continue
        op = instruction_op(seq.instructions[t])
        in_tup = instr_in[t]
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            cid = in_tup[k]
            cid > Int32(0) && (live[cid] = true)
        end
    end

    node_sym = fill(:_, n_total)
    for i in 1:n_var
        id = n_const + i
        live[id] && (node_sym[id] = Symbol(:_x, i))
    end
    for i in 1:n_param
        id = n_const + n_var + i
        live[id] && (node_sym[id] = Symbol(:_p, i))
    end

    emitted_in = falses(n_inputs)
    body = Expr[:(ok = true)]
    operands = Any[]
    for t in 1:ninstr
        id = instr_node[t]
        (id == Int32(0) || !live[id]) && continue
        instr = seq.instructions[t]
        op = instruction_op(instr)
        in_tup = instr_in[t]
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            ensure_eval_input!(body, emitted_in, in_tup[k], n_const, n_var, n_inputs, node_sym)
        end
        sym = Symbol(:v, t)
        node_sym[id] = sym
        empty!(operands)
        for k in 1:arity(op)
            if should_use_index_not_reference(op, k)
                push!(operands, Int(in_tup[k]))
            else
                cid = in_tup[k]
                if cid == Int32(0)
                    push!(operands, zero(ComplexF64))
                elseif cid <= n_const
                    push!(operands, seq.constants[cid])
                else
                    push!(operands, node_sym[cid])
                end
            end
        end
        if inverts(instr)
            push!(operands, :ok)
            push!(body, :(($sym, ok) = $(Expr(:call, WINDOWED_OP_INV, operands...))))
        else
            push!(body, :($sym = $(Expr(:call, op_globalref(op), operands...))))
        end
    end
    for id in (n_const + 1):n_inputs
        live[id] && ensure_eval_input!(
            body, emitted_in, Int32(id), n_const, n_var, n_inputs, node_sym,
        )
    end

    return body, slot_node, node_sym
end

function push_eval_node_value!(
        args::Vector{Any}, seq::InstructionSequence, node_sym::Vector{Symbol}, cid::Int32,
    )::Nothing
    n_const = length(seq.constants_range)
    if cid == Int32(0)
        push!(args, zero(ComplexF64))
    elseif cid <= n_const
        push!(args, seq.constants[cid])
    else
        push!(args, node_sym[cid])
    end
    return nothing
end

function eval_ptr_store_stmt(
        ptr_sym::Symbol, idx::Int, seq::InstructionSequence,
        node_sym::Vector{Symbol}, cid::Int32,
    )::Expr
    call_args = Any[:unsafe_store!, ptr_sym]
    push_eval_node_value!(call_args, seq, node_sym, cid)
    push!(call_args, idx)
    return Expr(:call, call_args...)
end

function eval_ptr_store_stmt(
        ptr_sym::Symbol, idx_expr::Expr, seq::InstructionSequence,
        node_sym::Vector{Symbol}, cid::Int32,
    )::Expr
    call_args = Any[:unsafe_store!, ptr_sym]
    push_eval_node_value!(call_args, seq, node_sym, cid)
    push!(call_args, idx_expr)
    return Expr(:call, call_args...)
end

function emit_u_stores!(
        body::Vector{Expr},
        slot_node::Vector{Int32},
        node_sym::Vector{Symbol},
        seq::InstructionSequence,
    )::Nothing
    m = seq.output_dim
    m == 0 && return nothing
    if m <= 64
        u_nodes = zeros(Int32, m)
        for (i, k) in seq.u_assignments
            u_nodes[i] = slot_node[k]
        end
        for i in 1:m
            push!(body, eval_ptr_store_stmt(:u_ptr, i, seq, node_sym, u_nodes[i]))
        end
    else
        if !seq.all_u_assigned
            z = zero(ComplexF64)
            push!(
                body,
                quote
                    for _i in 1:$m
                        unsafe_store!(u_ptr, $z, _i)
                    end
                end,
            )
        end
        for (i, k) in seq.u_assignments
            push!(body, eval_ptr_store_stmt(:u_ptr, i, seq, node_sym, slot_node[k]))
        end
    end
    return nothing
end

@inline function push_taylor_node_operand!(
        args::Vector{Any}, cid::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Nothing
    if cid == Int32(0)
        push!(args, zero(ComplexF64))
    elseif node_is_const[cid]
        push!(args, node_const[cid])
    else
        push!(args, node_sym[cid])
    end
    return nothing
end

function promoted_taylor_node_operand(
        tts_ref::GlobalRef, N::Int, cid::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    call_args = Any[:($tts_ref{$N, ComplexF64})]
    push_taylor_node_operand!(call_args, cid, node_is_const, node_const, node_sym)
    return Expr(:call, call_args...)
end

function unary_taylor_call_expr(
        fn::GlobalRef, cid::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    call_args = Any[fn]
    push_taylor_node_operand!(call_args, cid, node_is_const, node_const, node_sym)
    return Expr(:call, call_args...)
end

function binary_taylor_call_expr(
        fn::GlobalRef, c1::Int32, c2::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    call_args = Any[fn]
    push_taylor_node_operand!(call_args, c1, node_is_const, node_const, node_sym)
    push_taylor_node_operand!(call_args, c2, node_is_const, node_const, node_sym)
    return Expr(:call, call_args...)
end

function alias_taylor_node!(
        dst::Int32, src::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Nothing
    if src == Int32(0)
        node_is_const[dst] = true
        node_const[dst] = zero(ComplexF64)
    elseif node_is_const[src]
        node_is_const[dst] = true
        node_const[dst] = node_const[src]
    else
        node_sym[dst] = node_sym[src]
    end
    return nothing
end

function emit_taylor_mul_pair_expr(
        c1::Int32, c2::Int32, N::Int, tts_ref::GlobalRef,
        node_kind::Vector{UInt8}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    k1 = node_kind_at(node_kind, c1)
    k2 = node_kind_at(node_kind, c2)
    fn = (k1 == TAYLOR_SLOT_SCALAR && k2 == TAYLOR_SLOT_SCALAR) ?
        op_globalref(OpType.OP_MUL) : taylor_op_globalref(OpType.OP_MUL)
    call_args = Any[fn]
    if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
        push!(
            call_args,
            promoted_taylor_node_operand(
                tts_ref, N, c1, node_is_const, node_const, node_sym,
            ),
        )
    else
        push_taylor_node_operand!(call_args, c1, node_is_const, node_const, node_sym)
    end
    push_taylor_node_operand!(call_args, c2, node_is_const, node_const, node_sym)
    return Expr(:call, call_args...)
end

function has_taylor_coeff(cid::Int32, k::Int, node_kind::Vector{UInt8})::Bool
    cid == Int32(0) && return false
    sk = node_kind[cid]
    sk == TAYLOR_SLOT_SCALAR && return k == 1
    sk == TAYLOR_SLOT_AFFINE && return k <= 2
    return true
end

function taylor_coeff_expr(
        cid::Int32, k::Int, node_kind::Vector{UInt8},
        node_is_const::BitVector, node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
    )::Expr
    if node_kind[cid] == TAYLOR_SLOT_SCALAR
        return node_is_const[cid] ? const_complex_expr(node_const[cid]) :
            Expr(:block, node_sym[cid])
    end
    sym = node_sym[cid]
    return :($sym.val[$k])
end

function codegen_sum_exprs(terms::Vector{Expr})::Expr
    isempty(terms) && return zero_complex_expr()
    acc = terms[1]
    for i in 2:length(terms)
        acc = :($acc + $(terms[i]))
    end
    return acc
end

function cauchy_coeff_expr(
        c1::Int32, c2::Int32, k::Int, node_kind::Vector{UInt8},
        node_is_const::BitVector, node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
    )::Expr
    terms = Expr[]
    for j in 1:k
        rj = k + 1 - j
        if has_taylor_coeff(c1, j, node_kind) && has_taylor_coeff(c2, rj, node_kind)
            lhs = taylor_coeff_expr(c1, j, node_kind, node_is_const, node_const, node_sym)
            rhs = taylor_coeff_expr(c2, rj, node_kind, node_is_const, node_const, node_sym)
            push!(terms, :($lhs * $rhs))
        end
    end
    return codegen_sum_exprs(terms)
end

function sqr_coeff_expr!(
        stmts::Vector{Expr}, t::Int, c1::Int32, k::Int, node_kind::Vector{UInt8},
        node_is_const::BitVector, node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
    )::Expr
    sqr_fn = op_globalref(OpType.OP_SQR)
    ord = k - 1
    if ord == 0
        has_taylor_coeff(c1, 1, node_kind) || return zero_complex_expr()
        a1 = taylor_coeff_expr(c1, 1, node_kind, node_is_const, node_const, node_sym)
        return Expr(:call, sqr_fn, a1)
    elseif isodd(ord)
        half = div(ord, 2)
        terms = Expr[]
        for j in 1:(half + 1)
            rj = ord + 2 - j
            if has_taylor_coeff(c1, j, node_kind) && has_taylor_coeff(c1, rj, node_kind)
                aj = taylor_coeff_expr(c1, j, node_kind, node_is_const, node_const, node_sym)
                arj = taylor_coeff_expr(c1, rj, node_kind, node_is_const, node_const, node_sym)
                push!(terms, :($aj * $arj))
            end
        end
        isempty(terms) && return zero_complex_expr()
        ssym = Symbol(:_sq, t, :_, k)
        push!(stmts, :($ssym = $(codegen_sum_exprs(terms))))
        return :($ssym + $ssym)
    else
        half = div(ord, 2)
        mid = half + 1
        terms = Expr[]
        for j in 1:half
            rj = ord + 2 - j
            if has_taylor_coeff(c1, j, node_kind) && has_taylor_coeff(c1, rj, node_kind)
                aj = taylor_coeff_expr(c1, j, node_kind, node_is_const, node_const, node_sym)
                arj = taylor_coeff_expr(c1, rj, node_kind, node_is_const, node_const, node_sym)
                push!(terms, :($aj * $arj))
            end
        end
        has_mid = has_taylor_coeff(c1, mid, node_kind)
        if isempty(terms)
            has_mid || return zero_complex_expr()
            amid = taylor_coeff_expr(c1, mid, node_kind, node_is_const, node_const, node_sym)
            return Expr(:call, sqr_fn, amid)
        end
        ssym = Symbol(:_sq, t, :_, k)
        push!(stmts, :($ssym = $(codegen_sum_exprs(terms))))
        if has_mid
            amid = taylor_coeff_expr(c1, mid, node_kind, node_is_const, node_const, node_sym)
            return :(($ssym + $ssym) + $(Expr(:call, sqr_fn, amid)))
        end
        return :($ssym + $ssym)
    end
end

function supports_partial_taylor_mask(op::OpType.T)::Bool
    return op in (
        OpType.OP_NEG, OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
        OpType.OP_MUL, OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL,
        OpType.OP_MULMULADD, OpType.OP_MULMULSUB, OpType.OP_SQR,
    )
end

function partial_taylor_order_expr!(
        stmts::Vector{Expr}, t::Int, op::OpType.T, in_tup::NTuple{4, Int32}, k::Int,
        node_kind::Vector{UInt8}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    if op == OpType.OP_NEG
        c1 = in_tup[1]
        has_taylor_coeff(c1, k, node_kind) || return zero_complex_expr()
        a1 = taylor_coeff_expr(c1, k, node_kind, node_is_const, node_const, node_sym)
        return :(-$a1)
    elseif op == OpType.OP_SUB
        c1, c2 = in_tup[1], in_tup[2]
        h1 = has_taylor_coeff(c1, k, node_kind)
        h2 = has_taylor_coeff(c2, k, node_kind)
        if h1 && h2
            a1 = taylor_coeff_expr(c1, k, node_kind, node_is_const, node_const, node_sym)
            a2 = taylor_coeff_expr(c2, k, node_kind, node_is_const, node_const, node_sym)
            return :($a1 - $a2)
        elseif h1
            return taylor_coeff_expr(c1, k, node_kind, node_is_const, node_const, node_sym)
        elseif h2
            a2 = taylor_coeff_expr(c2, k, node_kind, node_is_const, node_const, node_sym)
            return :(-$a2)
        end
        return zero_complex_expr()
    elseif op in (OpType.OP_ADD, OpType.OP_ADD3, OpType.OP_ADD4)
        terms = Expr[]
        for j in 1:arity(op)
            cj = in_tup[j]
            if has_taylor_coeff(cj, k, node_kind)
                push!(
                    terms,
                    taylor_coeff_expr(cj, k, node_kind, node_is_const, node_const, node_sym),
                )
            end
        end
        if length(terms) == 4
            return :(($(terms[1]) + $(terms[2])) + ($(terms[3]) + $(terms[4])))
        end
        return codegen_sum_exprs(terms)
    elseif op == OpType.OP_MUL
        return cauchy_coeff_expr(
            in_tup[1], in_tup[2], k, node_kind, node_is_const, node_const, node_sym,
        )
    elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
        c1, c2, c3 = in_tup[1], in_tup[2], in_tup[3]
        p_avail = kind_avail_mask(
            mul_pair_kind(node_kind_at(node_kind, c1), node_kind_at(node_kind, c2), 4), 4,
        )
        p_has = !iszero(UInt8(1 << (k - 1)) & p_avail)
        c_has = has_taylor_coeff(c3, k, node_kind)
        if p_has && c_has
            p_expr = cauchy_coeff_expr(
                c1, c2, k, node_kind, node_is_const, node_const, node_sym,
            )
            c_expr = taylor_coeff_expr(c3, k, node_kind, node_is_const, node_const, node_sym)
            op == OpType.OP_MULADD && return :($p_expr + $c_expr)
            op == OpType.OP_MULSUB && return :($p_expr - $c_expr)
            return :($c_expr - $p_expr)
        elseif p_has
            p_expr = cauchy_coeff_expr(
                c1, c2, k, node_kind, node_is_const, node_const, node_sym,
            )
            return op == OpType.OP_SUBMUL ? :(-$p_expr) : p_expr
        elseif c_has
            c_expr = taylor_coeff_expr(c3, k, node_kind, node_is_const, node_const, node_sym)
            return op == OpType.OP_MULSUB ? :(-$c_expr) : c_expr
        end
        return zero_complex_expr()
    elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
        c1, c2, c3, c4 = in_tup[1], in_tup[2], in_tup[3], in_tup[4]
        bit = UInt8(1 << (k - 1))
        p1_has = !iszero(
            bit & kind_avail_mask(
                mul_pair_kind(node_kind_at(node_kind, c1), node_kind_at(node_kind, c2), 4),
                4,
            ),
        )
        p2_has = !iszero(
            bit & kind_avail_mask(
                mul_pair_kind(node_kind_at(node_kind, c3), node_kind_at(node_kind, c4), 4),
                4,
            ),
        )
        if p1_has && p2_has
            p1_expr = cauchy_coeff_expr(
                c1, c2, k, node_kind, node_is_const, node_const, node_sym,
            )
            p2_expr = cauchy_coeff_expr(
                c3, c4, k, node_kind, node_is_const, node_const, node_sym,
            )
            return op == OpType.OP_MULMULADD ? :($p1_expr + $p2_expr) : :($p1_expr - $p2_expr)
        elseif p1_has
            return cauchy_coeff_expr(
                c1, c2, k, node_kind, node_is_const, node_const, node_sym,
            )
        elseif p2_has
            p2_expr = cauchy_coeff_expr(
                c3, c4, k, node_kind, node_is_const, node_const, node_sym,
            )
            return op == OpType.OP_MULMULSUB ? :(-$p2_expr) : p2_expr
        end
        return zero_complex_expr()
    else # OpType.OP_SQR
        return sqr_coeff_expr!(
            stmts, t, in_tup[1], k, node_kind, node_is_const, node_const, node_sym,
        )
    end
end

struct TaylorGraph
    n_const::Int
    n_var::Int
    n_param::Int
    n_inputs::Int
    ninstr::Int
    n_total::Int
    param_kind::UInt8
    var_kind::UInt8
    node_kind::Vector{UInt8}
    slot_node::Vector{Int32}
    instr_node::Vector{Int32}
    instr_in::Vector{NTuple{4, Int32}}
end

function build_taylor_graph(
        seq::InstructionSequence, N_max::Int, var_kind::UInt8, raw_param_kind::UInt8,
    )::TaylorGraph
    param_kind = (N_max == 2 && raw_param_kind == TAYLOR_SLOT_AFFINE) ?
        TAYLOR_SLOT_FULL : raw_param_kind
    n_const = length(seq.constants_range)
    n_var = length(seq.variables_range)
    n_param = length(seq.parameters_range)
    n_inputs = n_const + n_var + n_param
    ninstr = active_instruction_count(seq.instructions)
    n_total = n_inputs + ninstr
    nslots = max_sequence_slot(seq)

    node_kind = fill(TAYLOR_SLOT_SCALAR, n_total)
    slot_node = zeros(Int32, nslots)

    for (i, k) in enumerate(seq.constants_range)
        node_kind[i] = TAYLOR_SLOT_SCALAR
        slot_node[k] = Int32(i)
    end
    for (i, k) in enumerate(seq.variables_range)
        id = n_const + i
        node_kind[id] = var_kind
        slot_node[k] = Int32(id)
    end
    for (i, k) in enumerate(seq.parameters_range)
        id = n_const + n_var + i
        node_kind[id] = param_kind
        slot_node[k] = Int32(id)
    end

    instr_node = zeros(Int32, ninstr)
    instr_in = Vector{NTuple{4, Int32}}(undef, ninstr)
    for t in 1:ninstr
        instr = seq.instructions[t]
        op = instruction_op(instr)
        inp = instruction_input(instr)
        out = Int(instruction_output(instr))
        if op == OpType.OP_IDENTITY
            slot_node[out] = slot_node[Int(inp[1])]
            instr_in[t] = (Int32(0), Int32(0), Int32(0), Int32(0))
            continue
        end
        a = arity(op)
        in_tup = ntuple(Val(4)) do k
            k > a && return Int32(0)
            should_use_index_not_reference(op, k) && return inp[k]
            return slot_node[Int(inp[k])]
        end
        instr_in[t] = in_tup

        nref = 0
        nscalar = 0
        max_k = TAYLOR_SLOT_SCALAR
        for k in 1:a
            should_use_index_not_reference(op, k) && continue
            nref += 1
            sk = node_kind_at(node_kind, in_tup[k])
            sk == TAYLOR_SLOT_SCALAR && (nscalar += 1)
            sk > max_k && (max_k = sk)
        end

        out_k = if nscalar == nref
            TAYLOR_SLOT_SCALAR
        elseif op in (
                OpType.OP_NEG, OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
            )
            max_k
        elseif op == OpType.OP_MUL
            mul_pair_kind(
                node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N_max,
            )
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            max(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]),
                    N_max,
                ),
                node_kind_at(node_kind, in_tup[3]),
            )
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            max(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]),
                    N_max,
                ),
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[3]), node_kind_at(node_kind, in_tup[4]),
                    N_max,
                ),
            )
        elseif op == OpType.OP_MUL3
            mul_pair_kind(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]),
                    N_max,
                ),
                node_kind_at(node_kind, in_tup[3]),
                N_max,
            )
        elseif op == OpType.OP_MUL4
            mul_pair_kind(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]),
                    N_max,
                ),
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[3]), node_kind_at(node_kind, in_tup[4]),
                    N_max,
                ),
                N_max,
            )
        else
            TAYLOR_SLOT_FULL
        end

        id = Int32(n_inputs + t)
        instr_node[t] = id
        node_kind[id] = out_k
        slot_node[out] = id
    end

    return TaylorGraph(
        n_const, n_var, n_param, n_inputs, ninstr, n_total,
        param_kind, var_kind, node_kind, slot_node, instr_node, instr_in,
    )
end

function propagate_taylor_liveness!(
        needed_mask::Vector{UInt8}, node_avail::Vector{UInt8},
        seq::InstructionSequence, g::TaylorGraph, N::Int,
    )::Nothing
    node_kind = g.node_kind
    for t in g.ninstr:-1:1
        id = g.instr_node[t]
        id == Int32(0) && continue
        needed = needed_mask[id]
        needed == 0x00 && continue
        op = instruction_op(seq.instructions[t])
        in_tup = g.instr_in[t]
        if op in (
                OpType.OP_NEG, OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
            )
            for k in 1:arity(op)
                mark_needed!(needed_mask, node_avail, in_tup[k], needed)
            end
        elseif op == OpType.OP_MUL
            mark_mul_pair_needed!(
                needed_mask, node_kind, node_avail, in_tup[1], in_tup[2], needed, N,
            )
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            mark_mul_pair_needed!(
                needed_mask, node_kind, node_avail, in_tup[1], in_tup[2], needed, N,
            )
            mark_needed!(needed_mask, node_avail, in_tup[3], needed)
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            mark_mul_pair_needed!(
                needed_mask, node_kind, node_avail, in_tup[1], in_tup[2], needed, N,
            )
            mark_mul_pair_needed!(
                needed_mask, node_kind, node_avail, in_tup[3], in_tup[4], needed, N,
            )
        else
            fmask = full_order_mask(needed)
            for k in 1:arity(op)
                should_use_index_not_reference(op, k) && continue
                mark_needed!(needed_mask, node_avail, in_tup[k], fmask)
            end
        end
    end
    return nothing
end

function compute_taylor_liveness(
        seq::InstructionSequence, g::TaylorGraph, N::Int, out_mask::UInt8,
        extra_cache_ids::Vector{Int32} = Int32[],
    )::Tuple{Vector{UInt8}, Vector{UInt8}}
    node_avail = Vector{UInt8}(undef, g.n_total)
    for id in 1:g.n_total
        node_avail[id] = kind_avail_mask(g.node_kind[id], N)
    end
    needed_mask = zeros(UInt8, g.n_total)
    for (_, k) in seq.u_assignments
        mark_needed!(needed_mask, node_avail, g.slot_node[k], out_mask)
    end
    for cid in extra_cache_ids
        mark_needed!(needed_mask, node_avail, cid, 0x03)
    end
    propagate_taylor_liveness!(needed_mask, node_avail, seq, g, N)
    return node_avail, needed_mask
end

function init_taylor_inputs!(
        node_sym::Vector{Symbol}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, seq::InstructionSequence, g::TaylorGraph,
        needed_mask::Vector{UInt8},
    )::BitVector
    for i in 1:g.n_const
        node_is_const[i] = true
        node_const[i] = seq.constants[i]
    end
    for i in 1:g.n_var
        id = g.n_const + i
        !iszero(needed_mask[id]) && (node_sym[id] = Symbol(:_x, i))
    end
    for i in 1:g.n_param
        id = g.n_const + g.n_var + i
        !iszero(needed_mask[id]) && (node_sym[id] = Symbol(:_p, i))
    end
    return falses(g.n_inputs)
end

function ensure_taylor_input!(
        body::Vector{Expr}, emitted_in::BitVector, cid::Int32,
        g::TaylorGraph, node_sym::Vector{Symbol}, needed_mask::Vector{UInt8}, N::Int,
    )::Nothing
    if g.n_const < cid <= g.n_inputs && !emitted_in[cid] && !iszero(needed_mask[cid])
        emitted_in[cid] = true
        sym = node_sym[cid]
        tts_ref = taylor_series_globalref()
        if cid <= g.n_const + g.n_var
            i = Int(cid) - g.n_const
            if g.var_kind == TAYLOR_SLOT_SCALAR
                push!(body, :($sym = unsafe_load(x_ptr, $i)))
            else
                tup = if i == 1
                    Expr(:tuple, (:(unsafe_load(tx_ptr, $r)) for r in 1:N)...)
                else
                    im1 = i - 1
                    Expr(:tuple, (:(unsafe_load(tx_ptr, $im1 * _txs + $r)) for r in 1:N)...)
                end
                push!(body, :($sym = $tts_ref{$N, ComplexF64}($tup)))
            end
        else
            j = Int(cid) - g.n_const - g.n_var
            if g.param_kind == TAYLOR_SLOT_SCALAR
                push!(body, :($sym = unsafe_load(p_ptr, $j)))
            else
                Np = g.param_kind == TAYLOR_SLOT_AFFINE ? 2 : N
                tup = if j == 1
                    Expr(:tuple, (:(unsafe_load(tp_ptr, $r)) for r in 1:Np)...)
                else
                    jm1 = j - 1
                    Expr(:tuple, (:(unsafe_load(tp_ptr, $jm1 * _tps + $r)) for r in 1:Np)...)
                end
                push!(body, :($sym = $tts_ref{$Np, ComplexF64}($tup)))
            end
        end
    end
    return nothing
end

function emit_taylor_instructions!(
        body::Vector{Expr}, emitted_in::BitVector,
        node_sym::Vector{Symbol}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, seq::InstructionSequence, g::TaylorGraph,
        node_avail::Vector{UInt8}, needed_mask::Vector{UInt8}, N::Int,
        cache_slots::Vector{Int}, use_cache::Bool,
    )::Nothing
    tts_ref = taylor_series_globalref()
    node_kind = g.node_kind
    operands = Any[]
    live_terms = Int32[]
    z = zero(ComplexF64)

    for t in 1:g.ninstr
        id = g.instr_node[t]
        id == Int32(0) && continue
        needed = needed_mask[id]
        needed == 0x00 && continue
        op = instruction_op(seq.instructions[t])
        in_tup = g.instr_in[t]
        out_k = node_kind[id]
        sym = Symbol(:v, t)
        a = arity(op)

        if out_k == TAYLOR_SLOT_SCALAR
            for k in 1:a
                should_use_index_not_reference(op, k) && continue
                ensure_taylor_input!(body, emitted_in, in_tup[k], g, node_sym, needed_mask, N)
            end
            node_sym[id] = sym
            empty!(operands)
            for k in 1:a
                if should_use_index_not_reference(op, k)
                    push!(operands, Int(in_tup[k]))
                else
                    push_taylor_node_operand!(
                        operands, in_tup[k], node_is_const, node_const, node_sym,
                    )
                end
            end
            push!(body, :($sym = $(Expr(:call, op_globalref(op), operands...))))
            continue
        end

        # Structural aliasing reductions (identical across fast and slow paths).
        if op == OpType.OP_SUB
            c1, c2 = in_tup[1], in_tup[2]
            l1 = !iszero(needed & node_avail_at(node_avail, c1))
            l2 = !iszero(needed & node_avail_at(node_avail, c2))
            if l1 && !l2
                ensure_taylor_input!(body, emitted_in, c1, g, node_sym, needed_mask, N)
                alias_taylor_node!(id, c1, node_is_const, node_const, node_sym)
                continue
            end
        elseif op in (OpType.OP_ADD, OpType.OP_ADD3, OpType.OP_ADD4)
            empty!(live_terms)
            for k in 1:a
                cid = in_tup[k]
                !iszero(needed & node_avail_at(node_avail, cid)) && push!(live_terms, cid)
            end
            if length(live_terms) == 1
                ensure_taylor_input!(
                    body, emitted_in, live_terms[1], g, node_sym, needed_mask, N,
                )
                alias_taylor_node!(id, live_terms[1], node_is_const, node_const, node_sym)
                continue
            end
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            c1, c2, c3 = in_tup[1], in_tup[2], in_tup[3]
            k1 = node_kind_at(node_kind, c1)
            k2 = node_kind_at(node_kind, c2)
            p_avail = kind_avail_mask(mul_pair_kind(k1, k2, N), N)
            if iszero(needed & p_avail) && op != OpType.OP_MULSUB
                ensure_taylor_input!(body, emitted_in, c3, g, node_sym, needed_mask, N)
                alias_taylor_node!(id, c3, node_is_const, node_const, node_sym)
                continue
            end
        end

        for k in 1:a
            should_use_index_not_reference(op, k) && continue
            ensure_taylor_input!(body, emitted_in, in_tup[k], g, node_sym, needed_mask, N)
        end

        node_sym[id] = sym
        slot_len = out_k == TAYLOR_SLOT_AFFINE ? 2 : N
        full_avail = UInt8((1 << slot_len) - 1)
        cslot = use_cache ? cache_slots[id] : 0

        if cslot > 0
            c0_sym = Symbol(:_c0_, t)
            c1_sym = Symbol(:_c1_, t)
            push!(body, :($c0_sym = unsafe_load(tape_ptr, $cslot)))
            push!(body, :($c1_sym = unsafe_load(tape_ptr, $(cslot + 1))))
            rem_mask = needed & 0x0c
            if iszero(rem_mask)
                push!(body, :($sym = $tts_ref{4, ComplexF64}(($c0_sym, $c1_sym, $z, $z))))
            elseif supports_partial_taylor_mask(op)
                z_expr = zero_complex_expr()
                c2_expr = iszero(rem_mask & 0x04) ? z_expr :
                    partial_taylor_order_expr!(
                        body, t, op, in_tup, 3, node_kind, node_is_const, node_const,
                        node_sym,
                    )
                c3_expr = iszero(rem_mask & 0x08) ? z_expr :
                    partial_taylor_order_expr!(
                        body, t, op, in_tup, 4, node_kind, node_is_const, node_const,
                        node_sym,
                    )
                push!(
                    body,
                    :($sym = $tts_ref{4, ComplexF64}(($c0_sym, $c1_sym, $c2_expr, $c3_expr))),
                )
            else
                prev_expr = :($tts_ref{4, ComplexF64}(($c0_sym, $c1_sym, $z, $z)))
                K_hi = max_needed_order(rem_mask)
                empty!(operands)
                push!(operands, Val(K_hi))
                push!(operands, Val(2))
                push!(operands, prev_expr)
                for k in 1:a
                    if should_use_index_not_reference(op, k)
                        push!(operands, Int(in_tup[k]))
                    else
                        cid = in_tup[k]
                        if node_kind_at(node_kind, cid) != TAYLOR_SLOT_FULL
                            push!(
                                operands,
                                promoted_taylor_node_operand(
                                    tts_ref, 4, cid, node_is_const, node_const, node_sym,
                                ),
                            )
                        else
                            push_taylor_node_operand!(
                                operands, cid, node_is_const, node_const, node_sym,
                            )
                        end
                    end
                end
                push!(
                    body,
                    :($sym = $(Expr(:call, taylor_step_op_globalref(op), operands...))),
                )
            end
        elseif needed != full_avail && supports_partial_taylor_mask(op)
            z_expr = zero_complex_expr()
            targs = Vector{Expr}(undef, slot_len)
            for k in 1:slot_len
                if iszero(needed & UInt8(1 << (k - 1)))
                    targs[k] = z_expr
                else
                    targs[k] = partial_taylor_order_expr!(
                        body, t, op, in_tup, k, node_kind, node_is_const, node_const,
                        node_sym,
                    )
                end
            end
            push!(
                body,
                :($sym = $tts_ref{$slot_len, ComplexF64}($(Expr(:tuple, targs...)))),
            )
        elseif op == OpType.OP_NEG
            call_expr = unary_taylor_call_expr(
                taylor_op_globalref(OpType.OP_NEG), in_tup[1],
                node_is_const, node_const, node_sym,
            )
            push!(body, :($sym = $call_expr))
        elseif op == OpType.OP_SUB
            c1, c2 = in_tup[1], in_tup[2]
            l1 = !iszero(needed & node_avail_at(node_avail, c1))
            if l1
                call_expr = binary_taylor_call_expr(
                    taylor_op_globalref(OpType.OP_SUB), c1, c2,
                    node_is_const, node_const, node_sym,
                )
                push!(body, :($sym = $call_expr))
            else
                call_expr = unary_taylor_call_expr(
                    taylor_op_globalref(OpType.OP_NEG), c2,
                    node_is_const, node_const, node_sym,
                )
                push!(body, :($sym = $call_expr))
            end
        elseif op in (OpType.OP_ADD, OpType.OP_ADD3, OpType.OP_ADD4)
            empty!(live_terms)
            for k in 1:a
                cid = in_tup[k]
                !iszero(needed & node_avail_at(node_avail, cid)) && push!(live_terms, cid)
            end
            nlive = length(live_terms)
            empty!(operands)
            for cid in live_terms
                push_taylor_node_operand!(
                    operands, cid, node_is_const, node_const, node_sym,
                )
            end
            red_op = nlive == 2 ? OpType.OP_ADD :
                (nlive == 3 ? OpType.OP_ADD3 : OpType.OP_ADD4)
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(red_op), operands...))))
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            c1, c2, c3 = in_tup[1], in_tup[2], in_tup[3]
            k1 = node_kind_at(node_kind, c1)
            k2 = node_kind_at(node_kind, c2)
            p_avail = kind_avail_mask(mul_pair_kind(k1, k2, N), N)
            p_live = !iszero(needed & p_avail)
            c_live = !iszero(needed & node_avail_at(node_avail, c3))
            if p_live && c_live
                empty!(operands)
                if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
                    push!(
                        operands,
                        promoted_taylor_node_operand(
                            tts_ref, N, c1, node_is_const, node_const, node_sym,
                        ),
                    )
                else
                    push_taylor_node_operand!(
                        operands, c1, node_is_const, node_const, node_sym,
                    )
                end
                push_taylor_node_operand!(operands, c2, node_is_const, node_const, node_sym)
                push_taylor_node_operand!(operands, c3, node_is_const, node_const, node_sym)
                push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            elseif p_live
                mul_expr = emit_taylor_mul_pair_expr(
                    c1, c2, N, tts_ref, node_kind, node_is_const, node_const, node_sym,
                )
                if op == OpType.OP_SUBMUL
                    push!(
                        body,
                        :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_NEG), mul_expr))),
                    )
                else
                    push!(body, :($sym = $mul_expr))
                end
            else
                call_expr = unary_taylor_call_expr(
                    taylor_op_globalref(OpType.OP_NEG), c3,
                    node_is_const, node_const, node_sym,
                )
                push!(body, :($sym = $call_expr))
            end
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            c1, c2, c3, c4 = in_tup[1], in_tup[2], in_tup[3], in_tup[4]
            k1 = node_kind_at(node_kind, c1)
            k2 = node_kind_at(node_kind, c2)
            k3 = node_kind_at(node_kind, c3)
            k4 = node_kind_at(node_kind, c4)
            p1_live = !iszero(needed & kind_avail_mask(mul_pair_kind(k1, k2, N), N))
            p2_live = !iszero(needed & kind_avail_mask(mul_pair_kind(k3, k4, N), N))
            if p1_live && p2_live
                empty!(operands)
                if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
                    push!(
                        operands,
                        promoted_taylor_node_operand(
                            tts_ref, N, c1, node_is_const, node_const, node_sym,
                        ),
                    )
                else
                    push_taylor_node_operand!(
                        operands, c1, node_is_const, node_const, node_sym,
                    )
                end
                push_taylor_node_operand!(operands, c2, node_is_const, node_const, node_sym)
                if N > 2 && k3 == TAYLOR_SLOT_AFFINE && k4 == TAYLOR_SLOT_AFFINE
                    push!(
                        operands,
                        promoted_taylor_node_operand(
                            tts_ref, N, c3, node_is_const, node_const, node_sym,
                        ),
                    )
                else
                    push_taylor_node_operand!(
                        operands, c3, node_is_const, node_const, node_sym,
                    )
                end
                push_taylor_node_operand!(operands, c4, node_is_const, node_const, node_sym)
                push!(
                    body,
                    :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))),
                )
            elseif p1_live
                mul1 = emit_taylor_mul_pair_expr(
                    c1, c2, N, tts_ref, node_kind, node_is_const, node_const, node_sym,
                )
                push!(body, :($sym = $mul1))
            else
                mul2 = emit_taylor_mul_pair_expr(
                    c3, c4, N, tts_ref, node_kind, node_is_const, node_const, node_sym,
                )
                if op == OpType.OP_MULMULSUB
                    push!(
                        body,
                        :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_NEG), mul2))),
                    )
                else
                    push!(body, :($sym = $mul2))
                end
            end
        elseif op in (OpType.OP_MUL, OpType.OP_MUL3, OpType.OP_MUL4)
            pmask = taylor_mul_promotion_mask(op, in_tup, node_kind, N)
            empty!(operands)
            for k in 1:a
                cid = in_tup[k]
                if !iszero(pmask & (0x01 << (k - 1)))
                    push!(
                        operands,
                        promoted_taylor_node_operand(
                            tts_ref, N, cid, node_is_const, node_const, node_sym,
                        ),
                    )
                else
                    push_taylor_node_operand!(
                        operands, cid, node_is_const, node_const, node_sym,
                    )
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
        else
            empty!(operands)
            for k in 1:a
                if should_use_index_not_reference(op, k)
                    push!(operands, Int(in_tup[k]))
                else
                    cid = in_tup[k]
                    if node_kind_at(node_kind, cid) != TAYLOR_SLOT_FULL
                        push!(
                            operands,
                            promoted_taylor_node_operand(
                                tts_ref, N, cid, node_is_const, node_const, node_sym,
                            ),
                        )
                    else
                        push_taylor_node_operand!(
                            operands, cid, node_is_const, node_const, node_sym,
                        )
                    end
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
        end
    end
    for (_, k) in seq.u_assignments
        ensure_taylor_input!(
            body, emitted_in, g.slot_node[k], g, node_sym, needed_mask, N,
        )
    end
    return nothing
end

function taylor_store_stmt(
        ptr_sym::Symbol, idx::Int, cid::Int32, node_kind::Vector{UInt8},
        needed_mask::Vector{UInt8}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol}, order::Int,
    )::Expr
    if cid == Int32(0) || iszero(needed_mask[cid] & UInt8(1 << order))
        z = zero(ComplexF64)
        return :(unsafe_store!($ptr_sym, $z, $idx))
    end
    if node_kind[cid] == TAYLOR_SLOT_SCALAR
        if node_is_const[cid]
            c = node_const[cid]
            return :(unsafe_store!($ptr_sym, $c, $idx))
        end
        s = node_sym[cid]
        return :(unsafe_store!($ptr_sym, $s, $idx))
    end
    sym = node_sym[cid]
    k = order + 1
    return :(unsafe_store!($ptr_sym, $sym.val[$k], $idx))
end

function taylor_extract_output!(
        body::Vector{Expr},
        slot_node::Vector{Int32},
        node_kind::Vector{UInt8},
        needed_mask::Vector{UInt8},
        node_is_const::BitVector,
        node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    m = seq.output_dim
    if m <= 64
        if m > 0
            u_nodes = zeros(Int32, m)
            for (i, k) in seq.u_assignments
                u_nodes[i] = slot_node[k]
            end
            for i in 1:m
                push!(
                    body,
                    taylor_store_stmt(
                        :u_ptr, i, u_nodes[i], node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
        end
    else
        if !seq.all_u_assigned
            z = zero(ComplexF64)
            push!(
                body,
                quote
                    for _i in 1:$m
                        unsafe_store!(u_ptr, $z, _i)
                    end
                end,
            )
        end
        for (i, k) in seq.u_assignments
            push!(
                body,
                taylor_store_stmt(
                    :u_ptr, i, slot_node[k], node_kind, needed_mask,
                    node_is_const, node_const, node_sym, K,
                ),
            )
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function taylor_extract_pair_output!(
        body::Vector{Expr},
        slot_node::Vector{Int32},
        node_kind::Vector{UInt8},
        needed_mask::Vector{UInt8},
        node_is_const::BitVector,
        node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    m = seq.output_dim
    if m <= 64
        if m > 0
            u_nodes = zeros(Int32, m)
            for (i, k) in seq.u_assignments
                u_nodes[i] = slot_node[k]
            end
            for i in 1:m
                cid = u_nodes[i]
                push!(
                    body,
                    taylor_store_stmt(
                        :u_prev_ptr, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K - 1,
                    ),
                )
                push!(
                    body,
                    taylor_store_stmt(
                        :u_curr_ptr, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
        end
    else
        if !seq.all_u_assigned
            z = zero(ComplexF64)
            push!(
                body,
                quote
                    for _i in 1:$m
                        unsafe_store!(u_prev_ptr, $z, _i)
                        unsafe_store!(u_curr_ptr, $z, _i)
                    end
                end,
            )
        end
        for (i, k) in seq.u_assignments
            cid = slot_node[k]
            push!(
                body,
                taylor_store_stmt(
                    :u_prev_ptr, i, cid, node_kind, needed_mask,
                    node_is_const, node_const, node_sym, K - 1,
                ),
            )
            push!(
                body,
                taylor_store_stmt(
                    :u_curr_ptr, i, cid, node_kind, needed_mask,
                    node_is_const, node_const, node_sym, K,
                ),
            )
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function build_single_taylor_body(
        seq::InstructionSequence, N::Int, var_kind::UInt8, raw_param_kind::UInt8,
        K::Int, is_pair::Bool,
    )::Vector{Expr}
    out_mask = is_pair ? UInt8((1 << (K - 1)) | (1 << K)) : UInt8(1 << K)
    g = build_taylor_graph(seq, N, var_kind, raw_param_kind)
    node_avail, needed_mask = compute_taylor_liveness(seq, g, N, out_mask)
    node_sym = fill(:_, g.n_total)
    node_const = zeros(ComplexF64, g.n_total)
    node_is_const = falses(g.n_total)
    cache_slots = zeros(Int, g.n_total)

    body = Expr[]
    emitted_in = init_taylor_inputs!(
        node_sym, node_is_const, node_const, seq, g, needed_mask,
    )
    emit_taylor_instructions!(
        body, emitted_in, node_sym, node_is_const, node_const, seq, g,
        node_avail, needed_mask, N, cache_slots, false,
    )
    if is_pair
        taylor_extract_pair_output!(
            body, g.slot_node, g.node_kind, needed_mask,
            node_is_const, node_const, node_sym, seq, K,
        )
    else
        taylor_extract_output!(
            body, g.slot_node, g.node_kind, needed_mask,
            node_is_const, node_const, node_sym, seq, K,
        )
    end
    return body
end

function should_cache_taylor_node(
        op::OpType.T, in_tup::NTuple{4, Int32}, node_kind::Vector{UInt8},
        needed_3::UInt8,
    )::Bool
    iszero(needed_3) && return false
    op in (
        OpType.OP_NEG, OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
    ) && return false
    if op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
        k1 = node_kind_at(node_kind, in_tup[1])
        k2 = node_kind_at(node_kind, in_tup[2])
        (k1 != TAYLOR_SLOT_FULL || k2 != TAYLOR_SLOT_FULL) && return false
        p_avail = kind_avail_mask(mul_pair_kind(k1, k2, 4), 4)
        iszero(needed_3 & p_avail) && return false
    end
    if op == OpType.OP_MUL
        k1 = node_kind_at(node_kind, in_tup[1])
        k2 = node_kind_at(node_kind, in_tup[2])
        (k1 != TAYLOR_SLOT_FULL || k2 != TAYLOR_SLOT_FULL) && return false
    end
    if op in (
            OpType.OP_INV, OpType.OP_SQRT, OpType.OP_POW_INT,
            OpType.OP_POW, OpType.OP_EXP,
        )
        return true
    end
    if op in (
            OpType.OP_SIN, OpType.OP_COS, OpType.OP_LOG,
            OpType.OP_SINH, OpType.OP_COSH, OpType.OP_TAN,
            OpType.OP_TANH, OpType.OP_ASIN, OpType.OP_ACOS, OpType.OP_ATAN,
        )
        return iszero(needed_3 & 0x0c)
    end
    return !iszero(needed_3 & 0x03)
end

function taylor_rgf_expr(args::Tuple, body::Vector{Expr})::Expr
    return :(
        $(Expr(:tuple, args...)) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_23_exprs(
        seq::InstructionSequence, var_kind::UInt8, raw_param_kind::UInt8,
        is_pair::Bool, tag_id::Float64, @nospecialize(rgf_args::Tuple),
    )::Tuple{Expr, Expr, Int}
    g = build_taylor_graph(seq, 4, var_kind, raw_param_kind)
    out_mask_3 = is_pair ? 0x0c : 0x08
    node_avail_3, needed_3 = compute_taylor_liveness(seq, g, 4, out_mask_3)

    cached_ids = Int32[]
    for t in 1:g.ninstr
        id = g.instr_node[t]
        id == Int32(0) && continue
        g.node_kind[id] == TAYLOR_SLOT_FULL || continue
        op = instruction_op(seq.instructions[t])
        if should_cache_taylor_node(op, g.instr_in[t], g.node_kind, needed_3[id])
            push!(cached_ids, id)
        end
    end

    out_mask_2 = is_pair ? 0x06 : 0x04
    node_avail_2, needed_2 = compute_taylor_liveness(seq, g, 3, out_mask_2, cached_ids)

    dep = falses(g.n_total)
    for id in cached_ids
        dep[id] = true
    end
    for t in g.ninstr:-1:1
        id = g.instr_node[t]
        (id == Int32(0) || !dep[id]) && continue
        op = instruction_op(seq.instructions[t])
        in_tup = g.instr_in[t]
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            cid = in_tup[k]
            cid > Int32(0) && (dep[cid] = true)
        end
    end

    cached_vars = Int[i for i in 1:g.n_var if dep[g.n_const + i]]
    cached_params = Int[j for j in 1:g.n_param if dep[g.n_const + g.n_var + j]]

    cache_slots = zeros(Int, g.n_total)
    tape_len = 0
    var_slots = Int[]
    param_slots = Int[]
    if !isempty(cached_ids)
        cursor = 2
        for _ in cached_vars
            push!(var_slots, cursor)
            cursor += g.var_kind == TAYLOR_SLOT_SCALAR ? 1 : 2
        end
        for _ in cached_params
            push!(param_slots, cursor)
            cursor += g.param_kind == TAYLOR_SLOT_SCALAR ? 1 : 2
        end
        for id in cached_ids
            cache_slots[id] = cursor
            cursor += 2
        end
        tape_len = cursor - 1
    end

    tag_val = ComplexF64(tag_id, 0.0)

    node_sym_2 = fill(:_, g.n_total)
    node_const_2 = zeros(ComplexF64, g.n_total)
    node_is_const_2 = falses(g.n_total)
    body_2 = Expr[]
    emitted_in_2 = init_taylor_inputs!(
        node_sym_2, node_is_const_2, node_const_2, seq, g, needed_2,
    )
    emit_taylor_instructions!(
        body_2, emitted_in_2, node_sym_2, node_is_const_2, node_const_2, seq, g,
        node_avail_2, needed_2, 3, cache_slots, false,
    )
    if !isempty(cached_ids)
        for i in cached_vars
            ensure_taylor_input!(
                body_2, emitted_in_2, Int32(g.n_const + i), g, node_sym_2, needed_2, 3,
            )
        end
        for j in cached_params
            ensure_taylor_input!(
                body_2, emitted_in_2, Int32(g.n_const + g.n_var + j),
                g, node_sym_2, needed_2, 3,
            )
        end
        save_stmts = Expr[]
        for (idx, i) in enumerate(cached_vars)
            vsym = node_sym_2[g.n_const + i]
            sl = var_slots[idx]
            if g.var_kind == TAYLOR_SLOT_SCALAR
                push!(save_stmts, :(unsafe_store!(tape_ptr, $vsym, $sl)))
            else
                push!(save_stmts, :(unsafe_store!(tape_ptr, $vsym.val[1], $sl)))
                push!(save_stmts, :(unsafe_store!(tape_ptr, $vsym.val[2], $(sl + 1))))
            end
        end
        for (idx, j) in enumerate(cached_params)
            psym = node_sym_2[g.n_const + g.n_var + j]
            sl = param_slots[idx]
            if g.param_kind == TAYLOR_SLOT_SCALAR
                push!(save_stmts, :(unsafe_store!(tape_ptr, $psym, $sl)))
            else
                push!(save_stmts, :(unsafe_store!(tape_ptr, $psym.val[1], $sl)))
                push!(save_stmts, :(unsafe_store!(tape_ptr, $psym.val[2], $(sl + 1))))
            end
        end
        for id in cached_ids
            nsym = node_sym_2[id]
            sl = cache_slots[id]
            push!(save_stmts, :(unsafe_store!(tape_ptr, $nsym.val[1], $sl)))
            push!(save_stmts, :(unsafe_store!(tape_ptr, $nsym.val[2], $(sl + 1))))
        end
        push!(save_stmts, :(unsafe_store!(tape_ptr, $tag_val, 1)))
        push!(
            body_2,
            quote
                if tape_ptr != C_NULL
                    $(save_stmts...)
                end
            end,
        )
    end
    if is_pair
        taylor_extract_pair_output!(
            body_2, g.slot_node, g.node_kind, needed_2,
            node_is_const_2, node_const_2, node_sym_2, seq, 2,
        )
    else
        taylor_extract_output!(
            body_2, g.slot_node, g.node_kind, needed_2,
            node_is_const_2, node_const_2, node_sym_2, seq, 2,
        )
    end

    input_sym_3 = fill(:_, g.n_total)
    input_const_3 = zeros(ComplexF64, g.n_total)
    input_is_const_3 = falses(g.n_total)
    body_3 = Expr[]
    emitted_in_3 = init_taylor_inputs!(
        input_sym_3, input_is_const_3, input_const_3, seq, g, needed_3,
    )

    if !isempty(cached_ids)
        push!(
            body_3,
            :(_hit = tape_ptr != C_NULL && unsafe_load(tape_ptr, 1) === $tag_val),
        )
        checks = Expr[]
        for (idx, i) in enumerate(cached_vars)
            sl = var_slots[idx]
            if g.var_kind == TAYLOR_SLOT_SCALAR
                push!(checks, :(unsafe_load(x_ptr, $i) === unsafe_load(tape_ptr, $sl)))
            elseif i == 1
                push!(checks, :(unsafe_load(tx_ptr, 1) === unsafe_load(tape_ptr, $sl)))
                push!(checks, :(unsafe_load(tx_ptr, 2) === unsafe_load(tape_ptr, $(sl + 1))))
            else
                im1 = i - 1
                push!(
                    checks,
                    :(unsafe_load(tx_ptr, $im1 * _txs + 1) === unsafe_load(tape_ptr, $sl)),
                )
                push!(
                    checks,
                    :(unsafe_load(tx_ptr, $im1 * _txs + 2) === unsafe_load(tape_ptr, $(sl + 1))),
                )
            end
        end
        for (idx, j) in enumerate(cached_params)
            sl = param_slots[idx]
            if g.param_kind == TAYLOR_SLOT_SCALAR
                push!(checks, :(unsafe_load(p_ptr, $j) === unsafe_load(tape_ptr, $sl)))
            elseif j == 1
                push!(checks, :(unsafe_load(tp_ptr, 1) === unsafe_load(tape_ptr, $sl)))
                push!(checks, :(unsafe_load(tp_ptr, 2) === unsafe_load(tape_ptr, $(sl + 1))))
            else
                jm1 = j - 1
                push!(
                    checks,
                    :(unsafe_load(tp_ptr, $jm1 * _tps + 1) === unsafe_load(tape_ptr, $sl)),
                )
                push!(
                    checks,
                    :(unsafe_load(tp_ptr, $jm1 * _tps + 2) === unsafe_load(tape_ptr, $(sl + 1))),
                )
            end
        end
        nchk = length(checks)
        idx_c = 1
        while idx_c <= nchk
            stop_c = min(idx_c + 7, nchk)
            chunk = checks[idx_c]
            for k in (idx_c + 1):stop_c
                chunk = :($chunk & $(checks[k]))
            end
            push!(body_3, :(_hit && (_hit = $chunk)))
            idx_c = stop_c + 1
        end

        fast_emitted = copy(emitted_in_3)
        fast_sym = copy(input_sym_3)
        fast_const = copy(input_const_3)
        fast_is_const = copy(input_is_const_3)
        fast_body = Expr[]
        emit_taylor_instructions!(
            fast_body, fast_emitted, fast_sym, fast_is_const, fast_const, seq, g,
            node_avail_3, needed_3, 4, cache_slots, true,
        )
        if is_pair
            taylor_extract_pair_output!(
                fast_body, g.slot_node, g.node_kind, needed_3,
                fast_is_const, fast_const, fast_sym, seq, 3,
            )
        else
            taylor_extract_output!(
                fast_body, g.slot_node, g.node_kind, needed_3,
                fast_is_const, fast_const, fast_sym, seq, 3,
            )
        end
        push!(
            body_3,
            quote
                if _hit
                    $(fast_body...)
                end
            end,
        )
    end

    slow_emitted = copy(emitted_in_3)
    slow_sym = copy(input_sym_3)
    slow_const = copy(input_const_3)
    slow_is_const = copy(input_is_const_3)
    emit_taylor_instructions!(
        body_3, slow_emitted, slow_sym, slow_is_const, slow_const, seq, g,
        node_avail_3, needed_3, 4, cache_slots, false,
    )
    if is_pair
        taylor_extract_pair_output!(
            body_3, g.slot_node, g.node_kind, needed_3,
            slow_is_const, slow_const, slow_sym, seq, 3,
        )
    else
        taylor_extract_output!(
            body_3, g.slot_node, g.node_kind, needed_3,
            slow_is_const, slow_const, slow_sym, seq, 3,
        )
    end

    return (
        taylor_rgf_expr(rgf_args, body_2),
        taylor_rgf_expr(rgf_args, body_3),
        tape_len,
    )
end

function instruction_sequence_to_taylor_1_expr(seq::InstructionSequence)::Expr
    body = build_single_taylor_body(seq, 2, TAYLOR_SLOT_FULL, TAYLOR_SLOT_SCALAR, 1, false)
    return taylor_rgf_expr((:u_ptr, :tx_ptr, :_txs, :p_ptr), body)
end

function instruction_sequence_to_taylor_scalar_x_param_expr(
        seq::InstructionSequence, ::Val{1},
    )::Expr
    body = build_single_taylor_body(seq, 2, TAYLOR_SLOT_SCALAR, TAYLOR_SLOT_FULL, 1, false)
    return taylor_rgf_expr((:u_ptr, :x_ptr, :tp_ptr, :_tps), body)
end

function is_polynomial_taylor_instr(instr::Instruction)::Bool
    op = instruction_op(instr)
    if op == OpType.OP_POW_INT
        return instruction_input(instr)[2] >= Int32(0)
    end
    return op in (
        OpType.OP_STOP, OpType.OP_IDENTITY, OpType.OP_NEG,
        OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
        OpType.OP_MUL, OpType.OP_MUL3, OpType.OP_MUL4,
        OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL,
        OpType.OP_MULMULADD, OpType.OP_MULMULSUB, OpType.OP_SQR, OpType.OP_CB,
    )
end

function has_constant_param_derivative(seq::InstructionSequence)::Bool
    all(is_polynomial_taylor_instr, seq.instructions) || return false
    isempty(seq.parameters_range) && return true
    g = build_taylor_graph(seq, 2, TAYLOR_SLOT_SCALAR, TAYLOR_SLOT_FULL)
    _, needed = compute_taylor_liveness(seq, g, 2, 0x02)
    for i in 1:g.n_var
        iszero(needed[g.n_const + i]) || return false
    end
    for j in 1:g.n_param
        iszero(needed[g.n_const + g.n_var + j] & 0x01) || return false
    end
    return true
end

function instruction_sequence_to_eval_expr(seq::InstructionSequence)::Expr
    body, slot_node, node_sym = build_eval_ssa(seq, false)
    emit_u_stores!(body, slot_node, node_sym, seq)
    push!(body, :(return ok))
    return :(
        (u_ptr, x_ptr, p_ptr) -> @inbounds begin
            $(body...)
        end
    )
end

function jac_store_stmt(
        row::Int, col::Int, seq::InstructionSequence,
        node_sym::Vector{Symbol}, cid::Int32,
    )::Expr
    if col == 1
        return eval_ptr_store_stmt(:U_ptr, row, seq, node_sym, cid)
    end
    return eval_ptr_store_stmt(:U_ptr, :($(Symbol(:_c, col)) + $row), seq, node_sym, cid)
end

jac_col_row(a::JacobianAssignment)::Tuple{Int32, Int32} = (a.col, a.row)

function instruction_sequence_to_jac_expr(seq::InstructionSequence)::Expr
    body, slot_node, node_sym = build_eval_ssa(seq, true)

    m = seq.output_dim
    n = length(seq.variables_range)
    if m > 0 && n > 0
        if m * n > 256 && !seq.all_U_assigned
            z = zero(ComplexF64)
            push!(
                body,
                quote
                    for _col in 1:$n
                        _base = (_col - 1) * _stride
                        for _row in 1:$m
                            unsafe_store!(U_ptr, $z, _base + _row)
                        end
                    end
                end,
            )
        end
        if (m * n <= 256 || !isempty(seq.U_assignments)) && n >= 2
            push!(body, :(_c2 = _stride))
            for col in 3:n
                push!(body, :($(Symbol(:_c, col)) = $(Symbol(:_c, col - 1)) + _stride))
            end
        end
        if m * n <= 256
            node_grid = zeros(Int32, m, n)
            for a in seq.U_assignments
                node_grid[a.row, a.col] = slot_node[Int(a.slot)]
            end
            for col in 1:n, row in 1:m
                push!(
                    body,
                    jac_store_stmt(row, col, seq, node_sym, node_grid[row, col]),
                )
            end
        else
            sorted_U = sort(seq.U_assignments; by = jac_col_row)
            for a in sorted_U
                push!(
                    body,
                    jac_store_stmt(
                        Int(a.row), Int(a.col), seq, node_sym, slot_node[Int(a.slot)],
                    ),
                )
            end
        end
    end

    emit_u_stores!(body, slot_node, node_sym, seq)
    push!(body, :(return ok))
    return :(
        (u_ptr, U_ptr, _stride, x_ptr, p_ptr) -> @inbounds begin
            $(body...)
        end
    )
end

function within_codegen_limit(seq::InstructionSequence, include_jac::Bool)::Bool
    active_instruction_count(seq.instructions) <= CODEGEN_MAX_INSTRUCTIONS || return false
    length(seq.u_assignments) > CODEGEN_MAX_INSTRUCTIONS && return false
    include_jac && length(seq.U_assignments) > CODEGEN_MAX_INSTRUCTIONS && return false
    return true
end

end # module Codegen
