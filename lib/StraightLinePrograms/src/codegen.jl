function op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), op_call(op))
end

inverts(instr::Instruction)::Bool = instruction_op(instr) == OpType.OP_INV

const WINDOWED_OP_INV = GlobalRef(parentmodule(OpType), :windowed_op_inv)

function taylor_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:taylor_, op_call(op)))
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
    body = Expr[]

    any_var = false
    for i in 1:n_var
        if live[n_const + i]
            any_var = true
            break
        end
    end
    if any_var
        push!(body, :(xmem = x.mem))
        for i in 1:n_var
            id = n_const + i
            live[id] || continue
            sym = Symbol(:_x, i)
            node_sym[id] = sym
            push!(body, :($sym = xmem[$i]))
        end
    end

    any_param = false
    for i in 1:n_param
        if live[n_const + n_var + i]
            any_param = true
            break
        end
    end
    if any_param
        push!(body, :(pmem = p.mem))
        for i in 1:n_param
            id = n_const + n_var + i
            live[id] || continue
            sym = Symbol(:_p, i)
            node_sym[id] = sym
            push!(body, :($sym = pmem[$i]))
        end
    end

    push!(body, :(ok = true))
    operands = Any[]
    for t in 1:ninstr
        id = instr_node[t]
        (id == Int32(0) || !live[id]) && continue
        instr = seq.instructions[t]
        op = instruction_op(instr)
        in_tup = instr_in[t]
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

    return body, slot_node, node_sym
end

function eval_node_store_stmt(
        lhs::Expr, seq::InstructionSequence, node_sym::Vector{Symbol}, cid::Int32,
    )::Expr
    n_const = length(seq.constants_range)
    if cid == Int32(0)
        z = zero(ComplexF64)
        return :($lhs = $z)
    elseif cid <= n_const
        c = seq.constants[cid]
        return :($lhs = $c)
    else
        sym = node_sym[cid]
        return :($lhs = $sym)
    end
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
        push!(body, :(umem = u.mem))
        u_nodes = zeros(Int32, m)
        for (i, k) in seq.u_assignments
            u_nodes[i] = slot_node[k]
        end
        for i in 1:m
            push!(body, eval_node_store_stmt(:(umem[$i]), seq, node_sym, u_nodes[i]))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u, zero(ComplexF64))))
        end
        if !isempty(seq.u_assignments)
            push!(body, :(umem = u.mem))
            for (i, k) in seq.u_assignments
                push!(body, eval_node_store_stmt(:(umem[$i]), seq, node_sym, slot_node[k]))
            end
        end
    end
    return nothing
end

@inline function taylor_node_operand(
        cid::Int32, node_is_const::BitVector, node_const::Vector{ComplexF64},
        node_sym::Vector{Symbol},
    )
    cid == Int32(0) && return zero(ComplexF64)
    return node_is_const[cid] ? node_const[cid] : node_sym[cid]
end

function promoted_taylor_node_operand(
        tts_ref::GlobalRef, N::Int, cid::Int32, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol},
    )::Expr
    op = taylor_node_operand(cid, node_is_const, node_const, node_sym)
    return :($tts_ref{$N, ComplexF64}($op))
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
    op1 = (N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE) ?
        promoted_taylor_node_operand(tts_ref, N, c1, node_is_const, node_const, node_sym) :
        taylor_node_operand(c1, node_is_const, node_const, node_sym)
    op2 = taylor_node_operand(c2, node_is_const, node_const, node_sym)
    fn = (k1 == TAYLOR_SLOT_SCALAR && k2 == TAYLOR_SLOT_SCALAR) ?
        op_globalref(OpType.OP_MUL) : taylor_op_globalref(OpType.OP_MUL)
    return Expr(:call, fn, op1, op2)
end

function build_taylor_ssa(
        seq::InstructionSequence, N::Int, var_kind::UInt8, raw_param_kind::UInt8,
        out_mask::UInt8,
    )::Tuple{
        Vector{Expr}, Vector{Int32}, Vector{UInt8}, Vector{UInt8},
        BitVector, Vector{ComplexF64}, Vector{Symbol},
    }
    param_kind = (N == 2 && raw_param_kind == TAYLOR_SLOT_AFFINE) ?
        TAYLOR_SLOT_FULL : raw_param_kind
    n_const = length(seq.constants_range)
    n_var = length(seq.variables_range)
    n_param = length(seq.parameters_range)
    n_inputs = n_const + n_var + n_param
    ninstr = active_instruction_count(seq.instructions)
    n_total = n_inputs + ninstr
    nslots = max_sequence_slot(seq)

    node_kind = fill(TAYLOR_SLOT_SCALAR, n_total)
    node_avail = zeros(UInt8, n_total)
    slot_node = zeros(Int32, nslots)

    for (i, k) in enumerate(seq.constants_range)
        node_kind[i] = TAYLOR_SLOT_SCALAR
        node_avail[i] = 0x01
        slot_node[k] = Int32(i)
    end
    var_avail = kind_avail_mask(var_kind, N)
    for (i, k) in enumerate(seq.variables_range)
        id = n_const + i
        node_kind[id] = var_kind
        node_avail[id] = var_avail
        slot_node[k] = Int32(id)
    end
    param_avail = kind_avail_mask(param_kind, N)
    for (i, k) in enumerate(seq.parameters_range)
        id = n_const + n_var + i
        node_kind[id] = param_kind
        node_avail[id] = param_avail
        slot_node[k] = Int32(id)
    end

    # Pass 1: forward SSA construction and slot-kind inference.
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
                node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N,
            )
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            max(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N,
                ),
                node_kind_at(node_kind, in_tup[3]),
            )
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            max(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N,
                ),
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[3]), node_kind_at(node_kind, in_tup[4]), N,
                ),
            )
        elseif op == OpType.OP_MUL3
            mul_pair_kind(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N,
                ),
                node_kind_at(node_kind, in_tup[3]),
                N,
            )
        elseif op == OpType.OP_MUL4
            mul_pair_kind(
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[1]), node_kind_at(node_kind, in_tup[2]), N,
                ),
                mul_pair_kind(
                    node_kind_at(node_kind, in_tup[3]), node_kind_at(node_kind, in_tup[4]), N,
                ),
                N,
            )
        else
            TAYLOR_SLOT_FULL
        end

        id = Int32(n_inputs + t)
        instr_node[t] = id
        node_kind[id] = out_k
        node_avail[id] = kind_avail_mask(out_k, N)
        slot_node[out] = id
    end

    # Pass 2: backward order-liveness propagation and dead-operand pruning.
    needed_mask = zeros(UInt8, n_total)
    for (_, k) in seq.u_assignments
        mark_needed!(needed_mask, node_avail, slot_node[k], out_mask)
    end
    for t in ninstr:-1:1
        id = instr_node[t]
        id == Int32(0) && continue
        needed = needed_mask[id]
        needed == 0x00 && continue
        op = instruction_op(seq.instructions[t])
        in_tup = instr_in[t]
        if op in (
                OpType.OP_NEG, OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
            )
            for k in 1:arity(op)
                mark_needed!(needed_mask, node_avail, in_tup[k], needed)
            end
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            c1, c2, c3 = in_tup[1], in_tup[2], in_tup[3]
            p_avail = kind_avail_mask(
                mul_pair_kind(node_kind_at(node_kind, c1), node_kind_at(node_kind, c2), N), N,
            )
            if !iszero(needed & p_avail)
                fmask = full_order_mask(needed)
                mark_needed!(needed_mask, node_avail, c1, fmask)
                mark_needed!(needed_mask, node_avail, c2, fmask)
            end
            mark_needed!(needed_mask, node_avail, c3, needed)
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            c1, c2, c3, c4 = in_tup[1], in_tup[2], in_tup[3], in_tup[4]
            p1_avail = kind_avail_mask(
                mul_pair_kind(node_kind_at(node_kind, c1), node_kind_at(node_kind, c2), N), N,
            )
            p2_avail = kind_avail_mask(
                mul_pair_kind(node_kind_at(node_kind, c3), node_kind_at(node_kind, c4), N), N,
            )
            fmask = full_order_mask(needed)
            if !iszero(needed & p1_avail)
                mark_needed!(needed_mask, node_avail, c1, fmask)
                mark_needed!(needed_mask, node_avail, c2, fmask)
            end
            if !iszero(needed & p2_avail)
                mark_needed!(needed_mask, node_avail, c3, fmask)
                mark_needed!(needed_mask, node_avail, c4, fmask)
            end
        else
            fmask = full_order_mask(needed)
            for k in 1:arity(op)
                should_use_index_not_reference(op, k) && continue
                mark_needed!(needed_mask, node_avail, in_tup[k], fmask)
            end
        end
    end

    # Pass 3: emit live input loads and simplified live instructions.
    tts_ref = taylor_series_globalref()
    node_sym = fill(:_, n_total)
    node_const = zeros(ComplexF64, n_total)
    node_is_const = falses(n_total)
    for i in 1:n_const
        node_is_const[i] = true
        node_const[i] = seq.constants[i]
    end

    body = Expr[]
    any_var = false
    any_var_ge2 = false
    for i in 1:n_var
        if !iszero(needed_mask[n_const + i])
            any_var = true
            i >= 2 && (any_var_ge2 = true)
        end
    end
    if any_var
        if var_kind == TAYLOR_SLOT_SCALAR
            push!(body, :(xmem = x.mem))
            for i in 1:n_var
                id = n_const + i
                iszero(needed_mask[id]) && continue
                sym = Symbol(:_x, i)
                node_sym[id] = sym
                push!(body, :($sym = xmem[$i]))
            end
        else
            push!(body, :(txmem = tx.data.mem))
            any_var_ge2 && push!(body, :(_txs = size(tx.data, 1)))
            for i in 1:n_var
                id = n_const + i
                iszero(needed_mask[id]) && continue
                sym = Symbol(:_x, i)
                node_sym[id] = sym
                tup = if i == 1
                    Expr(:tuple, (:(txmem[$r]) for r in 1:N)...)
                else
                    im1 = i - 1
                    Expr(:tuple, (:(txmem[$im1 * _txs + $r]) for r in 1:N)...)
                end
                push!(body, :($sym = $tts_ref{$N, ComplexF64}($tup)))
            end
        end
    end

    any_param = false
    any_param_ge2 = false
    for i in 1:n_param
        if !iszero(needed_mask[n_const + n_var + i])
            any_param = true
            i >= 2 && (any_param_ge2 = true)
        end
    end
    if any_param
        if param_kind == TAYLOR_SLOT_SCALAR
            push!(body, :(pmem = p.mem))
            for i in 1:n_param
                id = n_const + n_var + i
                iszero(needed_mask[id]) && continue
                sym = Symbol(:_p, i)
                node_sym[id] = sym
                push!(body, :($sym = pmem[$i]))
            end
        else
            Np = param_kind == TAYLOR_SLOT_AFFINE ? 2 : N
            push!(body, :(tpmem = tp.data.mem))
            any_param_ge2 && push!(body, :(_tps = size(tp.data, 1)))
            for i in 1:n_param
                id = n_const + n_var + i
                iszero(needed_mask[id]) && continue
                sym = Symbol(:_p, i)
                node_sym[id] = sym
                tup = if i == 1
                    Expr(:tuple, (:(tpmem[$r]) for r in 1:Np)...)
                else
                    im1 = i - 1
                    Expr(:tuple, (:(tpmem[$im1 * _tps + $r]) for r in 1:Np)...)
                end
                push!(body, :($sym = $tts_ref{$Np, ComplexF64}($tup)))
            end
        end
    end

    operands = Any[]
    live_terms = Int32[]
    for t in 1:ninstr
        id = instr_node[t]
        id == Int32(0) && continue
        needed = needed_mask[id]
        needed == 0x00 && continue
        op = instruction_op(seq.instructions[t])
        in_tup = instr_in[t]
        out_k = node_kind[id]
        sym = Symbol(:v, t)
        a = arity(op)

        if out_k == TAYLOR_SLOT_SCALAR
            node_sym[id] = sym
            empty!(operands)
            for k in 1:a
                if should_use_index_not_reference(op, k)
                    push!(operands, Int(in_tup[k]))
                else
                    push!(
                        operands,
                        taylor_node_operand(in_tup[k], node_is_const, node_const, node_sym),
                    )
                end
            end
            push!(body, :($sym = $(Expr(:call, op_globalref(op), operands...))))
        elseif op == OpType.OP_NEG
            node_sym[id] = sym
            op1 = taylor_node_operand(in_tup[1], node_is_const, node_const, node_sym)
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_NEG), op1))))
        elseif op == OpType.OP_SUB
            c1, c2 = in_tup[1], in_tup[2]
            l1 = !iszero(needed & node_avail_at(node_avail, c1))
            l2 = !iszero(needed & node_avail_at(node_avail, c2))
            if l1 && l2
                node_sym[id] = sym
                op1 = taylor_node_operand(c1, node_is_const, node_const, node_sym)
                op2 = taylor_node_operand(c2, node_is_const, node_const, node_sym)
                push!(
                    body,
                    :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_SUB), op1, op2))),
                )
            elseif l1
                alias_taylor_node!(id, c1, node_is_const, node_const, node_sym)
            else
                node_sym[id] = sym
                op2 = taylor_node_operand(c2, node_is_const, node_const, node_sym)
                push!(body, :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_NEG), op2))))
            end
        elseif op in (OpType.OP_ADD, OpType.OP_ADD3, OpType.OP_ADD4)
            empty!(live_terms)
            for k in 1:a
                cid = in_tup[k]
                !iszero(needed & node_avail_at(node_avail, cid)) && push!(live_terms, cid)
            end
            nlive = length(live_terms)
            if nlive == 1
                alias_taylor_node!(id, live_terms[1], node_is_const, node_const, node_sym)
            else
                node_sym[id] = sym
                empty!(operands)
                for cid in live_terms
                    push!(
                        operands,
                        taylor_node_operand(cid, node_is_const, node_const, node_sym),
                    )
                end
                red_op = nlive == 2 ? OpType.OP_ADD :
                    (nlive == 3 ? OpType.OP_ADD3 : OpType.OP_ADD4)
                push!(body, :($sym = $(Expr(:call, taylor_op_globalref(red_op), operands...))))
            end
        elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
            c1, c2, c3 = in_tup[1], in_tup[2], in_tup[3]
            k1 = node_kind_at(node_kind, c1)
            k2 = node_kind_at(node_kind, c2)
            p_avail = kind_avail_mask(mul_pair_kind(k1, k2, N), N)
            p_live = !iszero(needed & p_avail)
            c_live = !iszero(needed & node_avail_at(node_avail, c3))
            if p_live && c_live
                node_sym[id] = sym
                op1 = (N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE) ?
                    promoted_taylor_node_operand(
                        tts_ref, N, c1, node_is_const, node_const, node_sym,
                    ) :
                    taylor_node_operand(c1, node_is_const, node_const, node_sym)
                op2 = taylor_node_operand(c2, node_is_const, node_const, node_sym)
                op3 = taylor_node_operand(c3, node_is_const, node_const, node_sym)
                push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), op1, op2, op3))))
            elseif p_live
                node_sym[id] = sym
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
                if op == OpType.OP_MULSUB
                    node_sym[id] = sym
                    op3 = taylor_node_operand(c3, node_is_const, node_const, node_sym)
                    push!(
                        body,
                        :($sym = $(Expr(:call, taylor_op_globalref(OpType.OP_NEG), op3))),
                    )
                else
                    alias_taylor_node!(id, c3, node_is_const, node_const, node_sym)
                end
            end
        elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
            c1, c2, c3, c4 = in_tup[1], in_tup[2], in_tup[3], in_tup[4]
            k1 = node_kind_at(node_kind, c1)
            k2 = node_kind_at(node_kind, c2)
            k3 = node_kind_at(node_kind, c3)
            k4 = node_kind_at(node_kind, c4)
            p1_live = !iszero(needed & kind_avail_mask(mul_pair_kind(k1, k2, N), N))
            p2_live = !iszero(needed & kind_avail_mask(mul_pair_kind(k3, k4, N), N))
            node_sym[id] = sym
            if p1_live && p2_live
                op1 = (N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE) ?
                    promoted_taylor_node_operand(
                        tts_ref, N, c1, node_is_const, node_const, node_sym,
                    ) :
                    taylor_node_operand(c1, node_is_const, node_const, node_sym)
                op2 = taylor_node_operand(c2, node_is_const, node_const, node_sym)
                op3 = (N > 2 && k3 == TAYLOR_SLOT_AFFINE && k4 == TAYLOR_SLOT_AFFINE) ?
                    promoted_taylor_node_operand(
                        tts_ref, N, c3, node_is_const, node_const, node_sym,
                    ) :
                    taylor_node_operand(c3, node_is_const, node_const, node_sym)
                op4 = taylor_node_operand(c4, node_is_const, node_const, node_sym)
                push!(
                    body,
                    :($sym = $(Expr(:call, taylor_op_globalref(op), op1, op2, op3, op4))),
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
            node_sym[id] = sym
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
                    push!(
                        operands,
                        taylor_node_operand(cid, node_is_const, node_const, node_sym),
                    )
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
        else
            node_sym[id] = sym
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
                        push!(
                            operands,
                            taylor_node_operand(cid, node_is_const, node_const, node_sym),
                        )
                    end
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
        end
    end

    return body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym
end

function taylor_store_stmt(
        lhs::Symbol, idx::Int, cid::Int32, node_kind::Vector{UInt8},
        needed_mask::Vector{UInt8}, node_is_const::BitVector,
        node_const::Vector{ComplexF64}, node_sym::Vector{Symbol}, order::Int,
    )::Expr
    if cid == Int32(0) || iszero(needed_mask[cid] & UInt8(1 << order))
        z = zero(ComplexF64)
        return :($lhs[$idx] = $z)
    end
    if node_kind[cid] == TAYLOR_SLOT_SCALAR
        val = node_is_const[cid] ? node_const[cid] : node_sym[cid]
        return :($lhs[$idx] = $val)
    end
    sym = node_sym[cid]
    k = order + 1
    return :($lhs[$idx] = $sym.val[$k])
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
            push!(body, :(umem = u.mem))
            u_nodes = zeros(Int32, m)
            for (i, k) in seq.u_assignments
                u_nodes[i] = slot_node[k]
            end
            for i in 1:m
                push!(
                    body,
                    taylor_store_stmt(
                        :umem, i, u_nodes[i], node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u, zero(ComplexF64))))
        end
        if !isempty(seq.u_assignments)
            push!(body, :(umem = u.mem))
            for (i, k) in seq.u_assignments
                push!(
                    body,
                    taylor_store_stmt(
                        :umem, i, slot_node[k], node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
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
            push!(body, :(u_prev_mem = u_prev.mem))
            push!(body, :(u_curr_mem = u_curr.mem))
            u_nodes = zeros(Int32, m)
            for (i, k) in seq.u_assignments
                u_nodes[i] = slot_node[k]
            end
            for i in 1:m
                cid = u_nodes[i]
                push!(
                    body,
                    taylor_store_stmt(
                        :u_prev_mem, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K - 1,
                    ),
                )
                push!(
                    body,
                    taylor_store_stmt(
                        :u_curr_mem, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u_prev, zero(ComplexF64))))
            push!(body, :(fill!(u_curr, zero(ComplexF64))))
        end
        if !isempty(seq.u_assignments)
            push!(body, :(u_prev_mem = u_prev.mem))
            push!(body, :(u_curr_mem = u_curr.mem))
            for (i, k) in seq.u_assignments
                cid = slot_node[k]
                push!(
                    body,
                    taylor_store_stmt(
                        :u_prev_mem, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K - 1,
                    ),
                )
                push!(
                    body,
                    taylor_store_stmt(
                        :u_curr_mem, i, cid, node_kind, needed_mask,
                        node_is_const, node_const, node_sym, K,
                    ),
                )
            end
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function instruction_sequence_to_taylor_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, K + 1, TAYLOR_SLOT_FULL, TAYLOR_SLOT_SCALAR, UInt8(1 << K),
    )
    taylor_extract_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, K,
    )
    return :(
        (u, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, K + 1, TAYLOR_SLOT_FULL, TAYLOR_SLOT_FULL, UInt8(1 << K),
    )
    taylor_extract_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, K,
    )
    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_affine_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, K + 1, TAYLOR_SLOT_FULL, TAYLOR_SLOT_AFFINE, UInt8(1 << K),
    )
    taylor_extract_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, K,
    )
    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_scalar_x_param_expr(
        seq::InstructionSequence, ::Val{1},
    )::Expr
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, 2, TAYLOR_SLOT_SCALAR, TAYLOR_SLOT_FULL, 0x02,
    )
    taylor_extract_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, 1,
    )
    return :(
        (u, x, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    out_mask = UInt8((1 << (K - 1)) | (1 << K))
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, K + 1, TAYLOR_SLOT_FULL, TAYLOR_SLOT_SCALAR, out_mask,
    )
    taylor_extract_pair_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, K,
    )
    return :(
        (u_prev, u_curr, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    out_mask = UInt8((1 << (K - 1)) | (1 << K))
    body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym =
        build_taylor_ssa(
        seq, K + 1, TAYLOR_SLOT_FULL, TAYLOR_SLOT_FULL, out_mask,
    )
    taylor_extract_pair_output!(
        body, slot_node, node_kind, needed_mask, node_is_const, node_const, node_sym,
        seq, K,
    )
    return :(
        (u_prev, u_curr, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_eval_expr(seq::InstructionSequence)::Expr
    body, slot_node, node_sym = build_eval_ssa(seq, false)
    emit_u_stores!(body, slot_node, node_sym, seq)
    push!(body, :(return ok))
    return :(
        (u, x, p) -> @inbounds begin
            $(body...)
        end
    )
end

jac_linear_lhs(row::Int, col::Int)::Expr =
    col == 1 ? :(Umem[$row]) : :(Umem[$(Symbol(:_c, col)) + $row])

jac_col_row(a::JacobianAssignment)::Tuple{Int32, Int32} = (a.col, a.row)

function instruction_sequence_to_jac_expr(seq::InstructionSequence)::Expr
    body, slot_node, node_sym = build_eval_ssa(seq, true)

    m = seq.output_dim
    n = length(seq.variables_range)
    if m > 0 && n > 0
        if m * n > 256 && !seq.all_U_assigned
            push!(body, :(fill!(U, zero(ComplexF64))))
        end
        if m * n <= 256 || !isempty(seq.U_assignments)
            push!(body, :(Umem = U.mem))
            if n >= 2
                push!(body, :(_stride = size(U, 1)))
                push!(body, :(_c2 = _stride))
                for col in 3:n
                    push!(body, :($(Symbol(:_c, col)) = $(Symbol(:_c, col - 1)) + _stride))
                end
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
                    eval_node_store_stmt(
                        jac_linear_lhs(row, col), seq, node_sym, node_grid[row, col],
                    ),
                )
            end
        else
            sorted_U = sort(seq.U_assignments; by = jac_col_row)
            for a in sorted_U
                push!(
                    body,
                    eval_node_store_stmt(
                        jac_linear_lhs(Int(a.row), Int(a.col)), seq, node_sym,
                        slot_node[Int(a.slot)],
                    ),
                )
            end
        end
    end

    emit_u_stores!(body, slot_node, node_sym, seq)
    push!(body, :(return ok))
    return :(
        (u, U, x, p) -> @inbounds begin
            $(body...)
        end
    )
end
