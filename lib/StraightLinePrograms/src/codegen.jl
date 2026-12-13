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

function used_input_slots(seq::InstructionSequence, nslots::Int)::BitVector
    used = falses(nslots)
    for instr in seq.instructions
        op = instruction_op(instr)
        op == OpType.OP_STOP && break
        inp = instruction_input(instr)
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            s = Int(inp[k])
            1 <= s <= nslots && (used[s] = true)
        end
    end
    for (_, k) in seq.u_assignments
        1 <= k <= nslots && (used[k] = true)
    end
    for a in seq.U_assignments
        s = Int(a.slot)
        1 <= s <= nslots && (used[s] = true)
    end
    return used
end

@inline is_constant_slot(seq::InstructionSequence, slot::Int)::Bool =
    slot in seq.constants_range

@inline constant_at_slot(seq::InstructionSequence, slot::Int)::ComplexF64 =
    seq.constants[slot - first(seq.constants_range) + 1]

function build_eval_tape_symbol_map(
        seq::InstructionSequence,
    )::Tuple{Vector{Symbol}, Vector{Expr}}
    nslots = max_sequence_slot(seq)
    used = used_input_slots(seq, nslots)
    tape_sym = fill(:_, nslots)
    preamble = Expr[]
    for (i, k) in enumerate(seq.variables_range)
        used[k] || continue
        sym = Symbol(:_x, i)
        tape_sym[k] = sym
        push!(preamble, :($sym = x[$i]))
    end
    for (i, k) in enumerate(seq.parameters_range)
        used[k] || continue
        sym = Symbol(:_p, i)
        tape_sym[k] = sym
        push!(preamble, :($sym = p[$i]))
    end
    return tape_sym, preamble
end

const TAYLOR_SLOT_SCALAR = 0x00
const TAYLOR_SLOT_AFFINE = 0x01
const TAYLOR_SLOT_FULL = 0x02

function build_taylor_tape_symbol_map(
        seq::InstructionSequence, param_kind::UInt8,
    )::Tuple{Vector{Symbol}, Vector{UInt8}, Vector{Expr}}
    nslots = max_sequence_slot(seq)
    used = used_input_slots(seq, nslots)
    tape_sym = fill(:_, nslots)
    slot_kind = fill(TAYLOR_SLOT_FULL, nslots)
    preamble = Expr[]
    for k in seq.constants_range
        slot_kind[k] = TAYLOR_SLOT_SCALAR
    end
    for (i, k) in enumerate(seq.variables_range)
        used[k] || continue
        sym = Symbol(:_x, i)
        tape_sym[k] = sym
        push!(preamble, :($sym = tx[$i]))
    end
    for (i, k) in enumerate(seq.parameters_range)
        slot_kind[k] = param_kind
        used[k] || continue
        sym = Symbol(:_p, i)
        tape_sym[k] = sym
        if param_kind == TAYLOR_SLOT_SCALAR
            push!(preamble, :($sym = p[$i]))
        else
            push!(preamble, :($sym = tp[$i]))
        end
    end
    return tape_sym, slot_kind, preamble
end

function slot_operand!(
        operands::Vector{Any}, seq::InstructionSequence, tape_sym::Vector{Symbol}, slot::Int,
    )::Nothing
    if is_constant_slot(seq, slot)
        push!(operands, constant_at_slot(seq, slot))
    else
        push!(operands, tape_sym[slot])
    end
    return nothing
end

function emit_eval_instruction_body!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        seq::InstructionSequence,
    )::Nothing
    operands = Any[]
    for instr in seq.instructions
        op = instruction_op(instr)
        op == OpType.OP_STOP && break
        inp = instruction_input(instr)
        out = Int(instruction_output(instr))
        sym = Symbol(:τ, out)
        tape_sym[out] = sym
        empty!(operands)
        for k in 1:arity(op)
            if should_use_index_not_reference(op, k)
                push!(operands, Int(inp[k]))
            else
                slot_operand!(operands, seq, tape_sym, Int(inp[k]))
            end
        end
        if inverts(instr)
            push!(operands, :ok)
            push!(body, :(($sym, ok) = $(Expr(:call, WINDOWED_OP_INV, operands...))))
        else
            push!(body, :($sym = $(Expr(:call, op_globalref(op), operands...))))
        end
    end
    return nothing
end

function promoted_slot_operand(
        tts_ref::GlobalRef, N::Int, seq::InstructionSequence, tape_sym::Vector{Symbol}, slot::Int,
    )::Expr
    if is_constant_slot(seq, slot)
        c = constant_at_slot(seq, slot)
        return :($tts_ref{$N, ComplexF64}($c))
    end
    ts = tape_sym[slot]
    return :($tts_ref{$N, ComplexF64}($ts))
end

function push_taylor_operand!(
        operands::Vector{Any}, promote_mask::UInt8, k::Int, tts_ref::GlobalRef, N::Int,
        seq::InstructionSequence, tape_sym::Vector{Symbol}, slot::Int,
    )::Nothing
    if !iszero(promote_mask & (0x01 << (k - 1)))
        push!(operands, promoted_slot_operand(tts_ref, N, seq, tape_sym, slot))
    else
        slot_operand!(operands, seq, tape_sym, slot)
    end
    return nothing
end

# Two affine (`TTS{2}`) factors multiplied together have degree 2, so when `N > 2` one
# factor is widened to `TTS{N}` to keep the `t^2` coefficient exact.
function taylor_mul_promotions(
        op::OpType.T, inp::NTuple{4, Int32}, slot_kind::Vector{UInt8}, N::Int,
    )::Tuple{UInt8, UInt8}
    k1 = slot_kind[inp[1]]
    if op == OpType.OP_MUL
        k2 = slot_kind[inp[2]]
        if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
            return 0x01, TAYLOR_SLOT_FULL
        end
        return 0x00, max(k1, k2)
    elseif op in (OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL)
        k2 = slot_kind[inp[2]]
        k3 = slot_kind[inp[3]]
        if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
            return 0x01, TAYLOR_SLOT_FULL
        end
        return 0x00, max(k1, k2, k3)
    elseif op in (OpType.OP_MULMULADD, OpType.OP_MULMULSUB)
        k2 = slot_kind[inp[2]]
        k3 = slot_kind[inp[3]]
        k4 = slot_kind[inp[4]]
        mask = 0x00
        if N > 2 && k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
            mask |= 0x01
            k1 = TAYLOR_SLOT_FULL
        end
        if N > 2 && k3 == TAYLOR_SLOT_AFFINE && k4 == TAYLOR_SLOT_AFFINE
            mask |= 0x04
            k3 = TAYLOR_SLOT_FULL
        end
        return mask, max(k1, k2, k3, k4)
    elseif op == OpType.OP_MUL3
        k2 = slot_kind[inp[2]]
        k3 = slot_kind[inp[3]]
        mask = 0x00
        if N > 2
            if k1 == TAYLOR_SLOT_AFFINE && k2 == TAYLOR_SLOT_AFFINE
                mask |= 0x01
                k1 = TAYLOR_SLOT_FULL
            elseif max(k1, k2) == TAYLOR_SLOT_AFFINE && k3 == TAYLOR_SLOT_AFFINE
                mask |= 0x04
                k3 = TAYLOR_SLOT_FULL
            end
        end
        return mask, max(k1, k2, k3)
    else # OpType.OP_MUL4
        k2 = slot_kind[inp[2]]
        k3 = slot_kind[inp[3]]
        k4 = slot_kind[inp[4]]
        mask = 0x00
        if N > 2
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
                k1 = TAYLOR_SLOT_FULL
            end
        end
        return mask, max(k1, k2, k3, k4)
    end
end

function emit_taylor_instruction_body!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        slot_kind::Vector{UInt8},
        seq::InstructionSequence,
        N::Int,
    )::Nothing
    tts_ref = taylor_series_globalref()
    operands = Any[]
    for instr in seq.instructions
        op = instruction_op(instr)
        op == OpType.OP_STOP && break
        inp = instruction_input(instr)
        out = Int(instruction_output(instr))
        a = arity(op)
        nref = 0
        nscalar = 0
        max_kind = TAYLOR_SLOT_SCALAR
        for k in 1:a
            should_use_index_not_reference(op, k) && continue
            nref += 1
            sk = slot_kind[inp[k]]
            sk == TAYLOR_SLOT_SCALAR && (nscalar += 1)
            sk > max_kind && (max_kind = sk)
        end
        sym = Symbol(:τ, out)
        tape_sym[out] = sym
        empty!(operands)
        if nscalar == nref
            for k in 1:a
                if should_use_index_not_reference(op, k)
                    push!(operands, Int(inp[k]))
                else
                    slot_operand!(operands, seq, tape_sym, Int(inp[k]))
                end
            end
            push!(body, :($sym = $(Expr(:call, op_globalref(op), operands...))))
            slot_kind[out] = TAYLOR_SLOT_SCALAR
        elseif op in (
                OpType.OP_IDENTITY, OpType.OP_NEG,
                OpType.OP_ADD, OpType.OP_SUB, OpType.OP_ADD3, OpType.OP_ADD4,
            )
            for k in 1:a
                slot_operand!(operands, seq, tape_sym, Int(inp[k]))
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            slot_kind[out] = max_kind
        elseif op in (
                OpType.OP_MUL, OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL,
                OpType.OP_MUL3, OpType.OP_MUL4, OpType.OP_MULMULADD, OpType.OP_MULMULSUB,
            )
            promote_mask, out_kind = taylor_mul_promotions(op, inp, slot_kind, N)
            for k in 1:a
                push_taylor_operand!(
                    operands, promote_mask, k, tts_ref, N, seq, tape_sym, Int(inp[k]),
                )
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            slot_kind[out] = out_kind
        else
            for k in 1:a
                s = Int(inp[k])
                if should_use_index_not_reference(op, k)
                    push!(operands, s)
                elseif slot_kind[s] != TAYLOR_SLOT_FULL
                    push!(operands, promoted_slot_operand(tts_ref, N, seq, tape_sym, s))
                else
                    push!(operands, tape_sym[s])
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            slot_kind[out] = TAYLOR_SLOT_FULL
        end
    end
    return nothing
end

function eval_store_stmt(
        lhs::Expr, seq::InstructionSequence, tape_sym::Vector{Symbol}, slot::Int,
    )::Expr
    if slot == 0
        z = zero(ComplexF64)
        return :($lhs = $z)
    elseif is_constant_slot(seq, slot)
        c = constant_at_slot(seq, slot)
        return :($lhs = $c)
    else
        sym = tape_sym[slot]
        return :($lhs = $sym)
    end
end

function emit_u_stores!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        seq::InstructionSequence,
    )::Nothing
    m = seq.output_dim
    if m <= 64
        u_slots = zeros(Int, m)
        for (i, k) in seq.u_assignments
            u_slots[i] = k
        end
        for i in 1:m
            push!(body, eval_store_stmt(:(u[$i]), seq, tape_sym, u_slots[i]))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u, zero(ComplexF64))))
        end
        for (i, k) in seq.u_assignments
            push!(body, eval_store_stmt(:(u[$i]), seq, tape_sym, k))
        end
    end
    return nothing
end

function taylor_store_stmt(
        lhs::Symbol, idx::Int, seq::InstructionSequence, tape_sym::Vector{Symbol},
        slot_kind::Vector{UInt8}, slot::Int, order::Int,
    )::Expr
    if slot == 0
        z = zero(ComplexF64)
        return :($lhs[$idx] = $z)
    end
    sk = slot_kind[slot]
    if sk == TAYLOR_SLOT_SCALAR
        if order == 0
            if is_constant_slot(seq, slot)
                c = constant_at_slot(seq, slot)
                return :($lhs[$idx] = $c)
            else
                sym = tape_sym[slot]
                return :($lhs[$idx] = $sym)
            end
        end
        z = zero(ComplexF64)
        return :($lhs[$idx] = $z)
    elseif sk == TAYLOR_SLOT_AFFINE && order >= 2
        z = zero(ComplexF64)
        return :($lhs[$idx] = $z)
    end
    sym = tape_sym[slot]
    k = order + 1
    return :($lhs[$idx] = $sym.val[$k])
end

function taylor_extract_output!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        slot_kind::Vector{UInt8},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    m = seq.output_dim
    if m <= 64
        u_slots = zeros(Int, m)
        for (i, k) in seq.u_assignments
            u_slots[i] = k
        end
        for i in 1:m
            push!(body, taylor_store_stmt(:u, i, seq, tape_sym, slot_kind, u_slots[i], K))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u, zero(ComplexF64))))
        end
        for (i, k) in seq.u_assignments
            push!(body, taylor_store_stmt(:u, i, seq, tape_sym, slot_kind, k, K))
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function taylor_extract_pair_output!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        slot_kind::Vector{UInt8},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    m = seq.output_dim
    if m <= 64
        u_slots = zeros(Int, m)
        for (i, k) in seq.u_assignments
            u_slots[i] = k
        end
        for i in 1:m
            s = u_slots[i]
            push!(body, taylor_store_stmt(:u_prev, i, seq, tape_sym, slot_kind, s, K - 1))
            push!(body, taylor_store_stmt(:u_curr, i, seq, tape_sym, slot_kind, s, K))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u_prev, zero(ComplexF64))))
            push!(body, :(fill!(u_curr, zero(ComplexF64))))
        end
        for (i, k) in seq.u_assignments
            push!(body, taylor_store_stmt(:u_prev, i, seq, tape_sym, slot_kind, k, K - 1))
            push!(body, taylor_store_stmt(:u_curr, i, seq, tape_sym, slot_kind, k, K))
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function instruction_sequence_to_taylor_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, slot_kind, preamble = build_taylor_tape_symbol_map(seq, TAYLOR_SLOT_SCALAR)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, slot_kind, seq, K + 1)
    taylor_extract_output!(body, tape_sym, slot_kind, seq, K)
    return :(
        (u, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, slot_kind, preamble = build_taylor_tape_symbol_map(seq, TAYLOR_SLOT_FULL)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, slot_kind, seq, K + 1)
    taylor_extract_output!(body, tape_sym, slot_kind, seq, K)
    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_affine_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, slot_kind, preamble = build_taylor_tape_symbol_map(seq, TAYLOR_SLOT_AFFINE)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, slot_kind, seq, K + 1)
    taylor_extract_output!(body, tape_sym, slot_kind, seq, K)
    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, slot_kind, preamble = build_taylor_tape_symbol_map(seq, TAYLOR_SLOT_SCALAR)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, slot_kind, seq, K + 1)
    taylor_extract_pair_output!(body, tape_sym, slot_kind, seq, K)
    return :(
        (u_prev, u_curr, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, slot_kind, preamble = build_taylor_tape_symbol_map(seq, TAYLOR_SLOT_FULL)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, slot_kind, seq, K + 1)
    taylor_extract_pair_output!(body, tape_sym, slot_kind, seq, K)
    return :(
        (u_prev, u_curr, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_eval_expr(seq::InstructionSequence)::Expr
    tape_sym, preamble = build_eval_tape_symbol_map(seq)
    body = copy(preamble)
    push!(body, :(ok = true))
    emit_eval_instruction_body!(body, tape_sym, seq)
    emit_u_stores!(body, tape_sym, seq)
    push!(body, :(return ok))
    return :(
        (u, x, p) -> @inbounds begin
            $(body...)
        end
    )
end

jac_linear_lhs(row::Int, col::Int)::Expr =
    col == 1 ? :(U[$row]) : :(U[$(Symbol(:_c, col)) + $row])

jac_col_row(a::JacobianAssignment)::Tuple{Int32, Int32} = (a.col, a.row)

function instruction_sequence_to_jac_expr(seq::InstructionSequence)::Expr
    tape_sym, preamble = build_eval_tape_symbol_map(seq)
    body = copy(preamble)
    push!(body, :(ok = true))
    emit_eval_instruction_body!(body, tape_sym, seq)

    m = seq.output_dim
    n = length(seq.variables_range)
    if m > 0 && n > 0
        if n >= 2 && (!isempty(seq.U_assignments) || m * n <= 256)
            push!(body, :(_stride = size(U, 1)))
            push!(body, :(_c2 = _stride))
            for col in 3:n
                push!(body, :($(Symbol(:_c, col)) = $(Symbol(:_c, col - 1)) + _stride))
            end
        end
        if m * n <= 256
            slot_grid = zeros(Int, m, n)
            for a in seq.U_assignments
                slot_grid[a.row, a.col] = Int(a.slot)
            end
            for col in 1:n, row in 1:m
                push!(
                    body,
                    eval_store_stmt(
                        jac_linear_lhs(row, col), seq, tape_sym, slot_grid[row, col],
                    ),
                )
            end
        else
            if !seq.all_U_assigned
                push!(body, :(fill!(U, zero(ComplexF64))))
            end
            sorted_U = sort(seq.U_assignments; by = jac_col_row)
            for a in sorted_U
                push!(
                    body,
                    eval_store_stmt(
                        jac_linear_lhs(Int(a.row), Int(a.col)), seq, tape_sym, Int(a.slot),
                    ),
                )
            end
        end
    end

    emit_u_stores!(body, tape_sym, seq)
    push!(body, :(return ok))
    return :(
        (u, U, x, p) -> @inbounds begin
            $(body...)
        end
    )
end
