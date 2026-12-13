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

function build_taylor_tape_symbol_map(
        seq::InstructionSequence, param_is_series::Bool,
    )::Tuple{Vector{Symbol}, BitVector, Vector{Expr}}
    nslots = max_sequence_slot(seq)
    used = used_input_slots(seq, nslots)
    tape_sym = fill(:_, nslots)
    is_scalar = falses(nslots)
    preamble = Expr[]
    for k in seq.constants_range
        is_scalar[k] = true
    end
    for (i, k) in enumerate(seq.variables_range)
        used[k] || continue
        sym = Symbol(:_x, i)
        tape_sym[k] = sym
        push!(preamble, :($sym = tx[$i]))
    end
    for (i, k) in enumerate(seq.parameters_range)
        used[k] || continue
        sym = Symbol(:_p, i)
        tape_sym[k] = sym
        if param_is_series
            push!(preamble, :($sym = tp[$i]))
        else
            push!(preamble, :($sym = p[$i]))
            is_scalar[k] = true
        end
    end
    return tape_sym, is_scalar, preamble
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

function supports_mixed_scalar_taylor(op::OpType.T, nscalar::Int)::Bool
    nscalar >= 1 || return false
    return op in (
        OpType.OP_ADD, OpType.OP_SUB, OpType.OP_MUL,
        OpType.OP_MULADD, OpType.OP_MULSUB, OpType.OP_SUBMUL,
        OpType.OP_ADD3, OpType.OP_ADD4, OpType.OP_MUL3, OpType.OP_MUL4,
        OpType.OP_MULMULADD, OpType.OP_MULMULSUB,
    )
end

function emit_taylor_instruction_body!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        is_scalar::BitVector,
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
        for k in 1:a
            should_use_index_not_reference(op, k) && continue
            nref += 1
            is_scalar[inp[k]] && (nscalar += 1)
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
            is_scalar[out] = true
        elseif nscalar == 0 || supports_mixed_scalar_taylor(op, nscalar)
            for k in 1:a
                if should_use_index_not_reference(op, k)
                    push!(operands, Int(inp[k]))
                else
                    slot_operand!(operands, seq, tape_sym, Int(inp[k]))
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            is_scalar[out] = false
        else
            for k in 1:a
                s = Int(inp[k])
                if should_use_index_not_reference(op, k)
                    push!(operands, s)
                elseif is_scalar[s]
                    if is_constant_slot(seq, s)
                        c = constant_at_slot(seq, s)
                        push!(operands, :($tts_ref{$N, ComplexF64}($c)))
                    else
                        ts = tape_sym[s]
                        push!(operands, :($tts_ref{$N, ComplexF64}($ts)))
                    end
                else
                    push!(operands, tape_sym[s])
                end
            end
            push!(body, :($sym = $(Expr(:call, taylor_op_globalref(op), operands...))))
            is_scalar[out] = false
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
        is_scalar::BitVector, slot::Int, order::Int,
    )::Expr
    if slot == 0 || is_scalar[slot]
        if order == 0 && slot != 0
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
    end
    sym = tape_sym[slot]
    k = order + 1
    return :($lhs[$idx] = $sym.val[$k])
end

function taylor_extract_output!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        is_scalar::BitVector,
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
            push!(body, taylor_store_stmt(:u, i, seq, tape_sym, is_scalar, u_slots[i], K))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u, zero(ComplexF64))))
        end
        for (i, k) in seq.u_assignments
            push!(body, taylor_store_stmt(:u, i, seq, tape_sym, is_scalar, k, K))
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function taylor_extract_pair_output!(
        body::Vector{Expr},
        tape_sym::Vector{Symbol},
        is_scalar::BitVector,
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
            push!(body, taylor_store_stmt(:u_prev, i, seq, tape_sym, is_scalar, s, K - 1))
            push!(body, taylor_store_stmt(:u_curr, i, seq, tape_sym, is_scalar, s, K))
        end
    else
        if !seq.all_u_assigned
            push!(body, :(fill!(u_prev, zero(ComplexF64))))
            push!(body, :(fill!(u_curr, zero(ComplexF64))))
        end
        for (i, k) in seq.u_assignments
            push!(body, taylor_store_stmt(:u_prev, i, seq, tape_sym, is_scalar, k, K - 1))
            push!(body, taylor_store_stmt(:u_curr, i, seq, tape_sym, is_scalar, k, K))
        end
    end
    push!(body, :(return nothing))
    return nothing
end

function instruction_sequence_to_taylor_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, is_scalar, preamble = build_taylor_tape_symbol_map(seq, false)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, is_scalar, seq, K + 1)
    taylor_extract_output!(body, tape_sym, is_scalar, seq, K)
    return :(
        (u, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, is_scalar, preamble = build_taylor_tape_symbol_map(seq, true)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, is_scalar, seq, K + 1)
    taylor_extract_output!(body, tape_sym, is_scalar, seq, K)
    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, is_scalar, preamble = build_taylor_tape_symbol_map(seq, false)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, is_scalar, seq, K + 1)
    taylor_extract_pair_output!(body, tape_sym, is_scalar, seq, K)
    return :(
        (u_prev, u_curr, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_pair_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, is_scalar, preamble = build_taylor_tape_symbol_map(seq, true)
    body = copy(preamble)
    emit_taylor_instruction_body!(body, tape_sym, is_scalar, seq, K + 1)
    taylor_extract_pair_output!(body, tape_sym, is_scalar, seq, K)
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
