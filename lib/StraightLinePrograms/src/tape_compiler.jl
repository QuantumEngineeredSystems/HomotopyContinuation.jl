# Tape layout: constants | params | variables | scratch | assignments

mutable struct TapeCompiler
    const instructions::Vector{Instruction}
    const constants::Vector{ComplexF64}
    const exact_constants::Vector{ExactConstant}
    const constants_map::Dict{ExactConstant, Int32}
    const var_slots::Vector{Int32}
    const param_slots::Vector{Int32}
    const cse_defs::Dict{Int32, Int32}
    const cse_slots::Dict{Int32, Int32}
    const value_numbers::Dict{Tuple{OpType.T, Int32, Int32, Int32, Int32}, Int32}
    next_slot::Int32
    one_slot::Int32
    minus_one_slot::Int32
    two_slot::Int32
end

const SLOT_NONE = Int32(0)

function TapeCompiler(nvars::Int, nparams::Int)
    return TapeCompiler(
        Instruction[],
        ComplexF64[],
        ExactConstant[],
        Dict{ExactConstant, Int32}(),
        Vector{Int32}(undef, nvars),
        Vector{Int32}(undef, nparams),
        Dict{Int32, Int32}(),
        Dict{Int32, Int32}(),
        Dict{Tuple{OpType.T, Int32, Int32, Int32, Int32}, Int32}(),
        Int32(0),
        SLOT_NONE,
        SLOT_NONE,
        SLOT_NONE,
    )
end

# Constant slots are 1-based relative to the constants block.
function get_constant_slot!(c::TapeCompiler, val::ExactConstant)::Int32
    slot = get(c.constants_map, val, SLOT_NONE)
    slot != SLOT_NONE && return slot
    rounded = to_complex_f64(val)
    isfinite(rounded) || throw(
        ArgumentError("a constant must be finite in ComplexF64, got $val"),
    )
    push!(c.constants, rounded)
    push!(c.exact_constants, val)
    slot = Int32(length(c.constants))
    c.constants_map[val] = slot
    if isone(val)
        c.one_slot = slot
    elseif is_minus_one(val)
        c.minus_one_slot = slot
    elseif is_two(val)
        c.two_slot = slot
    end
    return slot
end
get_constant_slot!(c::TapeCompiler, val::Integer)::Int32 =
    get_constant_slot!(c, exact_constant(val))

# Every operation is pure and every slot is written once, so an instruction that repeats
# an earlier one reuses its slot. This shares the inverse of a base among all its powers.
function emit!(c::TapeCompiler, op::OpType.T, a1::Int32, a2::Int32 = a1, a3::Int32 = a2, a4::Int32 = a3)::Int32
    key = (op, a1, a2, a3, a4)
    slot = get(c.value_numbers, key, SLOT_NONE)
    slot != SLOT_NONE && return slot
    c.next_slot -= Int32(1)
    push!(c.instructions, make_instruction((a1, a2, a3, a4), op, c.next_slot))
    c.value_numbers[key] = c.next_slot
    return c.next_slot
end

is_one_slot(c::TapeCompiler, s::Int32)::Bool =
    c.one_slot != SLOT_NONE && s == c.one_slot
is_minus_one_slot(c::TapeCompiler, s::Int32)::Bool =
    c.minus_one_slot != SLOT_NONE && s == c.minus_one_slot
is_two_slot(c::TapeCompiler, s::Int32)::Bool =
    c.two_slot != SLOT_NONE && s == c.two_slot

tape_add!(c::TapeCompiler, a::Int32, b::Int32)::Int32 = emit!(c, OpType.OP_ADD, a, b)
tape_neg!(c::TapeCompiler, a::Int32)::Int32 = emit!(c, OpType.OP_NEG, a)
tape_sub!(c::TapeCompiler, a::Int32, b::Int32)::Int32 = emit!(c, OpType.OP_SUB, a, b)

function tape_mul!(c::TapeCompiler, a::Int32, b::Int32)::Int32
    is_one_slot(c, a) && return b
    is_one_slot(c, b) && return a
    is_minus_one_slot(c, a) && return emit!(c, OpType.OP_NEG, b)
    is_minus_one_slot(c, b) && return emit!(c, OpType.OP_NEG, a)
    is_two_slot(c, a) && return emit!(c, OpType.OP_ADD, b, b)
    return emit!(c, OpType.OP_MUL, a, b)
end

function tape_muladd!(c::TapeCompiler, a::Int32, b::Int32, d::Int32)::Int32
    is_one_slot(c, a) && return tape_add!(c, b, d)
    is_one_slot(c, b) && return tape_add!(c, a, d)
    return emit!(c, OpType.OP_MULADD, a, b, d)
end

# A negative power is a positive power of the inverse, so that every power of one base,
# and every quotient by it, shares a single division.
function tape_pow!(c::TapeCompiler, a::Int32, k::Int)::Int32
    k < 0 && return tape_pow!(c, emit!(c, OpType.OP_INV, a), -k)
    if k == 0
        return get_constant_slot!(c, 1)
    elseif k == 1
        return a
    elseif k == 2
        return emit!(c, OpType.OP_SQR, a)
    elseif k == 3
        return emit!(c, OpType.OP_CB, a)
    else
        # OP_POW_INT: second arg is the integer exponent stored directly
        return emit!(c, OpType.OP_POW_INT, a, Int32(k))
    end
end

function compile_tmp!(c::TapeCompiler, g::SGraph, id::Int)::Int32
    key = Int32(id)
    cached = get(c.cse_slots, key, SLOT_NONE)
    cached != SLOT_NONE && return cached
    slot = compile_node!(c, g, c.cse_defs[key])
    c.cse_slots[key] = slot
    return slot
end

function compile_funcsym!(
        c::TapeCompiler, g::SGraph, kind::SFuncKind.T, args::Vector{Int32},
    )::Int32
    kind == SFuncKind.SFUNC_ADD && return compile_sum!(c, g, args)
    return compile_mul!(c, g, args)
end

function compile_node!(c::TapeCompiler, g::SGraph, expr::Int32)::Int32
    k = node_kind(g, expr)
    k == SKind.S_CONST && return get_constant_slot!(c, node_exact(g, expr))
    k == SKind.S_VAR && return c.var_slots[node_int(g, expr)]
    k == SKind.S_PARAM && return c.param_slots[node_int(g, expr)]
    k == SKind.S_TMP && return compile_tmp!(c, g, node_int(g, expr))
    k == SKind.S_POW &&
        return tape_pow!(c, compile_node!(c, g, node_arg(g, expr, 1)), node_int(g, expr))
    k == SKind.S_RPOW && return emit!(
        c, OpType.OP_POW, compile_node!(c, g, node_arg(g, expr, 1)),
        get_constant_slot!(c, node_exact(g, expr)),
    )
    k == SKind.S_MUL && return compile_mul!(c, g, get_args(g, expr))
    k == SKind.S_ADD && return compile_sum!(c, g, get_args(g, expr))
    k == SKind.S_NEG && return tape_neg!(c, compile_node!(c, g, node_arg(g, expr, 1)))
    k == SKind.S_UNARY && return emit!(
        c, unary_op_type(node_unary_kind(g, expr)), compile_node!(c, g, node_arg(g, expr, 1)),
    )
    return compile_funcsym!(c, g, node_func_kind(g, expr), get_args(g, expr))
end

function split_off_minus_one(g::SGraph, args::Vector{Int32})::Tuple{Int, Vector{Int32}}
    if !isempty(args) && is_kind(g, args[1], SKind.S_CONST) &&
            is_minus_one(node_exact(g, args[1]))
        return -1, args[2:end]
    end
    return 1, args
end


function tree_reduce!(c::TapeCompiler, parts::Vector{Int32}, op4::OpType.T, op3::OpType.T, op2::F)::Int32 where {F}
    while length(parts) > 1
        if length(parts) >= 4
            a = pop!(parts); b = pop!(parts); d = pop!(parts); e = pop!(parts)
            push!(parts, emit!(c, op4, a, b, d, e))
        elseif length(parts) == 3
            a = pop!(parts); b = pop!(parts); d = pop!(parts)
            push!(parts, emit!(c, op3, a, b, d))
        else
            a = pop!(parts); b = pop!(parts)
            push!(parts, op2(c, a, b))
        end
    end
    return parts[1]
end

function compile_prod_parts!(c::TapeCompiler, exs::Vector{Int32})::Int32
    isempty(exs) && return SLOT_NONE
    return tree_reduce!(c, reverse(exs), OpType.OP_MUL4, OpType.OP_MUL3, tape_mul!)
end

function compile_mul!(c::TapeCompiler, g::SGraph, args::Vector{Int32})::Int32
    (m, args2) = split_off_minus_one(g, args)
    isempty(args2) && return get_constant_slot!(c, m)
    factors = Int32[compile_node!(c, g, arg) for arg in args2]
    prod = compile_prod_parts!(c, factors)
    return m == -1 ? tape_neg!(c, prod) : prod
end

function split_into_positives_negatives(g::SGraph, args::Vector{Int32})
    positives = Int32[]
    negatives = Int32[]
    for arg in args
        sign, val = if is_kind(g, arg, SKind.S_MUL)
            s, values = split_off_minus_one(g, get_args(g, arg))
            (s, length(values) == 1 ? values[1] : smul!(g, values))
        else
            (1, arg)
        end
        if sign == -1
            push!(negatives, val)
        else
            push!(positives, val)
        end
    end
    return positives, negatives
end

function compile_reduce_to_at_most_two!(
        c::TapeCompiler, g::SGraph, expr::Int32,
    )::Tuple{Int32, Int32}
    if is_kind(g, expr, SKind.S_MUL)
        args = get_args(g, expr)
        if length(args) == 2
            return (compile_node!(c, g, args[1]), compile_node!(c, g, args[2]))
        elseif length(args) == 1
            return (compile_node!(c, g, args[1]), SLOT_NONE)
        elseif length(args) > 2
            prefix = smul!(g, args[1:(end - 1)])
            v2 = compile_node!(c, g, prefix)
            return (compile_node!(c, g, args[end]), v2)
        end
    end
    return (compile_node!(c, g, expr), SLOT_NONE)
end

function compile_sum_products!(
        c::TapeCompiler, tuples::Vector{Tuple{Int32, Int32}},
    )::Int32
    isempty(tuples) && return SLOT_NONE

    singles = Int32[]
    pairs = Tuple{Int32, Int32}[]
    for tuple in tuples
        if tuple[2] == SLOT_NONE
            push!(singles, first(tuple))
        else
            push!(pairs, tuple)
        end
    end
    n = length(pairs)

    for k in 1:2:(n - 1)
        (a, b) = pairs[k]
        (d, e) = pairs[k + 1]
        push!(singles, emit!(c, OpType.OP_MULMULADD, a, b, d, e))
    end

    if isodd(n)
        if isempty(singles)
            return tape_mul!(c, pairs[n][1], pairs[n][2])
        end
        (a, b) = pairs[n]
        d = pop!(singles)
        push!(singles, tape_muladd!(c, a, b, d))
    end

    isempty(singles) && return SLOT_NONE
    return tree_reduce!(c, singles, OpType.OP_ADD4, OpType.OP_ADD3, tape_add!)
end

function sum_slots!(c::TapeCompiler, slots::Vector{Int32})::Int32
    isempty(slots) && return SLOT_NONE
    return tree_reduce!(c, slots, OpType.OP_ADD4, OpType.OP_ADD3, tape_add!)
end

function compile_sum!(c::TapeCompiler, g::SGraph, args::Vector{Int32})::Int32
    pos, neg = split_into_positives_negatives(g, args)
    pos_reduced = Vector{Tuple{Int32, Int32}}(undef, length(pos))
    for i in eachindex(pos)
        pos_reduced[i] = compile_reduce_to_at_most_two!(c, g, pos[i])
    end
    neg_reduced = Vector{Tuple{Int32, Int32}}(undef, length(neg))
    for i in eachindex(neg)
        neg_reduced[i] = compile_reduce_to_at_most_two!(c, g, neg[i])
    end

    if length(pos_reduced) == 1 && length(neg_reduced) == 1
        (a, b) = pos_reduced[1]
        (d, e) = neg_reduced[1]
        if b != SLOT_NONE && e != SLOT_NONE
            return emit!(c, OpType.OP_MULMULSUB, a, b, d, e)
        elseif b != SLOT_NONE
            return emit!(c, OpType.OP_MULSUB, a, b, d)
        elseif e != SLOT_NONE
            return emit!(c, OpType.OP_SUBMUL, d, e, a)
        else
            return emit!(c, OpType.OP_SUB, a, d)
        end
    end

    if length(neg_reduced) == 1
        a = compile_sum_products!(c, pos_reduced)
        (d, e) = neg_reduced[1]
        if e != SLOT_NONE
            return emit!(c, OpType.OP_SUBMUL, d, e, a)
        else
            return emit!(c, OpType.OP_SUB, a, d)
        end
    end

    if length(pos_reduced) == 1
        neg_sum = compile_sum_products!(c, neg_reduced)
        (a, b) = pos_reduced[1]
        if b != SLOT_NONE
            return emit!(c, OpType.OP_MULSUB, a, b, neg_sum)
        else
            return emit!(c, OpType.OP_SUB, a, neg_sum)
        end
    end

    pos_pairs = Tuple{Int32, Int32}[]
    neg_pairs = Tuple{Int32, Int32}[]
    pos_singles = Tuple{Int32, Int32}[]
    neg_singles = Tuple{Int32, Int32}[]
    for tuple in pos_reduced
        if tuple[2] == SLOT_NONE
            push!(pos_singles, (tuple[1], SLOT_NONE))
        else
            push!(pos_pairs, tuple)
        end
    end
    for tuple in neg_reduced
        if tuple[2] == SLOT_NONE
            push!(neg_singles, (tuple[1], SLOT_NONE))
        else
            push!(neg_pairs, tuple)
        end
    end
    n_fused = min(length(pos_pairs), length(neg_pairs))

    fused = Int32[]
    for i in 1:n_fused
        push!(fused, emit!(c, OpType.OP_MULMULSUB, pos_pairs[i]..., neg_pairs[i]...))
    end

    leftover_pos = Tuple{Int32, Int32}[]
    leftover_neg = Tuple{Int32, Int32}[]
    for i in (n_fused + 1):length(pos_pairs)
        push!(leftover_pos, pos_pairs[i])
    end
    append!(leftover_pos, pos_singles)
    for i in (n_fused + 1):length(neg_pairs)
        push!(leftover_neg, neg_pairs[i])
    end
    append!(leftover_neg, neg_singles)

    if !isempty(leftover_pos)
        s = compile_sum_products!(c, leftover_pos)
        s != SLOT_NONE && push!(fused, s)
    end
    pos_total = sum_slots!(c, fused)

    neg_total = isempty(leftover_neg) ? SLOT_NONE : compile_sum_products!(c, leftover_neg)

    if pos_total == SLOT_NONE
        return neg_total == SLOT_NONE ? SLOT_NONE : tape_neg!(c, neg_total)
    elseif neg_total == SLOT_NONE
        return pos_total
    else
        return tape_sub!(c, pos_total, neg_total)
    end
end

scratch_slot_base(nvars::Int, nparams::Int) = Int32(-(nparams + nvars))

function initialize_placeholder_slots!(
        compiler::TapeCompiler,
        nvars::Int,
        nparams::Int,
    )::Nothing
    for i in 1:nparams
        compiler.param_slots[i] = Int32(-i)
    end
    for i in 1:nvars
        compiler.var_slots[i] = Int32(-(nparams + i))
    end
    compiler.next_slot = scratch_slot_base(nvars, nparams)
    return nothing
end

struct SlotRemap
    data::Vector{Int32}
    offset::Int
end

@inline slot_index(r::SlotRemap, raw::Int32)::Int = Int(raw) + r.offset
@inline Base.setindex!(r::SlotRemap, val::Int32, raw::Int32) =
    (@inbounds r.data[slot_index(r, raw)] = val)
@inline function remap_get(r::SlotRemap, raw::Int32)::Int32
    idx = slot_index(r, raw)
    (1 <= idx <= length(r.data)) || return raw
    v = @inbounds r.data[idx]
    return v == Int32(0) ? raw : v
end

@inline function remap_instruction(instr::Instruction, remap::SlotRemap)::Instruction
    op = instruction_op(instr)
    input = instruction_input(instr)
    a = arity(op)
    new_input = ntuple(Val(4)) do k
        (k > a || should_use_index_not_reference(op, k)) && return input[k]
        return remap_get(remap, input[k])
    end
    output = instruction_output(instr)
    return Instruction(new_input, op, remap_get(remap, output))
end

function build_slot_remap(nconstants::Int, nparams::Int, nvars::Int, nscratch::Int)
    input_block_size = nconstants + nparams + nvars
    scratch_base = scratch_slot_base(nvars, nparams)
    min_raw = Int(scratch_base) - nscratch
    offset = 1 - min_raw
    remap = SlotRemap(zeros(Int32, nconstants + offset), offset)

    for k in 1:nconstants
        remap[Int32(k)] = Int32(k)
    end
    for i in 1:nparams
        remap[Int32(-i)] = Int32(nconstants + i)
    end
    vars_start = nconstants + nparams + 1
    for i in 1:nvars
        remap[Int32(-(nparams + i))] = Int32(vars_start + i - 1)
    end
    for k in 1:nscratch
        remap[scratch_base - Int32(k)] = Int32(input_block_size + k)
    end

    return (
        remap = remap,
        constants_range = 1:nconstants,
        parameters_range = (nconstants + 1):(nconstants + nparams),
        variables_range = vars_start:(vars_start + nvars - 1),
        input_block_size = input_block_size,
    )
end

function plan_assignment_slots!(
        remap::SlotRemap,
        result_slots::Vector{Int32},
        instructions::Vector{Instruction},
        input_block_size::Int,
        nscratch::Int,
    )
    len = length(remap.data)
    is_scratch_output = falses(len)
    @inbounds for instr in instructions
        is_scratch_output[slot_index(remap, instruction_output(instr))] = true
    end
    direct_assignments = Tuple{Int, Int32}[]
    scratch_assignment_indices = Int[]

    @inbounds for (k, raw_slot) in enumerate(result_slots)
        if is_scratch_output[slot_index(remap, raw_slot)]
            push!(scratch_assignment_indices, k)
        else
            push!(direct_assignments, (k, remap_get(remap, raw_slot)))
        end
    end

    assignments_start = input_block_size + nscratch + 1
    scratch_assignments_range =
        assignments_start:(assignments_start + length(scratch_assignment_indices) - 1)
    identity_instructions = Instruction[]
    claimed_slots = zeros(Int32, len)

    @inbounds for (scratch_assign_k, output_k) in enumerate(scratch_assignment_indices)
        raw_slot = result_slots[output_k]
        ridx = slot_index(remap, raw_slot)
        seen = claimed_slots[ridx]
        claimed_slots[ridx] = seen + Int32(1)
        target_slot = Int32(assignments_start + scratch_assign_k - 1)

        if seen == Int32(0)
            remap[raw_slot] = target_slot
        else
            src = remap_get(remap, raw_slot)
            push!(
                identity_instructions,
                make_instruction((src, src, src, src), OpType.OP_IDENTITY, target_slot),
            )
        end
    end

    return (
        direct_assignments = direct_assignments,
        scratch_assignment_indices = scratch_assignment_indices,
        scratch_assignments_range = scratch_assignments_range,
        identity_instructions = identity_instructions,
        nassignments = length(result_slots),
    )
end

function remap_instructions(
        instructions::Vector{Instruction},
        remap::SlotRemap,
        identity_instructions::Vector{Instruction},
    )::Vector{Instruction}
    remapped = Vector{Instruction}(undef, length(instructions))
    @inbounds for i in eachindex(instructions)
        remapped[i] = remap_instruction(instructions[i], remap)
    end
    append!(remapped, identity_instructions)
    return remapped
end

function build_assignments(
        nassignments::Int,
        updated_scratch_range,
        scratch_assignment_indices::Vector{Int},
        direct_assignments::Vector{Tuple{Int, Int32}},
    )::Vector{Tuple{Int, Int}}
    updated_assignments = Vector{Tuple{Int, Int}}(undef, nassignments)

    for (j, tape_idx) in enumerate(updated_scratch_range)
        output_k = scratch_assignment_indices[j]
        updated_assignments[output_k] = (output_k, Int(tape_idx))
    end

    for (output_k, tape_slot) in direct_assignments
        updated_assignments[output_k] = (output_k, Int(tape_slot))
    end

    return updated_assignments
end

@enumx InstructionOrder::Int8 begin
    OPTIMIZED
    AS_COMPILED
end

function finalize_compiler(
        compiler::TapeCompiler,
        result_slots::Vector{Int32},
        nvars::Int,
        nparams::Int,
        output_dim::Int,
        order::InstructionOrder.T = InstructionOrder.OPTIMIZED,
    )::InstructionSequence
    nconstants = length(compiler.constants)
    nscratch = Int(scratch_slot_base(nvars, nparams) - compiler.next_slot)
    layout = build_slot_remap(nconstants, nparams, nvars, nscratch)
    remap = layout.remap
    assignment_plan = plan_assignment_slots!(
        remap, result_slots, compiler.instructions, layout.input_block_size, nscratch,
    )
    core_instructions = remap_instructions(
        compiler.instructions,
        remap,
        assignment_plan.identity_instructions,
    )

    instructions_opt = if order == InstructionOrder.OPTIMIZED
        schedule_instructions(core_instructions)
    else
        core_instructions
    end
    instructions_final, space_needed, updated_scratch_range, updated_direct =
        reduce_space(
        instructions_opt,
        layout.input_block_size,
        assignment_plan.scratch_assignments_range,
        assignment_plan.direct_assignments,
    )

    updated_assignments = build_assignments(
        assignment_plan.nassignments,
        updated_scratch_range,
        assignment_plan.scratch_assignment_indices,
        updated_direct,
    )

    n = Int32(space_needed)
    push!(instructions_final, make_instruction((n, n, n, n), OpType.OP_STOP, n))

    u_assignments = Tuple{Int, Int}[]
    U_assignments = JacobianAssignment[]
    for (i, k) in updated_assignments
        if i <= output_dim
            push!(u_assignments, (i, k))
        else
            j = i - output_dim
            row = Int32(((j - 1) % output_dim) + 1)
            col = Int32(((j - 1) ÷ output_dim) + 1)
            push!(U_assignments, JacobianAssignment(Int32(j), row, col, Int32(k)))
        end
    end

    return InstructionSequence(
        instructions_final,
        copy(compiler.constants),
        BigExactConstant[to_big_exact(v) for v in compiler.exact_constants],
        layout.constants_range,
        layout.parameters_range,
        layout.variables_range,
        output_dim,
        space_needed,
        u_assignments,
        U_assignments,
        length(u_assignments) == output_dim,
        length(U_assignments) == output_dim * nvars,
    )
end

function compile_to_instructions(
        g::SGraph,
        replacements::Vector{Pair{Int32, Int32}},
        reduced_exprs::Vector{Int32},
        nvars::Int,
        nparams::Int,
        output_dim::Int,
    )::InstructionSequence
    compiler = TapeCompiler(nvars, nparams)

    for (tmp, definition) in replacements
        is_kind(g, tmp, SKind.S_TMP) || error("CSE replacement key is not an `STmp`")
        compiler.cse_defs[Int32(node_int(g, tmp))] = definition
    end

    # Until the final remap, constant slots are 1-based block indices, var/param slots
    # negative placeholders and scratch a disjoint negative range below them.

    initialize_placeholder_slots!(compiler, nvars, nparams)

    result_slots = Vector{Int32}(undef, length(reduced_exprs))
    for i in eachindex(reduced_exprs)
        result_slots[i] = compile_node!(compiler, g, reduced_exprs[i])
    end
    return finalize_compiler(compiler, result_slots, nvars, nparams, output_dim)
end
