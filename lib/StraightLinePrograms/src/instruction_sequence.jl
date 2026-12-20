struct Instruction
    input::NTuple{4, Int32}
    op::OpType.T
    output::Int32
end

@inline instruction_op(instr::Instruction) = instr.op
@inline instruction_input(instr::Instruction) = instr.input
@inline instruction_output(instr::Instruction) = instr.output

@inline function make_instruction(
        input::NTuple{4, <:Integer}, op::OpType.T, output::Integer,
    )::Instruction
    return Instruction(
        ntuple(Val(4)) do k
            Int32(input[k])
        end,
        op,
        Int32(output),
    )
end

"""
    JacobianAssignment

Mapping from a tape slot (`slot`) to a Jacobian entry (`row`, `col`) in an
[`InstructionSequence`](@ref).
"""
struct JacobianAssignment
    linear::Int32
    row::Int32
    col::Int32
    slot::Int32
end

# Generated straight-line code beyond ~2048 instructions spills out of L1I cache and
# incurs multi-second LLVM compile times while running no faster than the RLE interpreter.
const CODEGEN_MAX_INSTRUCTIONS = 2048

"""
    InstructionSequence

A straight-line program: the instructions that compute a system's value, or its
value and Jacobian, from its variables and parameters. Get one from
[`instruction_sequences`](@ref) and run it with an [`Interpreter`](@ref). Shown as
`text/plain`, it lists one instruction per line, `#k` naming tape slot `k`.
"""
struct InstructionSequence
    instructions::Vector{Instruction}
    # The exact values beside their `ComplexF64` roundings: stored inline without `BigInt`
    # allocations until [`constant_exact`](@ref) converts an entry for an enclosure type.
    constants::Vector{ComplexF64}
    exact_constants::Vector{ExactConstant}
    constants_range::UnitRange{Int}
    parameters_range::UnitRange{Int}
    variables_range::UnitRange{Int}
    output_dim::Int
    tape_space_needed::Int
    u_assignments::Vector{Tuple{Int, Int}}
    U_assignments::Vector{JacobianAssignment}
    all_u_assigned::Bool
    all_U_assigned::Bool
end

Base.length(seq::InstructionSequence) = length(seq.instructions)
Base.iterate(seq::InstructionSequence) = iterate(seq.instructions)
Base.iterate(seq::InstructionSequence, state) = iterate(seq.instructions, state)

"""
    constant_exact(seq::InstructionSequence, i::Int) -> Complex{Rational{BigInt}}

Return the exact value of the `i`-th constant of `seq` as a `Complex{Rational{BigInt}}`.
"""
constant_exact(seq::InstructionSequence, i::Int)::BigExactConstant =
    to_big_exact(seq.exact_constants[i])

function Base.show(io::IO, ::MIME"text/plain", seq::InstructionSequence)
    print(io, "Straight-line program (", length(seq), " instructions):")
    for instr in seq.instructions
        op = instruction_op(instr)
        op == OpType.OP_STOP && continue
        args = String[]
        for k in 1:arity(op)
            v = instruction_input(instr)[k]
            push!(args, should_use_index_not_reference(op, k) ? string(v) : string("#", v))
        end
        print(io, "\n  #", instruction_output(instr), " = ", op_call(op), "(", join(args, ", "), ")")
    end
    return
end

function max_instruction_slot(instructions::Vector{Instruction}, floor_slot::Int = 0)::Int
    m = Int32(floor_slot)
    @inbounds for instr in instructions
        op = instruction_op(instr)
        op == OpType.OP_STOP && break
        out = instruction_output(instr)
        out > m && (m = out)
        inp = instruction_input(instr)
        a = arity(op)
        for k in 1:a
            should_use_index_not_reference(op, k) && continue
            v = inp[k]
            v > m && (m = v)
        end
    end
    return Int(m)
end

@inline function remap_instruction(
        instr::Instruction, remap::Vector{Int32},
    )::Instruction
    op = instruction_op(instr)
    input = instruction_input(instr)
    a = arity(op)
    new_input = ntuple(Val(4)) do k
        (k > a || should_use_index_not_reference(op, k)) && return input[k]
        m = @inbounds remap[input[k]]
        return m == Int32(0) ? input[k] : m
    end
    output = instruction_output(instr)
    m_out = @inbounds remap[output]
    new_output = m_out == Int32(0) ? output : m_out
    return Instruction(new_input, op, new_output)
end

# Register-capped Goodman-Hsu scheduler: groups ready instructions by opcode into runs
# while the number of live scratch values stays below `LIVE_REGISTER_CAP` (256 slots =
# 4 KiB of ComplexF64 or 16 KiB of Taylor4, well inside L1D cache), and switches to
# register-freeing instructions once the cap is reached.
const LIVE_REGISTER_CAP = 256

function heap_push!(h::Vector{Int}, x::Int)::Nothing
    push!(h, x)
    i = length(h)
    @inbounds while i > 1 && h[i >> 1] > h[i]
        h[i], h[i >> 1] = h[i >> 1], h[i]
        i >>= 1
    end
    return nothing
end

function heap_pop!(h::Vector{Int})::Int
    return @inbounds begin
        x = h[1]
        h[1] = h[end]
        pop!(h)
        i = 1
        len = length(h)
        while true
            l = 2i
            m = i
            l <= len && h[l] < h[m] && (m = l)
            l + 1 <= len && h[l + 1] < h[m] && (m = l + 1)
            m == i && return x
            h[i], h[m] = h[m], h[i]
            i = m
        end
    end
end

@inline function schedule_push_delta!(
        u::Int,
        in_len::Vector{Int8},
        has_out::Vector{Int8},
        kills::Vector{Int8},
        op_idx_of::Vector{Int8},
        delta_any::Vector{Vector{Int}},
        delta_by_op::Matrix{Vector{Int}},
    )::Nothing
    @inbounds begin
        in_len[u] > Int8(0) || return nothing
        d = Int(has_out[u]) - Int(kills[u])
        if d <= 0
            b = d + 5
            heap_push!(delta_any[b], u)
            heap_push!(delta_by_op[b, Int(op_idx_of[u])], u)
        end
    end
    return nothing
end

@inline function schedule_release!(
        u::Int,
        in_len::Vector{Int8},
        has_out::Vector{Int8},
        kills::Vector{Int8},
        op_idx_of::Vector{Int8},
        is_ready::BitVector,
        ready::Vector{Vector{Int}},
        any_ready::Vector{Int},
        delta_any::Vector{Vector{Int}},
        delta_by_op::Matrix{Vector{Int}},
    )::Nothing
    @inbounds begin
        is_ready[u] = true
        heap_push!(ready[Int(op_idx_of[u])], u)
        heap_push!(any_ready, u)
    end
    schedule_push_delta!(u, in_len, has_out, kills, op_idx_of, delta_any, delta_by_op)
    return nothing
end

@inline function schedule_settle!(h::Vector{Int}, emitted::BitVector)::Vector{Int}
    while !isempty(h) && @inbounds emitted[h[1]]
        heap_pop!(h)
    end
    return h
end

function schedule_instructions(instructions::Vector{Instruction})::Vector{Instruction}
    n = length(instructions)
    n <= 1 && return instructions

    max_slot = max_instruction_slot(instructions)
    producer = zeros(Int32, max_slot)
    @inbounds for (t, instr) in enumerate(instructions)
        producer[instruction_output(instr)] = Int32(t)
    end

    pending = zeros(Int32, n)
    remaining_uses = zeros(Int32, n)
    # XOR of all unemitted consumers of producer p; yields the sole remaining consumer
    # in O(1) once remaining_uses[p] drops to 1.
    unemitted_xor = zeros(Int32, n)
    in_prods = Vector{NTuple{4, Int32}}(undef, n)
    in_len = zeros(Int8, n)
    @inbounds for (t, instr) in enumerate(instructions)
        op = instruction_op(instr)
        inp = instruction_input(instr)
        p1 = Int32(0)
        p2 = Int32(0)
        p3 = Int32(0)
        p4 = Int32(0)
        cnt = Int8(0)
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            p = producer[inp[k]]
            p == Int32(0) && continue
            (p == p1 || p == p2 || p == p3 || p == p4) && continue
            cnt += Int8(1)
            if cnt == Int8(1)
                p1 = p
            elseif cnt == Int8(2)
                p2 = p
            elseif cnt == Int8(3)
                p3 = p
            else
                p4 = p
            end
            remaining_uses[p] += Int32(1)
            unemitted_xor[p] ⊻= Int32(t)
        end
        in_prods[t] = (p1, p2, p3, p4)
        in_len[t] = cnt
        pending[t] = Int32(cnt)
    end

    consumer_offsets = Vector{Int32}(undef, n + 1)
    total_edges = Int32(0)
    @inbounds for t in 1:n
        consumer_offsets[t] = total_edges + Int32(1)
        total_edges += remaining_uses[t]
    end
    consumer_offsets[n + 1] = total_edges + Int32(1)
    consumer_cursor = copy(consumer_offsets)
    consumers = Vector{Int32}(undef, Int(total_edges))
    @inbounds for t in 1:n
        prods = in_prods[t]
        for j in 1:Int(in_len[t])
            p = prods[j]
            pos = consumer_cursor[p]
            consumers[pos] = Int32(t)
            consumer_cursor[p] = pos + Int32(1)
        end
    end

    kills = zeros(Int8, n)
    @inbounds for p in 1:n
        if remaining_uses[p] == Int32(1)
            kills[Int(unemitted_xor[p])] += Int8(1)
        end
    end
    has_out = Vector{Int8}(undef, n)
    op_idx_of = Vector{Int8}(undef, n)
    @inbounds for t in 1:n
        has_out[t] = remaining_uses[t] > Int32(0) ? Int8(1) : Int8(0)
        op_idx_of[t] = Int8(op_index(instruction_op(instructions[t])))
    end

    num_ops = length(INSTRUCTION_SET)
    ready = Vector{Vector{Int}}(undef, num_ops)
    for j in 1:num_ops
        ready[j] = Int[]
    end
    any_ready = Int[]
    # Lazy min-heaps indexed by b = delta + 5 for delta in -4:0.
    delta_any = Vector{Vector{Int}}(undef, 5)
    delta_by_op = Matrix{Vector{Int}}(undef, 5, num_ops)
    for b in 1:5
        delta_any[b] = Int[]
        for j in 1:num_ops
            delta_by_op[b, j] = Int[]
        end
    end
    is_ready = falses(n)
    emitted = falses(n)

    for t in 1:n
        @inbounds(pending[t]) == Int32(0) && schedule_release!(
            t, in_len, has_out, kills, op_idx_of, is_ready,
            ready, any_ready, delta_any, delta_by_op,
        )
    end

    ordered = Vector{Instruction}(undef, n)
    current_op_idx = op_index(OpType.OP_STOP)
    current = ready[current_op_idx]
    live_count = 0

    @inbounds for i in 1:n
        t = 0
        if live_count >= LIVE_REGISTER_CAP
            for b in 1:5
                target_d = b - 5
                h_same = delta_by_op[b, current_op_idx]
                while !isempty(h_same)
                    cand = first(h_same)
                    if emitted[cand] || (Int(has_out[cand]) - Int(kills[cand])) != target_d
                        heap_pop!(h_same)
                    else
                        t = heap_pop!(h_same)
                        break
                    end
                end
                t != 0 && break
                h_any = delta_any[b]
                while !isempty(h_any)
                    cand = first(h_any)
                    if emitted[cand] || (Int(has_out[cand]) - Int(kills[cand])) != target_d
                        heap_pop!(h_any)
                    else
                        t = heap_pop!(h_any)
                        current_op_idx = Int(op_idx_of[t])
                        current = ready[current_op_idx]
                        break
                    end
                end
                t != 0 && break
            end
        end

        if t == 0
            if isempty(schedule_settle!(current, emitted))
                t_any = first(schedule_settle!(any_ready, emitted))
                current_op_idx = Int(op_idx_of[t_any])
                current = ready[current_op_idx]
                schedule_settle!(current, emitted)
            end
            t = heap_pop!(current)
        end

        emitted[t] = true
        ordered[i] = instructions[t]
        tprods = in_prods[t]
        for j in 1:Int(in_len[t])
            p = tprods[j]
            remaining_uses[p] -= Int32(1)
            unemitted_xor[p] ⊻= Int32(t)
            ru = remaining_uses[p]
            if ru == Int32(0)
                live_count -= 1
            elseif ru == Int32(1)
                u = Int(unemitted_xor[p])
                kills[u] += Int8(1)
                is_ready[u] && schedule_push_delta!(
                    u, in_len, has_out, kills, op_idx_of, delta_any, delta_by_op,
                )
            end
        end
        has_out[t] == Int8(1) && (live_count += 1)
        for edge in consumer_offsets[t]:(consumer_offsets[t + 1] - Int32(1))
            u = Int(consumers[edge])
            pending[u] -= Int32(1)
            pending[u] == Int32(0) && schedule_release!(
                u, in_len, has_out, kills, op_idx_of, is_ready,
                ready, any_ready, delta_any, delta_by_op,
            )
        end
    end
    return ordered
end

function reduce_space(
        instructions::Vector{Instruction},
        input_block_size::Int,
        scratch_assignments::UnitRange{Int},
        direct_assignments::Vector{Tuple{Int, Int32}},
    )
    index_map, space_needed, updated_scratch_assignments =
        index_compactification_mapping(instructions, input_block_size, scratch_assignments)

    remapped = Vector{Instruction}(undef, length(instructions))
    @inbounds for i in eachindex(instructions)
        remapped[i] = remap_instruction(instructions[i], index_map)
    end

    return remapped, space_needed, updated_scratch_assignments, direct_assignments
end

# Linear-scan allocation; assignment targets get dedicated slots past the scratch
# registers and are never reused.
function index_compactification_mapping(
        instructions::Vector{Instruction},
        input_block_size::Int,
        assignments::UnitRange{Int},
    )
    max_slot = max_instruction_slot(
        instructions,
        max(input_block_size, isempty(assignments) ? 0 : last(assignments)),
    )
    is_used = falses(max(max_slot, input_block_size + length(instructions)))
    unused_indices = Int32[]
    next_reg = Int32(input_block_size)
    max_reg = Int32(input_block_size)

    index_map = zeros(Int32, max_slot)
    @inbounds for idx in 1:input_block_size
        index_map[idx] = Int32(idx)
    end

    last_read_at = zeros(Int32, max_slot)
    @inbounds for instr_idx in length(instructions):-1:1
        instr = instructions[instr_idx]
        op = instruction_op(instr)
        input = instruction_input(instr)
        for i in 1:arity(op)
            should_use_index_not_reference(op, i) && continue
            idx = input[i]
            if last_read_at[idx] == Int32(0)
                last_read_at[idx] = Int32(instr_idx)
            end
        end
    end

    @inbounds for (instr_idx, instr) in enumerate(instructions)
        op = instruction_op(instr)
        output = instruction_output(instr)
        input = instruction_input(instr)
        if !(output in assignments)
            if isempty(unused_indices)
                next_reg += Int32(1)
                r = next_reg
                r > max_reg && (max_reg = r)
            else
                r = pop!(unused_indices)
            end
            is_used[r] = true
            index_map[output] = r
        end

        for i in 1:arity(op)
            should_use_index_not_reference(op, i) && continue
            input_idx = input[i]
            if input_idx > input_block_size && instr_idx == Int(last_read_at[input_idx])
                mapped_idx = index_map[input_idx]
                if mapped_idx > Int32(0) && is_used[mapped_idx]
                    is_used[mapped_idx] = false
                    push!(unused_indices, mapped_idx)
                end
            end
        end
    end

    num_scratch = Int(max_reg) - input_block_size
    assignment_start = input_block_size + num_scratch + 1
    updated_assignments =
        assignment_start:(assignment_start + length(assignments) - 1)
    @inbounds for (k, orig_idx) in enumerate(assignments)
        index_map[orig_idx] = Int32(input_block_size + num_scratch + k)
    end

    tape_space_needed = isempty(updated_assignments) ? Int(max_reg) : last(updated_assignments)
    return index_map, tape_space_needed, updated_assignments
end

# Single-assignment version of `s`: constants, parameters and variables keep their
# slots, and every instruction writes to its own dedicated slot so lower-order Taylor
# coefficients survive across incremental calls `Val(1) -> Val(2) -> Val(3)`.
function unaliased_taylor_sequence(s::InstructionSequence)::InstructionSequence
    input_end = max(
        isempty(s.constants_range) ? 0 : last(s.constants_range),
        isempty(s.parameters_range) ? 0 : last(s.parameters_range),
        isempty(s.variables_range) ? 0 : last(s.variables_range),
    )
    slots = zeros(Int32, max(input_end, s.tape_space_needed))
    @inbounds for k in 1:input_end
        slots[k] = Int32(k)
    end
    m = 0
    @inbounds for instr in s.instructions
        instruction_op(instr) == OpType.OP_STOP && break
        m += 1
    end
    instructions = Vector{Instruction}(undef, m + 1)
    n = Int32(input_end)
    @inbounds for idx in 1:m
        instr = s.instructions[idx]
        op = instruction_op(instr)
        inp = instruction_input(instr)
        a = arity(op)
        args = ntuple(Val(4)) do j
            v = inp[j]
            (j > a || should_use_index_not_reference(op, j)) ? v : slots[v]
        end
        n += Int32(1)
        slots[instruction_output(instr)] = n
        instructions[idx] = Instruction(args, op, n)
    end
    instructions[m + 1] = Instruction((n, n, n, n), OpType.OP_STOP, n)
    u_assignments = Vector{Tuple{Int, Int}}(undef, length(s.u_assignments))
    @inbounds for idx in eachindex(s.u_assignments)
        i, k = s.u_assignments[idx]
        u_assignments[idx] = (i, Int(slots[k]))
    end
    U_assignments = Vector{JacobianAssignment}(undef, length(s.U_assignments))
    @inbounds for idx in eachindex(s.U_assignments)
        a = s.U_assignments[idx]
        U_assignments[idx] = JacobianAssignment(a.linear, a.row, a.col, slots[a.slot])
    end
    return InstructionSequence(
        instructions,
        s.constants,
        s.exact_constants,
        s.constants_range,
        s.parameters_range,
        s.variables_range,
        s.output_dim,
        Int(n),
        u_assignments,
        U_assignments,
        s.all_u_assigned,
        s.all_U_assigned,
    )
end

"""
    DeviceInstructionArgs

Compact operand record for one run-length encoded straight-line program instruction:
four 1-based slot indices `input::NTuple{4, Int32}` (negative slots index the shared
read-only constant table; positive slots index the per-lane mutable tape; immediate
operands such as integer exponents are stored verbatim) and destination tape slot
`output::Int32`.
"""
struct DeviceInstructionArgs
    input::NTuple{4, Int32}
    output::Int32
end

"""
    DeviceRun

Run-length encoded opcode dispatch entry for device straight-line program execution,
pairing an [`OpType.T`](@ref) with the inclusive end index `stop::Int32` of a
contiguous run of instructions in a `DeviceInstructionArgs` vector.
"""
struct DeviceRun
    op::OpType.T
    stop::Int32
end

"""
    DeviceProgram

Split-address-space, run-length encoded straight-line program lowered from an
[`InstructionSequence`](@ref) for structure-of-arrays device execution. Constants live in
a single read-only vector addressed by negative slot indices, while per-lane tapes hold
only mutable parameters, variables, and scratch temporaries (`1:scratch_len`).
"""
struct DeviceProgram
    args::Vector{DeviceInstructionArgs}
    runs::Vector{DeviceRun}
    constants::Vector{ComplexF64}
    u_rows::Vector{Int32}
    u_slots::Vector{Int32}
    U_assignments::Vector{JacobianAssignment}
    param_offset::Int32
    var_offset::Int32
    scratch_len::Int32
    algebraic::Bool
end

"""
    compile_device_program(seq::InstructionSequence) -> DeviceProgram

Lower `seq` into a split-address-space, run-length encoded [`DeviceProgram`](@ref) whose
per-lane mutable tape omits the read-only constant block.
"""
function compile_device_program(seq::InstructionSequence)::DeviceProgram
    max_slot = max(
        seq.tape_space_needed,
        isempty(seq.constants_range) ? 0 : last(seq.constants_range),
        isempty(seq.parameters_range) ? 0 : last(seq.parameters_range),
        isempty(seq.variables_range) ? 0 : last(seq.variables_range),
    )
    slot_map = zeros(Int32, max_slot)
    @inbounds for (i, s) in enumerate(seq.constants_range)
        slot_map[s] = -Int32(i)
    end
    next_pos = Int32(0)
    param_offset = next_pos
    @inbounds for s in seq.parameters_range
        next_pos += Int32(1)
        slot_map[s] = next_pos
    end
    var_offset = next_pos
    @inbounds for s in seq.variables_range
        next_pos += Int32(1)
        slot_map[s] = next_pos
    end
    @inbounds for s in 1:max_slot
        if slot_map[s] == Int32(0)
            next_pos += Int32(1)
            slot_map[s] = next_pos
        end
    end

    n_instr = 0
    @inbounds for ins in seq.instructions
        instruction_op(ins) == OpType.OP_STOP && break
        n_instr += 1
    end

    args = Vector{DeviceInstructionArgs}(undef, n_instr)
    runs = DeviceRun[]
    alg = true
    i = 1
    @inbounds while i <= n_instr
        op = instruction_op(seq.instructions[i])
        alg &= is_algebraic_op(op)
        a = arity(op)
        j = i
        while j <= n_instr && instruction_op(seq.instructions[j]) == op
            ins = seq.instructions[j]
            inp = instruction_input(ins)
            mapped = ntuple(Val(4)) do k
                v = inp[k]
                (k <= a && !should_use_index_not_reference(op, k)) ? slot_map[v] : v
            end
            args[j] = DeviceInstructionArgs(mapped, slot_map[instruction_output(ins)])
            j += 1
        end
        push!(runs, DeviceRun(op, Int32(j - 1)))
        i = j
    end

    n_u = length(seq.u_assignments)
    u_rows = Vector{Int32}(undef, n_u)
    u_slots = Vector{Int32}(undef, n_u)
    @inbounds for k in 1:n_u
        r, s = seq.u_assignments[k]
        u_rows[k] = Int32(r)
        u_slots[k] = slot_map[s]
    end

    n_U = length(seq.U_assignments)
    U_mapped = Vector{JacobianAssignment}(undef, n_U)
    @inbounds for k in 1:n_U
        ua = seq.U_assignments[k]
        U_mapped[k] = JacobianAssignment(ua.linear, ua.row, ua.col, slot_map[ua.slot])
    end

    return DeviceProgram(
        args,
        runs,
        copy(seq.constants),
        u_rows,
        u_slots,
        U_mapped,
        param_offset,
        var_offset,
        next_pos,
        alg,
    )
end
