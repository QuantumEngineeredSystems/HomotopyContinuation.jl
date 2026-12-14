# The exact value of a numeric constant of an expression or a tape.
const ExactConstant = Complex{Rational{BigInt}}

# Most constants are real or one, and a complex rational product costs four rational
# products and two sums.
function exact_mul(a::ExactConstant, b::ExactConstant)::ExactConstant
    isone(a) && return b
    isone(b) && return a
    isreal(a) && isreal(b) && return ExactConstant(real(a) * real(b))
    return a * b
end

function exact_add(a::ExactConstant, b::ExactConstant)::ExactConstant
    iszero(a) && return b
    iszero(b) && return a
    isreal(a) && isreal(b) && return ExactConstant(real(a) + real(b))
    return a + b
end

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
    InstructionSequence

A straight-line program: the instructions that compute a system's value, or its
value and Jacobian, from its variables and parameters. Get one from
[`instruction_sequences`](@ref) and run it with an [`Interpreter`](@ref). Shown as
`text/plain`, it lists one instruction per line, `#k` naming tape slot `k`.
"""
struct InstructionSequence
    instructions::Vector{Instruction}
    # The exact values beside their `ComplexF64` roundings: an interpreter whose
    # number type encloses values loads the exact ones.
    constants::Vector{ComplexF64}
    exact_constants::Vector{ExactConstant}
    constants_range::UnitRange{Int}
    parameters_range::UnitRange{Int}
    variables_range::UnitRange{Int}
    output_dim::Int
    tape_space_needed::Int
    u_assignments::Vector{Tuple{Int, Int}}
    U_assignments::Vector{Tuple{Int, Int}}
    all_u_assigned::Bool
    all_U_assigned::Bool
end

Base.length(seq::InstructionSequence) = length(seq.instructions)
Base.iterate(seq::InstructionSequence) = iterate(seq.instructions)
Base.iterate(seq::InstructionSequence, state) = iterate(seq.instructions, state)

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

function take_register!(
        used_indices::Set{Int32},
        unused_indices::Vector{Int32},
        next_reg::Base.RefValue{Int32},
        max_reg::Base.RefValue{Int32},
    )::Int32
    if isempty(unused_indices)
        next_reg[] += Int32(1)
        r = next_reg[]
        push!(used_indices, r)
        max_reg[] = max(max_reg[], r)
        return r
    end
    r = pop!(unused_indices)
    push!(used_indices, r)
    return r
end

function remap_instruction(
        instr::Instruction, remap::Dict{Int32, Int32}, output_fallback::Bool,
    )::Instruction
    op = instruction_op(instr)
    input = instruction_input(instr)
    new_input = ntuple(Val(4)) do k
        should_use_index_not_reference(op, k) && return input[k]
        Int32(get(remap, input[k], input[k]))
    end
    output = instruction_output(instr)
    new_output = output_fallback ? get(remap, output, output) : Int32(remap[output])
    return make_instruction(new_input, op, new_output)
end

# Register-capped Goodman-Hsu scheduler: groups ready instructions by opcode into runs
# while the number of live scratch values stays below `LIVE_REGISTER_CAP` (256 slots =
# 4 KiB of ComplexF64 or 16 KiB of Taylor4, well inside L1D cache), and switches to
# register-freeing instructions once the cap is reached.
const LIVE_REGISTER_CAP = 256

function heap_push!(h::Vector{Int}, x::Int)::Nothing
    push!(h, x)
    i = length(h)
    while i > 1 && h[i >> 1] > h[i]
        h[i], h[i >> 1] = h[i >> 1], h[i]
        i >>= 1
    end
    return nothing
end

function heap_pop!(h::Vector{Int})::Int
    x = h[1]
    h[1] = h[end]
    pop!(h)
    i = 1
    while true
        l = 2i
        m = i
        l <= length(h) && h[l] < h[m] && (m = l)
        l + 1 <= length(h) && h[l + 1] < h[m] && (m = l + 1)
        m == i && return x
        h[i], h[m] = h[m], h[i]
        i = m
    end
    return x
end

function schedule_instructions(instructions::Vector{Instruction})::Vector{Instruction}
    n = length(instructions)
    n <= 1 && return instructions

    producer = Dict{Int32, Int}()
    sizehint!(producer, n)
    for (t, instr) in enumerate(instructions)
        producer[instruction_output(instr)] = t
    end

    pending = zeros(Int, n)
    consumers = [Int[] for _ in 1:n]
    inputs = [Int[] for _ in 1:n]
    for (t, instr) in enumerate(instructions)
        op = instruction_op(instr)
        inp = instruction_input(instr)
        in_t = inputs[t]
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            p = get(producer, inp[k], 0)
            p == 0 && continue
            if !(p in in_t)
                push!(in_t, p)
                pending[t] += 1
                push!(consumers[p], t)
            end
        end
    end

    remaining_uses = Int[length(consumers[t]) for t in 1:n]
    ready = Dict{OpType.T, Vector{Int}}()
    any_ready = Int[]
    ready_consumers = Int[]
    emitted = falses(n)

    function release!(t::Int)
        heap_push!(get!(Vector{Int}, ready, instruction_op(instructions[t])), t)
        heap_push!(any_ready, t)
        !isempty(inputs[t]) && push!(ready_consumers, t)
        return nothing
    end
    function settle!(h::Vector{Int})
        while !isempty(h) && emitted[h[1]]
            heap_pop!(h)
        end
        return h
    end

    for t in 1:n
        pending[t] == 0 && release!(t)
    end

    ordered = Vector{Instruction}(undef, n)
    current = Int[]
    current_op = OpType.OP_STOP
    live_count = 0

    for i in 1:n
        t = 0
        if live_count >= LIVE_REGISTER_CAP && !isempty(ready_consumers)
            best_pos = 0
            best_delta = 2
            best_same = false
            best_t = typemax(Int)
            write_pos = 0
            for read_pos in eachindex(ready_consumers)
                cand = ready_consumers[read_pos]
                emitted[cand] && continue
                write_pos += 1
                ready_consumers[write_pos] = cand
                kills = 0
                for p in inputs[cand]
                    remaining_uses[p] == 1 && (kills += 1)
                end
                delta = (remaining_uses[cand] > 0 ? 1 : 0) - kills
                same = instruction_op(instructions[cand]) == current_op
                if delta < best_delta ||
                        (delta == best_delta && same && !best_same) ||
                        (delta == best_delta && same == best_same && cand < best_t)
                    best_delta = delta
                    best_same = same
                    best_t = cand
                    best_pos = write_pos
                end
            end
            resize!(ready_consumers, write_pos)
            if best_pos > 0 && best_delta <= 0
                t = best_t
                ready_consumers[best_pos] = ready_consumers[end]
                pop!(ready_consumers)
                current_op = instruction_op(instructions[t])
                current = ready[current_op]
            end
        end

        if t == 0
            if isempty(settle!(current))
                t_any = first(settle!(any_ready))
                current_op = instruction_op(instructions[t_any])
                current = ready[current_op]
                settle!(current)
            end
            t = heap_pop!(current)
        end

        emitted[t] = true
        ordered[i] = instructions[t]
        for p in inputs[t]
            remaining_uses[p] -= 1
            remaining_uses[p] == 0 && (live_count -= 1)
        end
        remaining_uses[t] > 0 && (live_count += 1)
        for u in consumers[t]
            pending[u] -= 1
            pending[u] == 0 && release!(u)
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
    for i in eachindex(instructions)
        remapped[i] =
            remap_instruction(instructions[i], index_map, false)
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
    used_indices = Set{Int32}()
    unused_indices = Vector{Int32}()
    next_reg = Ref(Int32(input_block_size))
    max_reg = Ref(Int32(input_block_size))

    index_map = Dict{Int32, Int32}()
    for idx in Int32(1):Int32(input_block_size)
        index_map[idx] = idx
    end

    last_read_at = Dict{Int32, Int32}()
    for instr_idx in length(instructions):-1:1
        instr = instructions[instr_idx]
        op = instruction_op(instr)
        input = instruction_input(instr)
        for i in 1:arity(op)
            should_use_index_not_reference(op, i) && continue
            idx = input[i]
            if !haskey(last_read_at, idx)
                last_read_at[idx] = Int32(instr_idx)
            end
        end
    end

    for (instr_idx, instr) in enumerate(instructions)
        op = instruction_op(instr)
        output = instruction_output(instr)
        input = instruction_input(instr)
        if output ∉ assignments
            index_map[output] = take_register!(
                used_indices, unused_indices, next_reg, max_reg,
            )
        end

        for i in 1:arity(op)
            should_use_index_not_reference(op, i) && continue
            input_idx = input[i]
            if input_idx > input_block_size &&
                    instr_idx == Int(get(last_read_at, input_idx, Int32(0)))
                mapped_idx = get(index_map, input_idx, input_idx)
                if mapped_idx ∈ used_indices
                    pop!(used_indices, mapped_idx)
                    push!(unused_indices, mapped_idx)
                end
            end
        end
    end

    num_scratch = Int(max_reg[]) - input_block_size
    assignment_start = input_block_size + num_scratch + 1
    updated_assignments =
        assignment_start:(assignment_start + length(assignments) - 1)
    for (k, orig_idx) in enumerate(assignments)
        index_map[Int32(orig_idx)] = Int32(input_block_size + num_scratch + k)
    end

    tape_space_needed = isempty(updated_assignments) ? Int(max_reg[]) : last(updated_assignments)
    return index_map, tape_space_needed, updated_assignments
end
