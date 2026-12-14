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

@inline function register_vertex!(
        vertices::Set{Int32},
        vertex_list::Vector{Int32},
        v::Int32,
    )::Int32
    if v ∉ vertices
        push!(vertices, v)
        push!(vertex_list, v)
    end
    return v
end

@inline function is_unlisted_vertex(
        v::Int32,
        in_degree::Dict{Int32, Int32},
        out_degree::Dict{Int32, Int32},
    )::Bool
    return get(in_degree, v, Int32(0)) == 0 && get(out_degree, v, Int32(0)) > 0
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

# Reverse postorder from the roots places each value next to its consumers, for data locality.
function optimize_instruction_order(
        instructions::Vector{Instruction},
    )::Vector{Instruction}
    isempty(instructions) && return instructions

    index_to_instr = Dict{Int32, Instruction}()
    vertices = Set{Int32}()
    vertex_list = Int32[]
    in_degree = Dict{Int32, Int32}()
    out_degree = Dict{Int32, Int32}()
    children = Dict{Int32, Vector{Int32}}()

    for instr in instructions
        output = instruction_output(instr)
        op = instruction_op(instr)
        input = instruction_input(instr)
        index_to_instr[output] = instr
        register_vertex!(vertices, vertex_list, output)
        get!(children, output, Int32[])
        get!(in_degree, output, Int32(0))
        get!(out_degree, output, Int32(0))
        for k in 1:arity(op)
            should_use_index_not_reference(op, k) && continue
            input_idx = input[k]
            register_vertex!(vertices, vertex_list, input_idx)
            push!(get!(children, output, Int32[]), input_idx)
            in_degree[input_idx] = get(in_degree, input_idx, Int32(0)) + Int32(1)
            out_degree[output] = get(out_degree, output, Int32(0)) + Int32(1)
            get!(out_degree, input_idx, Int32(0))
            get!(in_degree, output, Int32(0))
        end
    end

    listing = Int32[]
    # A vertex can become unlisted-without-parent only when its in-degree reaches zero,
    # so only those are rescanned, which keeps the pass O(V log V).
    released = Int32[]
    stable_sort!(vertex_list, isless)
    roots = Int32[]
    for v in vertex_list
        get(in_degree, v, Int32(0)) == 0 && push!(roots, v)
    end

    while !isempty(roots)
        root = pop!(roots)
        unlisted_nodes_without_parent = Int32[root]
        while !isempty(unlisted_nodes_without_parent)
            u = pop!(unlisted_nodes_without_parent)
            push!(listing, u)
            u_children = get(children, u, Int32[])
            if u in vertices
                delete!(vertices, u)
            end
            out_degree[u] = Int32(0)
            for v in u_children
                in_degree[v] = get(in_degree, v, Int32(0)) - Int32(1)
                in_degree[v] == 0 && push!(released, v)
                if get(in_degree, v, Int32(0)) == 0 && get(out_degree, v, Int32(0)) > 0
                    push!(listing, v)
                    if v in vertices
                        delete!(vertices, v)
                    end
                    v_children = get(children, v, Int32[])
                    out_degree[v] = Int32(0)
                    for w in v_children
                        in_degree[w] = get(in_degree, w, Int32(0)) - Int32(1)
                        in_degree[w] == 0 && push!(released, w)
                    end
                end
            end

            if isempty(unlisted_nodes_without_parent)
                stable_sort!(released, isless)
                for v in released
                    v in vertices || continue
                    is_unlisted_vertex(v, in_degree, out_degree) || continue
                    push!(unlisted_nodes_without_parent, v)
                end
                empty!(released)
            end
        end
    end

    reverse!(listing)
    ordered = Instruction[]
    for v in listing
        haskey(index_to_instr, v) || continue
        push!(ordered, index_to_instr[v])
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
