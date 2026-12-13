function op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), op_call(op))
end

inverts(instr::Instruction)::Bool = instruction_op(instr) == OpType.OP_INV

const WINDOWED_OP_INV = GlobalRef(parentmodule(OpType), :windowed_op_inv)

function taylor_op_globalref(op::OpType.T)::GlobalRef
    return GlobalRef(parentmodule(OpType), Symbol(:taylor_, op_call(op)))
end

taylor_series_globalref()::GlobalRef = GlobalRef(parentmodule(OpType), :TruncatedTaylorSeries)

function build_tape_symbol_map(seq::InstructionSequence)::Dict{Int32, Any}
    tape_sym = Dict{Int32, Any}()
    for (i, k) in enumerate(seq.constants_range)
        tape_sym[Int32(k)] = seq.constants[i]
    end
    for (i, k) in enumerate(seq.variables_range)
        tape_sym[Int32(k)] = :(x[$i])
    end
    for (i, k) in enumerate(seq.parameters_range)
        tape_sym[Int32(k)] = :(p[$i])
    end
    return tape_sym
end

function taylor_preamble!(
        tape_sym::Dict{Int32, Any},
        preamble::Vector{Any},
        seq::InstructionSequence,
        N::Int,
    )::Nothing
    for (i, k) in enumerate(seq.constants_range)
        c = seq.constants[i]
        sym = Symbol(:_c, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = $(taylor_series_globalref()){$N, ComplexF64}($c)))
    end
    for (i, k) in enumerate(seq.variables_range)
        sym = Symbol(:_x, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = tx[$i]))
    end
    return nothing
end

function build_taylor_tape_symbol_map(
        seq::InstructionSequence, ::Val{K},
    )::Tuple{Dict{Int32, Any}, Vector{Any}} where {K}
    N = K + 1
    tape_sym = Dict{Int32, Any}()
    preamble = Any[]
    taylor_preamble!(tape_sym, preamble, seq, N)
    for (i, k) in enumerate(seq.parameters_range)
        sym = Symbol(:_p, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = $(taylor_series_globalref()){$N, ComplexF64}(p[$i])))
    end
    return tape_sym, preamble
end

function build_taylor_param_tape_symbol_map(
        seq::InstructionSequence, ::Val{K},
    )::Tuple{Dict{Int32, Any}, Vector{Any}} where {K}
    N = K + 1
    tape_sym = Dict{Int32, Any}()
    preamble = Any[]
    taylor_preamble!(tape_sym, preamble, seq, N)
    for (i, k) in enumerate(seq.parameters_range)
        sym = Symbol(:_p, i)
        tape_sym[Int32(k)] = sym
        push!(preamble, :($sym = tp[$i]))
    end
    return tape_sym, preamble
end

function emit_instruction_body!(
        body::Vector{Any},
        tape_sym::Dict{Int32, Any},
        instructions::Vector{Instruction},
        globalref_fn::F = op_globalref;
        windowed::Bool = false,
    )::Nothing where {F}
    for instr in instructions
        op = instruction_op(instr)
        inp = instruction_input(instr)
        out = instruction_output(instr)
        op == OpType.OP_STOP && break

        sym = Symbol(:τ, out)
        tape_sym[out] = sym
        operands = Any[
            should_use_index_not_reference(op, k) ? Int(inp[k]) : tape_sym[inp[k]]
                for k in 1:arity(op)
        ]
        if windowed && inverts(instr)
            push!(body, :(($sym, ok) = $(Expr(:call, WINDOWED_OP_INV, operands..., :ok))))
        else
            push!(body, :($sym = $(Expr(:call, globalref_fn(op), operands...))))
        end
    end
    return nothing
end

function taylor_extract_output!(
        body::Vector{Any},
        tape_sym::Dict{Int32, Any},
        seq::InstructionSequence,
        K::Int,
    )::Nothing
    ref(k::Int32) = tape_sym[k]
    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))[$K]))
    end
    push!(body, :(return nothing))
    return nothing
end

function instruction_sequence_to_taylor_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, preamble = build_taylor_tape_symbol_map(seq, Val(K))
    body = copy(preamble)
    emit_instruction_body!(body, tape_sym, seq.instructions, taylor_op_globalref)
    taylor_extract_output!(body, tape_sym, seq, K)

    return :(
        (u, tx, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_taylor_param_expr(
        seq::InstructionSequence, ::Val{K},
    )::Expr where {K}
    tape_sym, preamble = build_taylor_param_tape_symbol_map(seq, Val(K))
    body = copy(preamble)
    emit_instruction_body!(body, tape_sym, seq.instructions, taylor_op_globalref)
    taylor_extract_output!(body, tape_sym, seq, K)

    return :(
        (u, tx, tp) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_eval_expr(seq::InstructionSequence)::Expr
    tape_sym = build_tape_symbol_map(seq)
    body = Any[:(ok = true)]
    emit_instruction_body!(body, tape_sym, seq.instructions; windowed = true)

    ref(k::Int32) = tape_sym[k]
    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))))
    end
    push!(body, :(return ok))

    return :(
        (u, x, p) -> @inbounds begin
            $(body...)
        end
    )
end

function instruction_sequence_to_jac_expr(seq::InstructionSequence)::Expr
    tape_sym = build_tape_symbol_map(seq)
    body = Any[:(ok = true)]
    emit_instruction_body!(body, tape_sym, seq.instructions; windowed = true)

    ref(k::Int32) = tape_sym[k]

    if !seq.all_U_assigned
        push!(body, :(fill!(U, zero(eltype(U)))))
    end
    for a in seq.U_assignments
        push!(body, :(U[$(Int(a.row)), $(Int(a.col))] = $(ref(a.slot))))
    end

    if !seq.all_u_assigned
        push!(body, :(fill!(u, zero(eltype(u)))))
    end
    for (i, k) in seq.u_assignments
        push!(body, :(u[$i] = $(ref(Int32(k)))))
    end
    push!(body, :(return ok))

    return :(
        (u, U, x, p) -> @inbounds begin
            $(body...)
        end
    )
end
