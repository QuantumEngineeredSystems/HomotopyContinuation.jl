operand_fields(op::OpType.T)::Vector{Any} = Any[Symbol(:arg_, k) for k in 1:arity(op)]

exec_variant(op::OpType.T)::Expr = Expr(:., :ExecInstruction, QuoteNode(Symbol(op)))

@eval @data ExecInstruction begin
    $(
        map(instances(OpType.T)) do op
            fields = [:($f::Int32) for f in [operand_fields(op); :output]]
            Expr(:struct, false, Symbol(op), Expr(:block, fields...))
        end...
    )
end

@doc """
    ExecInstruction

Executable tape instruction, a sum type with one variant per [`OpType`](@ref) named
after the opcode. A variant holds the `Int32` fields `arg_1, …, arg_k`, one per
operand, and `output`, the tape slot it writes. An operand is a tape slot, except the
integer exponent of `OP_POW_INT`, which is the literal value.
""" ExecInstruction

"""
    ExecInstructionT

The concrete type of every [`ExecInstruction`](@ref) variant, the element type of the
instructions [`compile_exec_instructions`](@ref) returns.
"""
const ExecInstructionT = typeof(ExecInstruction.OP_STOP(Int32(0)))

# Run-length encoded opcode dispatch: one variant per `OpType`, carrying the inclusive
# end index `stop` of a contiguous run of instructions with that opcode.
@eval @data ExecRun begin
    $(
        map(instances(OpType.T)) do op
            Expr(:struct, false, Symbol(op), Expr(:block, :(stop::Int32)))
        end...
    )
end

const ExecRunT = typeof(ExecRun.OP_STOP(Int32(0)))

@eval @inline function make_exec_run(op::OpType.T, stop::Int32)::ExecRunT
    $(
        nested_ifs(
            [
                (
                    :(op == $op),
                    :(return $(Expr(:call, Expr(:., :ExecRun, QuoteNode(Symbol(op))), :stop))),
                ) for op in instances(OpType.T)
            ],
            :(throw(ArgumentError("Unknown instruction op"))),
        )
    )
end

function compile_exec_runs(instructions::Vector{Instruction})::Vector{ExecRunT}
    runs = ExecRunT[]
    n = length(instructions)
    i = 1
    while i <= n
        op = instruction_op(instructions[i])
        op == OpType.OP_STOP && break
        j = i + 1
        while j <= n && instruction_op(instructions[j]) == op
            j += 1
        end
        push!(runs, make_exec_run(op, Int32(j - 1)))
        i = j
    end
    return runs
end

"""
    Interpreter(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector}

Run the straight-line program `seq` with [`execute!`](@ref) on a tape of type `V`,
so in the number type `eltype(V)`; the constants of `seq` are loaded by
[`tape_constant`](@ref). The
tape is mutable state: an interpreter belongs to one task.
"""
struct Interpreter{V <: AbstractVector}
    sequence::InstructionSequence
    runs::Vector{ExecRunT}
    tape::V
end

function Base.show(io::IO, I::Interpreter{V}) where {V}
    return print(io, "Interpreter{", V, "} for ", length(I.sequence), " instructions")
end

"""
    tape_constant(::Type{T}, rounded::ComplexF64, exact::Complex{Rational{BigInt}}) -> T

The value an [`Interpreter`](@ref) with number type `T` loads for a constant of its
program, given as its `ComplexF64` rounding and its exact value. Every number type loads
the rounding, so that all floating-point evaluations of one system agree; a number type
whose values are enclosures adds a method that encloses `exact`.
"""
tape_constant(::Type{T}, rounded::ComplexF64, ::ExactConstant) where {T} = convert(T, rounded)

function create_tape(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector}
    T = eltype(V)
    tape = V(undef, seq.tape_space_needed)
    @inbounds for j in eachindex(tape)
        tape[j] = zero(T)
    end
    @inbounds for (i, k) in enumerate(seq.constants_range)
        tape[k] = tape_constant(T, seq.constants[i], seq.exact_constants[i])
    end
    return tape
end

Interpreter(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector} =
    Interpreter(V, seq, compile_exec_runs(seq.instructions))

Interpreter(
    ::Type{V}, seq::InstructionSequence, runs::Vector{ExecRunT},
) where {V <: AbstractVector} = Interpreter{V}(seq, runs, create_tape(V, seq))

function compile_exec_instruction_branches()::Vector{Tuple{Expr, Expr}}
    return [
        (
            :(op == $op),
            :(return $(Expr(:call, exec_variant(op), operand_fields(op)..., :out))),
        ) for op in instances(OpType.T)
    ]
end

@eval @inline function compile_exec_instruction(instr::Instruction)::ExecInstructionT
    arg_1, arg_2, arg_3, arg_4 = instr.input
    out = instr.output
    op = instr.op
    $(
        nested_ifs(
            compile_exec_instruction_branches(),
            :(throw(ArgumentError("Unknown instruction op"))),
        )
    )
end

"""
    compile_exec_instructions(instructions) -> Vector{ExecInstructionT}

The instructions of an [`InstructionSequence`](@ref) in executable form, built once per
sequence and shared by every interpreter of it.
"""
function compile_exec_instructions(
        instructions::Vector{Instruction},
    )::Vector{ExecInstructionT}
    compiled = Vector{ExecInstructionT}(undef, length(instructions))
    @inbounds for i in eachindex(instructions)
        compiled[i] = compile_exec_instruction(instructions[i])
    end
    return compiled
end

function execute_operands(op::OpType.T)::Vector{Any}
    return Any[
        should_use_index_not_reference(op, k) ? field : :(tape[$field])
            for (k, field) in enumerate(operand_fields(op))
    ]
end

"""
    generate_execute_arms(arm_body) -> Vector{Expr}

The arms of a `Moshi.Match.@match` over an [`ExecInstruction`](@ref), one per opcode, for
generating an execute loop. `arm_body(op, operands)` returns the expression that applies
`op`, given its operands as `tape[arg_k]` or, for a literal operand, `arg_k`. The
generated code reads `tape` and writes `tape[output]`; the arm of `OP_STOP` returns.
"""
function generate_execute_arms(arm_body::Function)::Vector{Expr}
    return map(collect(instances(OpType.T))) do op
        pattern = Expr(:call, exec_variant(op), operand_fields(op)..., :output)
        body = op == OpType.OP_STOP ? :(return nothing) : arm_body(op, execute_operands(op))
        Expr(:call, :(=>), pattern, body)
    end
end

function generate_run_arms(fn_prefix::String)::Vector{Expr}
    return map(collect(instances(OpType.T))) do op
        pattern = Expr(:call, Expr(:., :ExecRun, QuoteNode(Symbol(op))), :stop)
        if op == OpType.OP_STOP
            return Expr(:call, :(=>), pattern, :(return nothing))
        end
        fn_name = Symbol(fn_prefix, op_call(op))
        args = Any[
            should_use_index_not_reference(op, k) ? :(inp[$k]) : :(tape[inp[$k]])
                for k in 1:arity(op)
        ]
        body = quote
            while i <= stop
                instr = instructions[i]
                inp = instr.input
                tape[instr.output] = $(Expr(:call, fn_name, args...))
                i += Int32(1)
            end
        end
        return Expr(:call, :(=>), pattern, body)
    end
end

let arms = generate_run_arms("")
    @eval Base.@propagate_inbounds function execute_instructions!(
            tape::AbstractVector,
            instructions::Vector{Instruction},
            runs::Vector{ExecRunT},
        )::Nothing
        i = Int32(1)
        @inbounds for run in runs
            @match run begin
                $(arms...)
            end
        end
        return nothing
    end
end

let arms = generate_run_arms("taylor_")
    @eval @noinline function execute_taylor_instructions!(
            tape::AbstractVector,
            instructions::Vector{Instruction},
            runs::Vector{ExecRunT},
        )::Nothing
        i = Int32(1)
        @inbounds for run in runs
            @match run begin
                $(arms...)
            end
        end
        return nothing
    end
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector,
    )::Nothing
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        I.tape[k] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector, p::AbstractVector,
    )::Nothing
    @inbounds for (i, k) in enumerate(I.sequence.parameters_range)
        I.tape[k] = p[i]
    end
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        I.tape[k] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function extract_u!(u::AbstractVector, I::Interpreter)::Nothing
    I.sequence.all_u_assigned || fill!(u, zero(eltype(u)))
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k]
    end
    return nothing
end

Base.@propagate_inbounds function extract_U!(U::AbstractMatrix, I::Interpreter)::Nothing
    I.sequence.all_U_assigned || fill!(U, zero(eltype(U)))
    idx = CartesianIndices((I.sequence.output_dim, size(U, 2)))
    @inbounds for (j, k) in I.sequence.U_assignments
        U[idx[j]] = I.tape[k]
    end
    return nothing
end

Base.@propagate_inbounds function execute_eval!(u::AbstractVector, I::Interpreter)
    @inbounds execute_instructions!(I.tape, I.sequence.instructions, I.runs)
    extract_u!(u, I)
    return u
end

Base.@propagate_inbounds function execute_jac!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter,
    )
    @inbounds execute_instructions!(I.tape, I.sequence.instructions, I.runs)
    extract_U!(U, I)
    extract_u!(u, I)
    return u
end

@noinline throw_execute_size(what::String, got::Int, expected::Int) =
    throw(DimensionMismatch(lazy"`$what` has length $got, the program expects $expected"))

function check_execute_inputs(
        u::AbstractVector, I::Interpreter, x::AbstractVector, np::Int,
    )::Nothing
    seq = I.sequence
    nx = length(seq.variables_range)
    length(x) == nx || throw_execute_size("x", length(x), nx)
    np == length(seq.parameters_range) ||
        throw_execute_size("p", np, length(seq.parameters_range))
    length(u) >= seq.output_dim || throw_execute_size("u", length(u), seq.output_dim)
    return nothing
end

function check_execute_inputs(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter, x::AbstractVector, np::Int,
    )::Nothing
    check_execute_inputs(u, I, x, np)
    seq = I.sequence
    size(U, 1) >= seq.output_dim || throw_execute_size("U rows", size(U, 1), seq.output_dim)
    nx = length(seq.variables_range)
    size(U, 2) >= nx || throw_execute_size("U columns", size(U, 2), nx)
    return nothing
end

"""
    execute!(u, I::Interpreter, x, p)
    execute!(u, U, I::Interpreter, x, p)

Evaluate the program of `I` at the variables `x` and parameters `p` into `u`, and
with a program that computes a Jacobian also the Jacobian in `x` into `U`. A
parameter-free program takes an empty `p`, or `p` may be omitted. Argument sizes are
checked unless the call is marked `@inbounds`.
"""
Base.@propagate_inbounds function execute!(
        u::AbstractVector, I::Interpreter, x::AbstractVector,
    )
    @boundscheck check_execute_inputs(u, I, x, 0)
    load_inputs!(I, x)
    return execute_eval!(u, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, I::Interpreter, x::AbstractVector, p::AbstractVector,
    )
    @boundscheck check_execute_inputs(u, I, x, length(p))
    load_inputs!(I, x, p)
    return execute_eval!(u, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter, x::AbstractVector,
    )
    @boundscheck check_execute_inputs(u, U, I, x, 0)
    load_inputs!(I, x)
    return execute_jac!(u, U, I)
end

Base.@propagate_inbounds function execute!(
        u::AbstractVector, U::AbstractMatrix, I::Interpreter,
        x::AbstractVector, p::AbstractVector,
    )
    @boundscheck check_execute_inputs(u, U, I, x, length(p))
    load_inputs!(I, x, p)
    return execute_jac!(u, U, I)
end

@noinline function execute_taylor!(
        u::AbstractVector,
        ::Val{K},
        I::Interpreter,
        tx::TaylorVector,
        p::AbstractVector,
    ) where {K}
    vars_range = I.sequence.variables_range
    params_range = I.sequence.parameters_range
    TapeEltype = eltype(I.tape)

    @inbounds for (i, k) in enumerate(params_range)
        I.tape[k] = convert(TapeEltype, p[i])
    end
    @inbounds for (i, k) in enumerate(vars_range)
        I.tape[k] = tx[i]
    end
    execute_taylor_instructions!(I.tape, I.sequence.instructions, I.runs)

    I.sequence.all_u_assigned || fill!(u, zero(eltype(u)))
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k][K]
    end

    return u
end
