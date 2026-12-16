"""
    AbstractTapeBackend

Abstract supertype for in-place arithmetic backends driven by [`InPlaceInterpreter`](@ref).
A concrete subtype implements [`allocate_tape`](@ref), [`tape_set!`](@ref), and
[`tape_apply!`](@ref) for the primitive unary and binary operations (plus optionally
[`allocate_element`](@ref), [`tape_constant!`](@ref), and `tape_apply!(b, op_sqr, t, x)`),
and can verify completeness at load time with [`check_tape_backend`](@ref).
"""
abstract type AbstractTapeBackend end

"""
    allocate_tape(backend::AbstractTapeBackend, n::Int)

Allocate a mutable vector of `n` tape slots for `backend`.
"""
allocate_tape(b::AbstractTapeBackend, n::Int) = throw(MethodError(allocate_tape, (b, n)))

"""
    allocate_element(backend::AbstractTapeBackend)

Allocate one standalone mutable scratch element for `backend`. Defaults to
`allocate_tape(backend, 1)[1]`; backends whose tape elements are view handles tied to the
tape vector must override this to return an independent element.
"""
allocate_element(b::AbstractTapeBackend) = allocate_tape(b, 1)[1]

"""
    tape_set!(backend::AbstractTapeBackend, dst, src)

Write `src` into the mutable tape or output slot `dst` in place.
"""
tape_set!(b::AbstractTapeBackend, dst, src) = throw(MethodError(tape_set!, (b, dst, src)))

"""
    tape_constant!(backend::AbstractTapeBackend, dst, rounded::ComplexF64, exact::Complex{Rational{BigInt}})

Load a program constant into tape slot `dst`, given both its `ComplexF64` rounding and its
exact complex rational value. Defaults to `tape_set!(backend, dst, rounded)`.
"""
tape_constant!(b::AbstractTapeBackend, dst, rounded::ComplexF64, ::BigExactConstant) =
    tape_set!(b, dst, rounded)

"""
    tape_apply!(backend::AbstractTapeBackend, f, dst, x)
    tape_apply!(backend::AbstractTapeBackend, f, dst, x, y)

Apply the primitive unary or binary operation `f` to operands `x` (and `y`) and store the
result in place into `dst`. For `f === op_sqr`, defaults to `tape_apply!(backend, *, dst, x, x)`.
"""
tape_apply!(b::AbstractTapeBackend, f, dst, x) =
    throw(MethodError(tape_apply!, (b, f, dst, x)))
tape_apply!(b::AbstractTapeBackend, f, dst, x, y) =
    throw(MethodError(tape_apply!, (b, f, dst, x, y)))
@inline tape_apply!(b::AbstractTapeBackend, ::typeof(op_sqr), dst, x) =
    tape_apply!(b, *, dst, x, x)

const FALLBACK_ALLOCATE_TAPE = which(allocate_tape, Tuple{AbstractTapeBackend, Int})
const FALLBACK_TAPE_SET = which(tape_set!, Tuple{AbstractTapeBackend, Any, Any})
const FALLBACK_TAPE_APPLY_1 = which(tape_apply!, Tuple{AbstractTapeBackend, Any, Any, Any})
const FALLBACK_TAPE_APPLY_2 = which(tape_apply!, Tuple{AbstractTapeBackend, Any, Any, Any, Any})

const INPLACE_UNARY_OPS = (
    OpType.OP_NEG => -,
    OpType.OP_INV => inv,
    OpType.OP_SQR => op_sqr,
    OpType.OP_SQRT => sqrt,
    OpType.OP_SIN => sin,
    OpType.OP_COS => cos,
    OpType.OP_TAN => tan,
    OpType.OP_ASIN => asin,
    OpType.OP_ACOS => acos,
    OpType.OP_ATAN => atan,
    OpType.OP_SINH => sinh,
    OpType.OP_COSH => cosh,
    OpType.OP_TANH => tanh,
    OpType.OP_EXP => exp,
    OpType.OP_LOG => log,
)

const INPLACE_BINARY_OPS = (
    OpType.OP_ADD => +,
    OpType.OP_SUB => -,
    OpType.OP_MUL => *,
    OpType.OP_POW => ^,
)

let
    unary_map = Dict{OpType.T, Function}(INPLACE_UNARY_OPS...)
    binary_map = Dict{OpType.T, Function}(INPLACE_BINARY_OPS...)

    disp_inplace = run_dispatch() do op, args
        t = :(tape[instr.output])
        if op == OpType.OP_IDENTITY
            return :(tape_set!(b, $t, $(args[1])))
        elseif haskey(unary_map, op)
            f = unary_map[op]
            return :(tape_apply!(b, $f, $t, $(args[1])))
        elseif haskey(binary_map, op)
            f = binary_map[op]
            return :(tape_apply!(b, $f, $t, $(args[1]), $(args[2])))
        elseif op == OpType.OP_POW_INT
            return :(tape_apply!(b, ^, $t, $(args[1]), Int($(args[2]))))
        elseif op == OpType.OP_CB
            return quote
                x = $(args[1])
                tape_apply!(b, op_sqr, m1, x)
                tape_apply!(b, *, $t, m1, x)
            end
        elseif op == OpType.OP_ADD3
            return quote
                tape_apply!(b, +, m1, $(args[1]), $(args[2]))
                tape_apply!(b, +, $t, m1, $(args[3]))
            end
        elseif op == OpType.OP_MUL3
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, *, $t, m1, $(args[3]))
            end
        elseif op == OpType.OP_MULADD
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, +, $t, m1, $(args[3]))
            end
        elseif op == OpType.OP_MULSUB
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, -, $t, m1, $(args[3]))
            end
        elseif op == OpType.OP_SUBMUL
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, -, $t, $(args[3]), m1)
            end
        elseif op == OpType.OP_ADD4
            return quote
                tape_apply!(b, +, m1, $(args[1]), $(args[2]))
                tape_apply!(b, +, m2, $(args[3]), $(args[4]))
                tape_apply!(b, +, $t, m1, m2)
            end
        elseif op == OpType.OP_MUL4
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, *, m2, $(args[3]), $(args[4]))
                tape_apply!(b, *, $t, m1, m2)
            end
        elseif op == OpType.OP_MULMULADD
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, *, m2, $(args[3]), $(args[4]))
                tape_apply!(b, +, $t, m1, m2)
            end
        elseif op == OpType.OP_MULMULSUB
            return quote
                tape_apply!(b, *, m1, $(args[1]), $(args[2]))
                tape_apply!(b, *, m2, $(args[3]), $(args[4]))
                tape_apply!(b, -, $t, m1, m2)
            end
        else
            error("Unhandled OpType in InPlaceInterpreter: ", Int(op))
        end
    end

    @eval Base.@propagate_inbounds function execute_inplace_instructions!(
            b::AbstractTapeBackend,
            tape::AbstractVector,
            instructions::Vector{Instruction},
            runs::Vector{ExecRunT},
            scratch,
        )::Nothing
        m1 = scratch[1]
        m2 = scratch[2]
        i = Int32(1)
        @inbounds for run in runs
            $disp_inplace
        end
        return nothing
    end
end

"""
    check_tape_backend(::Type{B}, ::Type{E}, ::Type{S} = E) -> Nothing

Verify that the [`AbstractTapeBackend`](@ref) subtype `B` overrides [`allocate_tape`](@ref),
[`tape_set!`](@ref), and every primitive [`tape_apply!`](@ref) signature required by
[`InPlaceInterpreter`](@ref) for tape elements of type `E` and scratch values of type `S`,
including the mixed `(E, S)` combinations used by composite instructions. Throws an error
listing any missing methods.
"""
function check_tape_backend(
        ::Type{B}, ::Type{E}, ::Type{S} = E,
    )::Nothing where {B <: AbstractTapeBackend, E, S}
    missing_ops = String[]
    if which(allocate_tape, Tuple{B, Int}) === FALLBACK_ALLOCATE_TAPE
        push!(missing_ops, "allocate_tape(::$B, ::Int)")
    end
    if which(tape_set!, Tuple{B, E, E}) === FALLBACK_TAPE_SET
        push!(missing_ops, "tape_set!(::$B, ::$E, ::$E)")
    end
    for (_, f) in INPLACE_UNARY_OPS
        if which(tape_apply!, Tuple{B, typeof(f), E, E}) === FALLBACK_TAPE_APPLY_1
            push!(missing_ops, "tape_apply!(::$B, ::typeof($f), ::$E, ::$E)")
        end
    end
    for (_, f) in INPLACE_BINARY_OPS
        if which(tape_apply!, Tuple{B, typeof(f), E, E, E}) === FALLBACK_TAPE_APPLY_2
            push!(missing_ops, "tape_apply!(::$B, ::typeof($f), ::$E, ::$E, ::$E)")
        end
    end
    if which(tape_apply!, Tuple{B, typeof(^), E, E, Int}) === FALLBACK_TAPE_APPLY_2
        push!(missing_ops, "tape_apply!(::$B, ::typeof(^), ::$E, ::$E, ::Int)")
    end
    if which(tape_apply!, Tuple{B, typeof(op_sqr), S, E}) === FALLBACK_TAPE_APPLY_1
        push!(missing_ops, "tape_apply!(::$B, ::typeof(op_sqr), ::$S, ::$E)")
    end
    for (f, T1, T2, T3) in (
            (+, S, E, E), (+, E, S, E), (+, E, S, S),
            (*, S, E, E), (*, E, S, E), (*, E, S, S),
            (-, E, S, E), (-, E, E, S), (-, E, S, S),
        )
        if which(tape_apply!, Tuple{B, typeof(f), T1, T2, T3}) === FALLBACK_TAPE_APPLY_2
            push!(missing_ops, "tape_apply!(::$B, ::typeof($f), ::$T1, ::$T2, ::$T3)")
        end
    end
    isempty(missing_ops) || error(
        "$B is missing required tape backend methods:\n  " * join(missing_ops, "\n  "),
    )
    return nothing
end

# `reset_tape!` replaces the backend, tape, and scratch buffers (for example when
# changing working precision), so those fields are not `const`.
"""
    InPlaceInterpreter(backend::AbstractTapeBackend, seq::InstructionSequence)

Run the straight-line program `seq` in place over a mutable tape and scratch elements
allocated by `backend` via [`allocate_tape`](@ref) and [`allocate_element`](@ref). Program
constants are loaded into the tape with [`tape_constant!`](@ref). Evaluate with
[`execute!`](@ref) or [`execute_jacobian!`](@ref), and replace the backing buffers for a
new backend state with [`reset_tape!`](@ref).
"""
mutable struct InPlaceInterpreter{B <: AbstractTapeBackend, V <: AbstractVector, S}
    backend::B
    const sequence::InstructionSequence
    const runs::Vector{ExecRunT}
    tape::V
    scratch::S
end

function load_inplace_constants!(
        backend::AbstractTapeBackend, t::AbstractVector, seq::InstructionSequence,
    )::Nothing
    @inbounds for (i, k) in enumerate(seq.constants_range)
        tape_constant!(backend, t[k], seq.constants[i], constant_exact(seq, i))
    end
    return nothing
end

function InPlaceInterpreter(
        backend::B, seq::InstructionSequence,
    ) where {B <: AbstractTapeBackend}
    n = seq.tape_space_needed
    t = allocate_tape(backend, n)
    length(t) >= n || throw_execute_size("tape", length(t), n)
    scratch = (allocate_element(backend), allocate_element(backend))
    load_inplace_constants!(backend, t, seq)
    runs = compile_exec_runs(seq.instructions)
    return InPlaceInterpreter{B, typeof(t), typeof(scratch)}(backend, seq, runs, t, scratch)
end

Base.length(I::InPlaceInterpreter)::Int = length(I.sequence)

function Base.show(io::IO, I::InPlaceInterpreter{B, V}) where {B, V}
    return print(io, "InPlaceInterpreter{", B, ", ", V, "} for ", length(I), " instructions")
end

"""
    reset_tape!(I::InPlaceInterpreter{B}, backend::B) -> I

Replace `I`'s backend, reallocate its tape and scratch buffers via [`allocate_tape`](@ref)
and [`allocate_element`](@ref), and reload its program constants with
[`tape_constant!`](@ref).
"""
function reset_tape!(
        I::InPlaceInterpreter{B, V, S}, backend::B,
    )::InPlaceInterpreter{B, V, S} where {B <: AbstractTapeBackend, V <: AbstractVector, S}
    n = I.sequence.tape_space_needed
    t = allocate_tape(backend, n)::V
    length(t) >= n || throw_execute_size("tape", length(t), n)
    scratch = (allocate_element(backend), allocate_element(backend))::S
    I.backend = backend
    I.tape = t
    I.scratch = scratch
    load_inplace_constants!(I.backend, I.tape, I.sequence)
    return I
end

function check_inplace_inputs(
        seq::InstructionSequence, x::AbstractArray, np::Int,
    )::Nothing
    nx = length(seq.variables_range)
    length(x) == nx || throw_execute_size("x", length(x), nx)
    np == length(seq.parameters_range) ||
        throw_execute_size("p", np, length(seq.parameters_range))
    return nothing
end

function check_inplace_u(seq::InstructionSequence, u::AbstractArray)::Nothing
    length(u) >= seq.output_dim || throw_execute_size("u", length(u), seq.output_dim)
    return nothing
end

function check_inplace_U(seq::InstructionSequence, U::AbstractMatrix)::Nothing
    size(U, 1) >= seq.output_dim || throw_execute_size("U rows", size(U, 1), seq.output_dim)
    nx = length(seq.variables_range)
    size(U, 2) >= nx || throw_execute_size("U columns", size(U, 2), nx)
    return nothing
end

Base.@propagate_inbounds function load_inplace_inputs!(
        I::InPlaceInterpreter, x::AbstractArray,
    )::Nothing
    b = I.backend
    t = I.tape
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        tape_set!(b, t[k], x[i])
    end
    return nothing
end

Base.@propagate_inbounds function load_inplace_inputs!(
        I::InPlaceInterpreter, x::AbstractArray, p::AbstractArray,
    )::Nothing
    b = I.backend
    t = I.tape
    @inbounds for (i, k) in enumerate(I.sequence.parameters_range)
        tape_set!(b, t[k], p[i])
    end
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        tape_set!(b, t[k], x[i])
    end
    return nothing
end

Base.@propagate_inbounds function extract_inplace_u!(
        u::AbstractArray, I::InPlaceInterpreter,
    )::Nothing
    seq = I.sequence
    b = I.backend
    t = I.tape
    if !seq.all_u_assigned
        @inbounds for i in 1:seq.output_dim
            tape_set!(b, u[i], zero(ComplexF64))
        end
    end
    @inbounds for (i, k) in seq.u_assignments
        tape_set!(b, u[i], t[k])
    end
    return nothing
end

Base.@propagate_inbounds function extract_inplace_U!(
        U::AbstractMatrix, I::InPlaceInterpreter,
    )::Nothing
    seq = I.sequence
    b = I.backend
    t = I.tape
    if !seq.all_U_assigned
        m = seq.output_dim
        n = length(seq.variables_range)
        @inbounds for c in 1:n, r in 1:m
            tape_set!(b, U[r, c], zero(ComplexF64))
        end
    end
    @inbounds for a in seq.U_assignments
        tape_set!(b, U[a.row, a.col], t[a.slot])
    end
    return nothing
end

Base.@propagate_inbounds function execute!(
        u::AbstractArray, I::InPlaceInterpreter, x::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, 0)
        check_inplace_u(I.sequence, u)
    end
    load_inplace_inputs!(I, x)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_u!(u, I)
    return u
end

Base.@propagate_inbounds function execute!(
        u::AbstractArray, I::InPlaceInterpreter, x::AbstractArray, p::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, length(p))
        check_inplace_u(I.sequence, u)
    end
    load_inplace_inputs!(I, x, p)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_u!(u, I)
    return u
end

"""
    execute_jacobian!(U, I::InPlaceInterpreter, x[, p]) -> U

Evaluate only the Jacobian of the program of `I` (built from a Jacobian instruction
sequence) at the variables `x` and parameters `p` into `U`. Argument sizes are checked
unless the call is marked `@inbounds`.
"""
Base.@propagate_inbounds function execute_jacobian!(
        U::AbstractMatrix, I::InPlaceInterpreter, x::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, 0)
        check_inplace_U(I.sequence, U)
    end
    load_inplace_inputs!(I, x)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_U!(U, I)
    return U
end

Base.@propagate_inbounds function execute_jacobian!(
        U::AbstractMatrix, I::InPlaceInterpreter, x::AbstractArray, p::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, length(p))
        check_inplace_U(I.sequence, U)
    end
    load_inplace_inputs!(I, x, p)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_U!(U, I)
    return U
end

Base.@propagate_inbounds function execute!(
        u::AbstractArray, U::AbstractMatrix, I::InPlaceInterpreter, x::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, 0)
        check_inplace_u(I.sequence, u)
        check_inplace_U(I.sequence, U)
    end
    load_inplace_inputs!(I, x)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_U!(U, I)
    extract_inplace_u!(u, I)
    return u
end

Base.@propagate_inbounds function execute!(
        u::AbstractArray, U::AbstractMatrix, I::InPlaceInterpreter,
        x::AbstractArray, p::AbstractArray,
    )
    @boundscheck begin
        check_inplace_inputs(I.sequence, x, length(p))
        check_inplace_u(I.sequence, u)
        check_inplace_U(I.sequence, U)
    end
    load_inplace_inputs!(I, x, p)
    @inbounds execute_inplace_instructions!(
        I.backend, I.tape, I.sequence.instructions, I.runs, I.scratch,
    )
    extract_inplace_U!(U, I)
    extract_inplace_u!(u, I)
    return u
end
