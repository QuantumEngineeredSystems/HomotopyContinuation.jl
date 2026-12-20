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
tape_constant(::Type{T}, rounded::ComplexF64, ::BigExactConstant) where {T} = convert(T, rounded)

const FastTapeScalar = Union{
    ComplexF64, ComplexDF64,
    TruncatedTaylorSeries{4, ComplexF64}, TruncatedTaylorSeries{4, ComplexDF64},
}

function create_tape(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector}
    T = eltype(V)
    tape = V(undef, seq.tape_space_needed)
    @inbounds for j in eachindex(tape)
        tape[j] = zero(T)
    end
    if T <: FastTapeScalar
        @inbounds for (i, k) in enumerate(seq.constants_range)
            tape[k] = convert(T, seq.constants[i])
        end
    else
        @inbounds for (i, k) in enumerate(seq.constants_range)
            tape[k] = tape_constant(T, seq.constants[i], constant_exact(seq, i))
        end
    end
    return tape
end

Interpreter(::Type{V}, seq::InstructionSequence) where {V <: AbstractVector} =
    Interpreter(V, seq, compile_exec_runs(seq.instructions))

Interpreter(
    ::Type{V}, seq::InstructionSequence, runs::Vector{ExecRunT},
) where {V <: AbstractVector} = Interpreter{V}(seq, runs, create_tape(V, seq))

@inline memref_get(r::GenericMemoryRef, i::Integer) =
    Core.memoryrefget(Core.memoryrefnew(r, Int(i), false), :not_atomic, false)
@inline memref_set!(r::GenericMemoryRef{<:Any, T}, val, i::Integer) where {T} =
    Core.memoryrefset!(Core.memoryrefnew(r, Int(i), false), convert(T, val), :not_atomic, false)

# Put the highest-frequency polynomial opcodes at the front of the `if/elseif` chain
# so `run_dispatch` hits them in 1-5 comparisons instead of scanning rare unary/transcendental ops.
const DISPATCH_HOT_OPS = (
    OpType.OP_MULMULADD,
    OpType.OP_MULADD,
    OpType.OP_MUL,
    OpType.OP_ADD,
    OpType.OP_MULMULSUB,
    OpType.OP_MULSUB,
    OpType.OP_SUBMUL,
    OpType.OP_SUB,
    OpType.OP_ADD4,
    OpType.OP_ADD3,
    OpType.OP_SQR,
    OpType.OP_MUL3,
    OpType.OP_MUL4,
    OpType.OP_NEG,
    OpType.OP_CB,
    OpType.OP_POW_INT,
    OpType.OP_INV,
    OpType.OP_STOP,
)

const DISPATCH_OP_ORDER = (
    DISPATCH_HOT_OPS...,
    (op for op in instances(OpType.T) if !(op in DISPATCH_HOT_OPS))...,
)

function run_dispatch(
        arm_body::Function; use_memref::Bool = false, use_ptr::Bool = false,
    )::Expr
    branches = Tuple{Expr, Expr}[]
    for op in DISPATCH_OP_ORDER
        variant = Expr(:., :ExecRun, QuoteNode(Symbol(op)))
        cond = :(isa_variant(run, $variant))
        if op == OpType.OP_STOP
            push!(branches, (cond, :(return nothing)))
            continue
        end
        args = Any[
            should_use_index_not_reference(op, k) ? :(inp[$k]) :
                (
                    use_ptr ? :(unsafe_load(tptr, inp[$k])) :
                    (use_memref ? :(memref_get(tref, inp[$k])) : :(tape[inp[$k]]))
                )
                for k in 1:arity(op)
        ]
        stmt = arm_body(op, args)
        fetch_instr = use_ptr ? :(instr = unsafe_load(iptr, i)) :
            (use_memref ? :(instr = memref_get(iref, i)) : :(instr = instructions[i]))
        body = quote
            stop = variant_getfield(run, $variant, 1)
            while i <= stop
                $fetch_instr
                inp = instr.input
                $stmt
                i += Int32(1)
            end
        end
        push!(branches, (cond, body))
    end
    return nested_ifs(branches, :(return nothing))
end

let
    disp_generic = run_dispatch() do op, args
        :(tape[instr.output] = $(Expr(:call, op_call(op), args...)))
    end
    disp_mem = run_dispatch(; use_memref = true) do op, args
        :(memref_set!(tref, $(Expr(:call, op_call(op), args...)), instr.output))
    end
    disp_ptr = run_dispatch(; use_ptr = true) do op, args
        :(unsafe_store!(tptr, $(Expr(:call, op_call(op), args...)), instr.output))
    end
    disp_l0 = run_dispatch(; use_ptr = true) do op, args
        fn_name = Symbol(:taylor_step_, op_call(op))
        :(unsafe_store!(tptr, $(Expr(:call, fn_name, :vK, :(Val(0)), Expr(:tuple), args...)), instr.output))
    end
    disp_lk = run_dispatch(; use_ptr = true) do op, args
        fn_name = Symbol(:taylor_step_, op_call(op))
        :(
            out = instr.output;
            unsafe_store!(tptr, $(Expr(:call, fn_name, :vK, :vL, :(unsafe_load(tptr, out)), args...)), out)
        )
    end

    @eval begin
        Base.@propagate_inbounds function execute_instructions!(
                tape::AbstractVector,
                instructions::Vector{Instruction},
                runs::Vector{ExecRunT},
            )::Nothing
            i = Int32(1)
            @inbounds for run in runs
                $disp_generic
            end
            return nothing
        end

        Base.@propagate_inbounds function execute_instructions_mem!(
                tref::GenericMemoryRef,
                iref::MemoryRef{Instruction},
                rref::MemoryRef{ExecRunT},
                nruns::Int,
            )::Nothing
            i = Int32(1)
            @inbounds for r_idx in 1:nruns
                run = memref_get(rref, r_idx)
                $disp_mem
            end
            return nothing
        end

        @inline function execute_instructions_ptr!(
                tptr::Ptr{T},
                iptr::Ptr{Instruction},
                rptr::Ptr{ExecRunT},
                nruns::Int,
            )::Nothing where {T}
            i = Int32(1)
            @inbounds for r_idx in 1:nruns
                run = unsafe_load(rptr, r_idx)
                $disp_ptr
            end
            return nothing
        end

        @noinline function execute_taylor_l0!(
                vK::Val{K},
                tape::Vector{TruncatedTaylorSeries{4, T}},
                instructions::Vector{Instruction},
                runs::Vector{ExecRunT},
            )::Nothing where {K, T <: Union{ComplexF64, ComplexDF64}}
            nruns = length(runs)
            GC.@preserve tape instructions runs begin
                tptr = pointer(tape)
                iptr = pointer(instructions)
                rptr = pointer(runs)
                i = Int32(1)
                @inbounds for r_idx in 1:nruns
                    run = unsafe_load(rptr, r_idx)
                    $disp_l0
                end
            end
            return nothing
        end

        @noinline function execute_incremental_taylor!(
                vK::Val{K},
                vL::Val{L},
                tape::Vector{TruncatedTaylorSeries{4, T}},
                instructions::Vector{Instruction},
                runs::Vector{ExecRunT},
            )::Nothing where {K, L, T <: Union{ComplexF64, ComplexDF64}}
            nruns = length(runs)
            GC.@preserve tape instructions runs begin
                tptr = pointer(tape)
                iptr = pointer(instructions)
                rptr = pointer(runs)
                i = Int32(1)
                @inbounds for r_idx in 1:nruns
                    run = unsafe_load(rptr, r_idx)
                    $disp_lk
                end
            end
            return nothing
        end
    end
end

Base.@propagate_inbounds function execute_instructions!(
        tape::Vector{T},
        instructions::Vector{Instruction},
        runs::Vector{ExecRunT},
    )::Nothing where {T}
    if isbitstype(T)
        nruns = length(runs)
        GC.@preserve tape instructions runs begin
            execute_instructions_ptr!(
                pointer(tape), pointer(instructions), pointer(runs), nruns,
            )
        end
        return nothing
    end
    return execute_instructions_mem!(
        tape.ref, instructions.ref, runs.ref, length(runs),
    )
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector,
    )::Nothing
    vr = I.sequence.variables_range
    voff = first(vr) - 1
    @inbounds for i in 1:length(vr)
        I.tape[voff + i] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter{Vector{T}}, x::AbstractVector,
    )::Nothing where {T}
    vr = I.sequence.variables_range
    nv = length(vr)
    nv == 0 && return nothing
    if isbitstype(T) && (x isa Vector{T} || x isa FSVec{T})
        copyto!(I.tape, first(vr), x, 1, nv)
        return nothing
    end
    voff = first(vr) - 1
    if isbitstype(T)
        tape = I.tape
        GC.@preserve tape begin
            tptr = pointer(tape)
            @inbounds for i in 1:nv
                unsafe_store!(tptr, x[i], voff + i)
            end
        end
        return nothing
    end
    tref = I.tape.ref
    @inbounds for i in 1:nv
        memref_set!(tref, x[i], voff + i)
    end
    return nothing
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter, x::AbstractVector, p::AbstractVector,
    )::Nothing
    pr = I.sequence.parameters_range
    poff = first(pr) - 1
    @inbounds for i in 1:length(pr)
        I.tape[poff + i] = p[i]
    end
    vr = I.sequence.variables_range
    voff = first(vr) - 1
    @inbounds for i in 1:length(vr)
        I.tape[voff + i] = x[i]
    end
    return nothing
end

Base.@propagate_inbounds function load_inputs!(
        I::Interpreter{Vector{T}}, x::AbstractVector, p::AbstractVector,
    )::Nothing where {T}
    pr = I.sequence.parameters_range
    np = length(pr)
    vr = I.sequence.variables_range
    nv = length(vr)
    if isbitstype(T) && (x isa Vector{T} || x isa FSVec{T}) && (p isa Vector{T} || p isa FSVec{T})
        np > 0 && copyto!(I.tape, first(pr), p, 1, np)
        nv > 0 && copyto!(I.tape, first(vr), x, 1, nv)
        return nothing
    end
    poff = first(pr) - 1
    voff = first(vr) - 1
    if isbitstype(T)
        tape = I.tape
        GC.@preserve tape begin
            tptr = pointer(tape)
            @inbounds for i in 1:np
                unsafe_store!(tptr, p[i], poff + i)
            end
            @inbounds for i in 1:nv
                unsafe_store!(tptr, x[i], voff + i)
            end
        end
        return nothing
    end
    tref = I.tape.ref
    @inbounds for i in 1:np
        memref_set!(tref, p[i], poff + i)
    end
    @inbounds for i in 1:nv
        memref_set!(tref, x[i], voff + i)
    end
    return nothing
end

@inline function zero_output_vec!(u::AbstractVector, m::Int)::Nothing
    z = zero(eltype(u))
    if length(u) == m
        fill!(u, z)
    else
        @inbounds for i in 1:m
            u[i] = z
        end
    end
    return nothing
end

@inline function zero_output_mat!(U::AbstractMatrix, m::Int, n::Int)::Nothing
    z = zero(eltype(U))
    if size(U, 1) == m && size(U, 2) == n
        fill!(U, z)
    else
        @inbounds for c in 1:n, r in 1:m
            U[r, c] = z
        end
    end
    return nothing
end

Base.@propagate_inbounds function extract_u!(u::AbstractVector, I::Interpreter)::Nothing
    I.sequence.all_u_assigned || zero_output_vec!(u, I.sequence.output_dim)
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k]
    end
    return nothing
end

Base.@propagate_inbounds function extract_u!(
        u::AbstractVector, I::Interpreter{Vector{T}},
    )::Nothing where {T}
    seq = I.sequence
    seq.all_u_assigned || zero_output_vec!(u, seq.output_dim)
    ua = seq.u_assignments
    nua = length(ua)
    if isbitstype(T)
        tape = I.tape
        GC.@preserve tape ua begin
            tptr = pointer(tape)
            uaptr = pointer(ua)
            @inbounds for idx in 1:nua
                i, k = unsafe_load(uaptr, idx)
                u[i] = unsafe_load(tptr, k)
            end
        end
        return nothing
    end
    tref = I.tape.ref
    uaref = ua.ref
    @inbounds for idx in 1:nua
        i, k = memref_get(uaref, idx)
        u[i] = memref_get(tref, k)
    end
    return nothing
end

Base.@propagate_inbounds function extract_U!(U::AbstractMatrix, I::Interpreter)::Nothing
    seq = I.sequence
    seq.all_U_assigned || zero_output_mat!(U, seq.output_dim, length(seq.variables_range))
    if IndexStyle(U) === IndexLinear() && size(U, 1) == seq.output_dim
        @inbounds for a in seq.U_assignments
            U[a.linear] = I.tape[a.slot]
        end
    else
        @inbounds for a in seq.U_assignments
            U[a.row, a.col] = I.tape[a.slot]
        end
    end
    return nothing
end

Base.@propagate_inbounds function extract_U!(
        U::AbstractMatrix, I::Interpreter{Vector{T}},
    )::Nothing where {T}
    seq = I.sequence
    seq.all_U_assigned || zero_output_mat!(U, seq.output_dim, length(seq.variables_range))
    Ua = seq.U_assignments
    nUa = length(Ua)
    if isbitstype(T)
        tape = I.tape
        GC.@preserve tape Ua begin
            tptr = pointer(tape)
            Uaptr = pointer(Ua)
            if IndexStyle(U) === IndexLinear() && size(U, 1) == seq.output_dim
                @inbounds for idx in 1:nUa
                    a = unsafe_load(Uaptr, idx)
                    U[a.linear] = unsafe_load(tptr, a.slot)
                end
            else
                @inbounds for idx in 1:nUa
                    a = unsafe_load(Uaptr, idx)
                    U[a.row, a.col] = unsafe_load(tptr, a.slot)
                end
            end
        end
        return nothing
    end
    tref = I.tape.ref
    Uaref = Ua.ref
    if IndexStyle(U) === IndexLinear() && size(U, 1) == seq.output_dim
        @inbounds for idx in 1:nUa
            a = memref_get(Uaref, idx)
            U[a.linear] = memref_get(tref, a.slot)
        end
    else
        @inbounds for idx in 1:nUa
            a = memref_get(Uaref, idx)
            U[a.row, a.col] = memref_get(tref, a.slot)
        end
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
    execute!(u, I, x[, p]) -> u
    execute!(u, U, I, x[, p]) -> u

Evaluate the program of an [`Interpreter`](@ref) or [`InPlaceInterpreter`](@ref) `I` at
the variables `x` and parameters `p` into `u`, and with a program that computes a Jacobian
also the Jacobian in `x` into `U`. A parameter-free program takes an empty `p`, or `p` may
be omitted. Argument sizes are checked unless the call is marked `@inbounds`.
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

@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, T}},
        seq::InstructionSequence,
        prev_order::Int,
        ::Bool,
        tx::TaylorVector{N, T},
        p::FSVec{P},
    )::Int where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    pmem = p.mem
    max_match = min(prev_order, K)
    GC.@preserve tape begin
        tptr = pointer(tape)
        if max_match < 0
            @inbounds for i in 1:nv
                unsafe_store!(tptr, pad_taylor4(tx[i]), voff + i)
            end
            @inbounds for i in 1:np
                unsafe_store!(tptr, TTS{4, T}(T(pmem[i])), poff + i)
            end
            return -1
        end
        @inbounds for i in 1:nv
            k = voff + i
            new_v = pad_taylor4(tx[i])
            if max_match >= 0
                max_match = shrink_match_order(unsafe_load(tptr, k), new_v, max_match, vK)
            end
            unsafe_store!(tptr, new_v, k)
        end
        @inbounds for i in 1:np
            k = poff + i
            new_p = TTS{4, T}(T(pmem[i]))
            if max_match >= 0
                max_match = shrink_match_order(unsafe_load(tptr, k), new_p, max_match, vK)
            end
            unsafe_store!(tptr, new_p, k)
        end
    end
    return max_match
end

@inline function load_taylor_inputs!(
        vK::Val{1},
        tape::Vector{TTS{4, T}},
        seq::InstructionSequence,
        prev_order::Int,
        affine_params::Bool,
        x::FSVec{T},
        tp::TaylorVector{2, P},
    )::Int where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    xmem = x.mem
    max_match = min(prev_order, 1)
    z = zero(T)
    GC.@preserve tape begin
        tptr = pointer(tape)
        if max_match < 0
            @inbounds for i in 1:nv
                unsafe_store!(tptr, TTS{4, T}((xmem[i], z, z, z)), voff + i)
            end
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        @inbounds for i in 1:nv
            k = voff + i
            new_v = TTS{4, T}((xmem[i], z, z, z))
            if max_match >= 0
                max_match = shrink_match_order(unsafe_load(tptr, k), new_v, max_match, vK)
            end
            unsafe_store!(tptr, new_v, k)
        end
        if max_match < 0
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        if affine_params
            @inbounds for i in 1:np
                k = poff + i
                p0_raw, p1_raw = tp[i].val
                p0, p1 = T(p0_raw), T(p1_raw)
                old = unsafe_load(tptr, k)
                c0 = old.val[1] !== p0
                c1 = old.val[2] !== p1
                if c0 | c1
                    max_match = ifelse(c0, -1, min(max_match, 0))
                    unsafe_store!(tptr, TTS{4, T}((p0, p1, z, z)), k)
                end
            end
        else
            @inbounds for i in 1:np
                k = poff + i
                new_p = pad_taylor4(T, tp[i])
                if max_match >= 0
                    max_match = shrink_match_order(unsafe_load(tptr, k), new_p, max_match, vK)
                end
                unsafe_store!(tptr, new_p, k)
            end
        end
    end
    return max_match
end

# Orders 2 and 3 of an affine parameter series `tp::TaylorVector{2}` are identically zero,
# so when the previous call on this tape also loaded affine parameters and `(p₀, p₁)` did
# not change, neither `max_match` nor the tape slot needs updating.
@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, T}},
        seq::InstructionSequence,
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, T},
        tp::TaylorVector{2, P},
    )::Int where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    max_match = min(prev_order, K)
    GC.@preserve tape begin
        tptr = pointer(tape)
        if max_match < 0
            @inbounds for i in 1:nv
                unsafe_store!(tptr, pad_taylor4(tx[i]), voff + i)
            end
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        @inbounds for i in 1:nv
            k = voff + i
            new_v = pad_taylor4(tx[i])
            if max_match >= 0
                max_match = shrink_match_order(unsafe_load(tptr, k), new_v, max_match, vK)
            end
            unsafe_store!(tptr, new_v, k)
        end
        if max_match < 0
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        if affine_params
            z = zero(T)
            @inbounds for i in 1:np
                k = poff + i
                p0_raw, p1_raw = tp[i].val
                p0, p1 = T(p0_raw), T(p1_raw)
                old = unsafe_load(tptr, k)
                c0 = old.val[1] !== p0
                c1 = old.val[2] !== p1
                if c0 | c1
                    max_match = ifelse(c0, -1, min(max_match, 0))
                    unsafe_store!(tptr, TTS{4, T}((p0, p1, z, z)), k)
                end
            end
        else
            @inbounds for i in 1:np
                k = poff + i
                new_p = pad_taylor4(T, tp[i])
                if max_match >= 0
                    max_match = shrink_match_order(unsafe_load(tptr, k), new_p, max_match, vK)
                end
                unsafe_store!(tptr, new_p, k)
            end
        end
    end
    return max_match
end

@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, T}},
        seq::InstructionSequence,
        prev_order::Int,
        ::Bool,
        tx::TaylorVector{N, T},
        tp::TaylorVector{M, P},
    )::Int where {K, N, M, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    max_match = min(prev_order, K)
    GC.@preserve tape begin
        tptr = pointer(tape)
        if max_match < 0
            @inbounds for i in 1:nv
                unsafe_store!(tptr, pad_taylor4(tx[i]), voff + i)
            end
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        @inbounds for i in 1:nv
            k = voff + i
            new_v = pad_taylor4(tx[i])
            if max_match >= 0
                max_match = shrink_match_order(unsafe_load(tptr, k), new_v, max_match, vK)
            end
            unsafe_store!(tptr, new_v, k)
        end
        if max_match < 0
            @inbounds for i in 1:np
                unsafe_store!(tptr, pad_taylor4(T, tp[i]), poff + i)
            end
            return -1
        end
        @inbounds for i in 1:np
            k = poff + i
            new_p = pad_taylor4(T, tp[i])
            old_p = unsafe_load(tptr, k)
            if old_p !== new_p
                max_match = shrink_match_order(old_p, new_p, max_match, vK)
                unsafe_store!(tptr, new_p, k)
            end
        end
    end
    return max_match
end

@inline function run_incremental_taylor!(
        vK::Val{1}, max_match::Int, I::Interpreter{Vector{TTS{4, T}}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    if max_match < 1
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@inline function run_incremental_taylor!(
        vK::Val{2}, max_match::Int, I::Interpreter{Vector{TTS{4, T}}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    if max_match < 0
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    elseif max_match <= 1
        execute_incremental_taylor!(vK, Val(1), I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@inline function run_incremental_taylor!(
        vK::Val{3}, max_match::Int, I::Interpreter{Vector{TTS{4, T}}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    if max_match < 1
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    elseif max_match <= 2
        execute_incremental_taylor!(vK, Val(2), I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@noinline function execute_taylor!(
        u::FSVec{T},
        vK::Val{1},
        I::Interpreter{Vector{TTS{4, T}}},
        prev_order::Int,
        affine_params::Bool,
        x::FSVec{T},
        tp::TaylorVector{2, P},
    )::Int where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    seq = I.sequence
    tape = I.tape
    max_match = load_taylor_inputs!(vK, tape, seq, prev_order, affine_params, x, tp)
    run_incremental_taylor!(vK, max_match, I)
    seq.all_u_assigned || zero_output_vec!(u, seq.output_dim)
    umem = u.mem
    ua = seq.u_assignments
    nua = length(ua)
    GC.@preserve tape ua begin
        tptr = pointer(tape)
        uaptr = pointer(ua)
        @inbounds for idx in 1:nua
            i, k = unsafe_load(uaptr, idx)
            umem[i] = unsafe_load(tptr, k).val[2]
        end
    end
    return 1
end

@noinline function execute_taylor!(
        u::FSVec{T},
        vK::Val{K},
        I::Interpreter{Vector{TTS{4, T}}},
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, T},
        p::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Int where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    seq = I.sequence
    tape = I.tape
    max_match = load_taylor_inputs!(vK, tape, seq, prev_order, affine_params, tx, p)
    run_incremental_taylor!(vK, max_match, I)
    seq.all_u_assigned || zero_output_vec!(u, seq.output_dim)
    umem = u.mem
    ua = seq.u_assignments
    nua = length(ua)
    GC.@preserve tape ua begin
        tptr = pointer(tape)
        uaptr = pointer(ua)
        @inbounds for idx in 1:nua
            i, k = unsafe_load(uaptr, idx)
            umem[i] = unsafe_load(tptr, k).val[K + 1]
        end
    end
    return K
end

@noinline function execute_taylor_pair!(
        u_prev::FSVec{T},
        u_curr::FSVec{T},
        vK::Val{K},
        I::Interpreter{Vector{TTS{4, T}}},
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, T},
        p::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Int where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    seq = I.sequence
    tape = I.tape
    max_match = load_taylor_inputs!(vK, tape, seq, prev_order, affine_params, tx, p)
    run_incremental_taylor!(vK, max_match, I)
    if !seq.all_u_assigned
        zero_output_vec!(u_prev, seq.output_dim)
        zero_output_vec!(u_curr, seq.output_dim)
    end
    upmem = u_prev.mem
    ucmem = u_curr.mem
    ua = seq.u_assignments
    nua = length(ua)
    GC.@preserve tape ua begin
        tptr = pointer(tape)
        uaptr = pointer(ua)
        @inbounds for idx in 1:nua
            i, k = unsafe_load(uaptr, idx)
            val = unsafe_load(tptr, k).val
            upmem[i] = val[K]
            ucmem[i] = val[K + 1]
        end
    end
    return K
end

@inline function read_split_slot(
        tape::AbstractMatrix, constants::AbstractVector, row::Int32, slot::Int32,
    )
    @inbounds return slot < Int32(0) ? constants[-slot] : tape[row, slot]
end

@inline function read_split_dual_slot(
        tape_v::AbstractMatrix, tape_d::AbstractMatrix, constants::AbstractVector,
        row::Int32, slot::Int32,
    )
    @inbounds if slot < Int32(0)
        return (constants[-slot], zero(eltype(tape_v)))
    else
        return (tape_v[row, slot], tape_d[row, slot])
    end
end

let
    branches = Tuple{Expr, Expr}[]
    dual_branches = Tuple{Expr, Expr}[]
    alg_branches = Tuple{Expr, Expr}[]
    alg_dual_branches = Tuple{Expr, Expr}[]
    for op in instances(OpType.T)
        op == OpType.OP_STOP && continue
        cond = :(op == $op)
        is_alg = is_algebraic_op(op)

        pargs = Any[
            should_use_index_not_reference(op, k) ? :(inp[$k]) :
                :(read_split_slot(tape, constants, row, inp[$k]))
                for k in 1:arity(op)
        ]
        body = quote
            for idx in start:stop
                a = args[idx]
                inp = a.input
                tape[row, a.output] = $(Expr(:call, op_call(op), pargs...))
            end
        end
        push!(branches, (cond, body))
        is_alg && push!(alg_branches, (cond, body))

        dsetup = Expr[]
        dargs = Any[]
        for k in 1:arity(op)
            if should_use_index_not_reference(op, k)
                push!(dargs, :(inp[$k]))
            else
                vsym = Symbol(:v_, k)
                dsym = Symbol(:d_, k)
                push!(
                    dsetup,
                    :(($vsym, $dsym) = read_split_dual_slot(tape_v, tape_d, constants, row, inp[$k])),
                )
                push!(dargs, vsym)
                push!(dargs, dsym)
            end
        end
        dual_fn = Symbol(:dual_, op_call(op))
        dbody = quote
            for idx in start:stop
                a = args[idx]
                inp = a.input
                $(dsetup...)
                v, d = $(Expr(:call, dual_fn, dargs...))
                tape_v[row, a.output] = v
                tape_d[row, a.output] = d
            end
        end
        push!(dual_branches, (cond, dbody))
        is_alg && push!(alg_dual_branches, (cond, dbody))
    end
    noop = Expr(:block, nothing)
    dispatch = nested_ifs(branches, noop)
    dual_dispatch = nested_ifs(dual_branches, noop)
    alg_dispatch = nested_ifs(alg_branches, noop)
    alg_dual_dispatch = nested_ifs(alg_dual_branches, noop)
    @eval begin
        """
            execute_runs_soa!(tape, constants, row::Int32, args, runs, n_runs::Int32)

        Execute run-length encoded [`DeviceInstructionArgs`](@ref) runs for lane `row`
        against a 2D structure-of-arrays mutable `tape[row, slot]` and a shared read-only
        `constants` table (addressed by negative slot indices).
        """
        @inline function execute_runs_soa!(
                tape::AbstractMatrix, constants::AbstractVector, row::Int32,
                args::AbstractVector{DeviceInstructionArgs},
                runs::AbstractVector{DeviceRun}, n_runs::Int32,
            )::Nothing
            start = Int32(1)
            @inbounds for r_idx in Int32(1):n_runs
                run = runs[r_idx]
                op = run.op
                stop = run.stop
                $dispatch
                start = stop + Int32(1)
            end
            return nothing
        end

        """
            execute_runs_dual_soa!(tape_v, tape_d, constants, row::Int32, args, runs, n_runs::Int32)

        Execute run-length encoded [`DeviceInstructionArgs`](@ref) runs in first-order
        forward mode for lane `row` against paired 2D structure-of-arrays mutable tapes
        `tape_v[row, slot]` (primal) and `tape_d[row, slot]` (directional derivative) plus
        a shared read-only `constants` table (with zero derivative).
        """
        @inline function execute_runs_dual_soa!(
                tape_v::AbstractMatrix, tape_d::AbstractMatrix, constants::AbstractVector,
                row::Int32, args::AbstractVector{DeviceInstructionArgs},
                runs::AbstractVector{DeviceRun}, n_runs::Int32,
            )::Nothing
            start = Int32(1)
            @inbounds for r_idx in Int32(1):n_runs
                run = runs[r_idx]
                op = run.op
                stop = run.stop
                $dual_dispatch
                start = stop + Int32(1)
            end
            return nothing
        end

        """
            execute_runs_alg_soa!(tape, constants, row::Int32, args, runs, n_runs::Int32)

        Algebraic-only variant of [`execute_runs_soa!`](@ref) restricted to opcodes for
        which [`is_algebraic_op`](@ref) is `true`.
        """
        @inline function execute_runs_alg_soa!(
                tape::AbstractMatrix, constants::AbstractVector, row::Int32,
                args::AbstractVector{DeviceInstructionArgs},
                runs::AbstractVector{DeviceRun}, n_runs::Int32,
            )::Nothing
            start = Int32(1)
            @inbounds for r_idx in Int32(1):n_runs
                run = runs[r_idx]
                op = run.op
                stop = run.stop
                $alg_dispatch
                start = stop + Int32(1)
            end
            return nothing
        end

        """
            execute_runs_alg_dual_soa!(tape_v, tape_d, constants, row::Int32, args, runs, n_runs::Int32)

        Algebraic-only variant of [`execute_runs_dual_soa!`](@ref) restricted to opcodes
        for which [`is_algebraic_op`](@ref) is `true`.
        """
        @inline function execute_runs_alg_dual_soa!(
                tape_v::AbstractMatrix, tape_d::AbstractMatrix, constants::AbstractVector,
                row::Int32, args::AbstractVector{DeviceInstructionArgs},
                runs::AbstractVector{DeviceRun}, n_runs::Int32,
            )::Nothing
            start = Int32(1)
            @inbounds for r_idx in Int32(1):n_runs
                run = runs[r_idx]
                op = run.op
                stop = run.stop
                $alg_dual_dispatch
                start = stop + Int32(1)
            end
            return nothing
        end
    end
end
