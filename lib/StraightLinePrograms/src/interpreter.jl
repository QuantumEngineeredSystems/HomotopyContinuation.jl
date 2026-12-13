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
tape_constant(::Type{T}, rounded::ComplexF64, ::BigExactConstant) where {T} = convert(T, rounded)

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

@inline memref_get(r::GenericMemoryRef, i::Integer) =
    Core.memoryrefget(Core.memoryrefnew(r, Int(i), false), :not_atomic, false)
@inline memref_set!(r::GenericMemoryRef{<:Any, T}, val, i::Integer) where {T} =
    Core.memoryrefset!(Core.memoryrefnew(r, Int(i), false), convert(T, val), :not_atomic, false)

"""
    generate_run_arms(arm_body, run_mod; use_memref = false) -> Vector{Expr}

The arms of a `Moshi.Match.@match` over an `ExecRun`, one per opcode, for
generating a run-length encoded execute loop over `instructions` from `i` to `stop`.
`arm_body(op, operands)` returns the expression executing `op` for `instr = instructions[i]`,
with `operands` given as `tape[inp[k]]` (or `memref_get(tref, inp[k])` when `use_memref`)
or `inp[k]` for an immediate operand.
"""
function generate_run_arms(
        arm_body::Function, run_mod; use_memref::Bool = false,
    )::Vector{Expr}
    mod_name = nameof(run_mod)
    return map(collect(instances(OpType.T))) do op
        pattern = Expr(:call, Expr(:., mod_name, QuoteNode(Symbol(op))), :stop)
        if op == OpType.OP_STOP
            return Expr(:call, :(=>), pattern, :(return nothing))
        end
        args = Any[
            should_use_index_not_reference(op, k) ? :(inp[$k]) :
                (use_memref ? :(memref_get(tref, inp[$k])) : :(tape[inp[$k]]))
                for k in 1:arity(op)
        ]
        stmt = arm_body(op, args)
        fetch_instr = use_memref ? :(instr = memref_get(iref, i)) : :(instr = instructions[i])
        body = quote
            while i <= stop
                $fetch_instr
                inp = instr.input
                $stmt
                i += Int32(1)
            end
        end
        return Expr(:call, :(=>), pattern, body)
    end
end

function generate_run_arms(fn_prefix::String)::Vector{Expr}
    return generate_run_arms(ExecRun) do op, args
        fn_name = Symbol(fn_prefix, op_call(op))
        :(tape[instr.output] = $(Expr(:call, fn_name, args...)))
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

let arms = generate_run_arms(ExecRun; use_memref = true) do op, args
        fn_name = Symbol("", op_call(op))
        :(memref_set!(tref, $(Expr(:call, fn_name, args...)), instr.output))
    end
    @eval Base.@propagate_inbounds function execute_instructions_mem!(
            tref::GenericMemoryRef,
            iref::MemoryRef{Instruction},
            rref::MemoryRef{ExecRunT},
            nruns::Int,
        )::Nothing
        i = Int32(1)
        @inbounds for r_idx in 1:nruns
            run = memref_get(rref, r_idx)
            @match run begin
                $(arms...)
            end
        end
        return nothing
    end
end

Base.@propagate_inbounds function execute_instructions!(
        tape::Vector,
        instructions::Vector{Instruction},
        runs::Vector{ExecRunT},
    )::Nothing
    return execute_instructions_mem!(
        tape.ref, instructions.ref, runs.ref, length(runs),
    )
end

let
    arms_l0 = generate_run_arms(ExecRun; use_memref = true) do op, args
        fn_name = Symbol(:taylor_step_, op_call(op))
        :(memref_set!(tref, $(Expr(:call, fn_name, :vK, :(Val(0)), Expr(:tuple), args...)), instr.output))
    end
    arms_lk = generate_run_arms(ExecRun; use_memref = true) do op, args
        fn_name = Symbol(:taylor_step_, op_call(op))
        :(
            out = instr.output;
            memref_set!(tref, $(Expr(:call, fn_name, :vK, :vL, :(memref_get(tref, out)), args...)), out)
        )
    end
    @eval begin
        @noinline function execute_taylor_l0!(
                vK::Val{K},
                tape::Vector{TruncatedTaylorSeries{4, ComplexF64}},
                instructions::Vector{Instruction},
                runs::Vector{ExecRunT},
            )::Nothing where {K}
            tref = tape.ref
            iref = instructions.ref
            rref = runs.ref
            nruns = length(runs)
            i = Int32(1)
            @inbounds for r_idx in 1:nruns
                run = memref_get(rref, r_idx)
                @match run begin
                    $(arms_l0...)
                end
            end
            return nothing
        end

        @noinline function execute_incremental_taylor!(
                vK::Val{K},
                vL::Val{L},
                tape::Vector{TruncatedTaylorSeries{4, ComplexF64}},
                instructions::Vector{Instruction},
                runs::Vector{ExecRunT},
            )::Nothing where {K, L}
            tref = tape.ref
            iref = instructions.ref
            rref = runs.ref
            nruns = length(runs)
            i = Int32(1)
            @inbounds for r_idx in 1:nruns
                run = memref_get(rref, r_idx)
                @match run begin
                    $(arms_lk...)
                end
            end
            return nothing
        end
    end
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
        I::Interpreter{<:Vector}, x::AbstractVector,
    )::Nothing
    tref = I.tape.ref
    vr = I.sequence.variables_range
    voff = first(vr) - 1
    @inbounds for i in 1:length(vr)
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
        I::Interpreter{<:Vector}, x::AbstractVector, p::AbstractVector,
    )::Nothing
    tref = I.tape.ref
    pr = I.sequence.parameters_range
    poff = first(pr) - 1
    @inbounds for i in 1:length(pr)
        memref_set!(tref, p[i], poff + i)
    end
    vr = I.sequence.variables_range
    voff = first(vr) - 1
    @inbounds for i in 1:length(vr)
        memref_set!(tref, x[i], voff + i)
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

Base.@propagate_inbounds function extract_u!(
        u::AbstractVector, I::Interpreter{<:Vector},
    )::Nothing
    seq = I.sequence
    seq.all_u_assigned || fill!(u, zero(eltype(u)))
    tref = I.tape.ref
    uaref = seq.u_assignments.ref
    nua = length(seq.u_assignments)
    @inbounds for idx in 1:nua
        i, k = memref_get(uaref, idx)
        u[i] = memref_get(tref, k)
    end
    return nothing
end

Base.@propagate_inbounds function extract_U!(U::AbstractMatrix, I::Interpreter)::Nothing
    seq = I.sequence
    seq.all_U_assigned || fill!(U, zero(eltype(U)))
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
        U::AbstractMatrix, I::Interpreter{<:Vector},
    )::Nothing
    seq = I.sequence
    seq.all_U_assigned || fill!(U, zero(eltype(U)))
    tref = I.tape.ref
    Uaref = seq.U_assignments.ref
    nUa = length(seq.U_assignments)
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

@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, ComplexF64}},
        seq::InstructionSequence,
        prev_order::Int,
        ::Bool,
        tx::TaylorVector{N, ComplexF64},
        p::FSVec{ComplexF64},
    )::Int where {K, N}
    tref = tape.ref
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    pmem = p.mem
    max_match = min(prev_order, K)
    if max_match < 0
        @inbounds for i in 1:nv
            memref_set!(tref, pad_taylor4(tx[i]), voff + i)
        end
        @inbounds for i in 1:np
            memref_set!(tref, TTS{4, ComplexF64}(pmem[i]), poff + i)
        end
        return -1
    end
    @inbounds for i in 1:nv
        k = voff + i
        new_v = pad_taylor4(tx[i])
        if max_match >= 0
            max_match = shrink_match_order(memref_get(tref, k), new_v, max_match, vK)
        end
        memref_set!(tref, new_v, k)
    end
    @inbounds for i in 1:np
        k = poff + i
        new_p = TTS{4, ComplexF64}(pmem[i])
        if max_match >= 0
            max_match = shrink_match_order(memref_get(tref, k), new_p, max_match, vK)
        end
        memref_set!(tref, new_p, k)
    end
    return max_match
end

# Orders 2 and 3 of an affine parameter series `tp::TaylorVector{2}` are identically zero,
# so when the previous call on this tape also loaded affine parameters and `(p₀, p₁)` did
# not change, neither `max_match` nor the 64-byte tape slot needs updating.
@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, ComplexF64}},
        seq::InstructionSequence,
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, ComplexF64},
        tp::TaylorVector{2, ComplexF64},
    )::Int where {K, N}
    tref = tape.ref
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    max_match = min(prev_order, K)
    if max_match < 0
        @inbounds for i in 1:nv
            memref_set!(tref, pad_taylor4(tx[i]), voff + i)
        end
        @inbounds for i in 1:np
            memref_set!(tref, pad_taylor4(tp[i]), poff + i)
        end
        return -1
    end
    @inbounds for i in 1:nv
        k = voff + i
        new_v = pad_taylor4(tx[i])
        if max_match >= 0
            max_match = shrink_match_order(memref_get(tref, k), new_v, max_match, vK)
        end
        memref_set!(tref, new_v, k)
    end
    if max_match < 0
        @inbounds for i in 1:np
            memref_set!(tref, pad_taylor4(tp[i]), poff + i)
        end
        return -1
    end
    if affine_params
        z = zero(ComplexF64)
        @inbounds for i in 1:np
            k = poff + i
            p0, p1 = tp[i].val
            old = memref_get(tref, k)
            c0 = old.val[1] !== p0
            c1 = old.val[2] !== p1
            if c0 | c1
                max_match = ifelse(c0, -1, min(max_match, 0))
                memref_set!(tref, TTS{4, ComplexF64}((p0, p1, z, z)), k)
            end
        end
    else
        @inbounds for i in 1:np
            k = poff + i
            new_p = pad_taylor4(tp[i])
            if max_match >= 0
                max_match = shrink_match_order(memref_get(tref, k), new_p, max_match, vK)
            end
            memref_set!(tref, new_p, k)
        end
    end
    return max_match
end

@inline function load_taylor_inputs!(
        vK::Val{K},
        tape::Vector{TTS{4, ComplexF64}},
        seq::InstructionSequence,
        prev_order::Int,
        ::Bool,
        tx::TaylorVector{N, ComplexF64},
        tp::TaylorVector{M, ComplexF64},
    )::Int where {K, N, M}
    tref = tape.ref
    vr = seq.variables_range
    voff = first(vr) - 1
    nv = length(vr)
    pr = seq.parameters_range
    poff = first(pr) - 1
    np = length(pr)
    max_match = min(prev_order, K)
    if max_match < 0
        @inbounds for i in 1:nv
            memref_set!(tref, pad_taylor4(tx[i]), voff + i)
        end
        @inbounds for i in 1:np
            memref_set!(tref, pad_taylor4(tp[i]), poff + i)
        end
        return -1
    end
    @inbounds for i in 1:nv
        k = voff + i
        new_v = pad_taylor4(tx[i])
        if max_match >= 0
            max_match = shrink_match_order(memref_get(tref, k), new_v, max_match, vK)
        end
        memref_set!(tref, new_v, k)
    end
    @inbounds for i in 1:np
        k = poff + i
        new_p = pad_taylor4(tp[i])
        if max_match >= 0
            max_match = shrink_match_order(memref_get(tref, k), new_p, max_match, vK)
        end
        memref_set!(tref, new_p, k)
    end
    return max_match
end

@inline function run_incremental_taylor!(
        vK::Val{1}, max_match::Int, I::Interpreter{Vector{TTS{4, ComplexF64}}},
    )::Nothing
    if max_match < 0
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 0
        execute_incremental_taylor!(vK, Val(1), I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@inline function run_incremental_taylor!(
        vK::Val{2}, max_match::Int, I::Interpreter{Vector{TTS{4, ComplexF64}}},
    )::Nothing
    if max_match < 0
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 0
        execute_incremental_taylor!(vK, Val(1), I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 1
        execute_incremental_taylor!(vK, Val(2), I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@inline function run_incremental_taylor!(
        vK::Val{3}, max_match::Int, I::Interpreter{Vector{TTS{4, ComplexF64}}},
    )::Nothing
    if max_match < 0
        execute_taylor_l0!(vK, I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 0
        execute_incremental_taylor!(vK, Val(1), I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 1
        execute_incremental_taylor!(vK, Val(2), I.tape, I.sequence.instructions, I.runs)
    elseif max_match == 2
        execute_incremental_taylor!(vK, Val(3), I.tape, I.sequence.instructions, I.runs)
    end
    return nothing
end

@noinline function execute_taylor!(
        u::FSVec{ComplexF64},
        vK::Val{K},
        I::Interpreter{Vector{TTS{4, ComplexF64}}},
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Int where {K, N}
    seq = I.sequence
    max_match = load_taylor_inputs!(vK, I.tape, seq, prev_order, affine_params, tx, p)
    run_incremental_taylor!(vK, max_match, I)
    seq.all_u_assigned || fill!(u, zero(ComplexF64))
    umem = u.mem
    tref = I.tape.ref
    uaref = seq.u_assignments.ref
    nua = length(seq.u_assignments)
    @inbounds for idx in 1:nua
        i, k = memref_get(uaref, idx)
        umem[i] = memref_get(tref, k).val[K + 1]
    end
    return K
end

@noinline function execute_taylor_pair!(
        u_prev::FSVec{ComplexF64},
        u_curr::FSVec{ComplexF64},
        vK::Val{K},
        I::Interpreter{Vector{TTS{4, ComplexF64}}},
        prev_order::Int,
        affine_params::Bool,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Int where {K, N}
    seq = I.sequence
    max_match = load_taylor_inputs!(vK, I.tape, seq, prev_order, affine_params, tx, p)
    run_incremental_taylor!(vK, max_match, I)
    if !seq.all_u_assigned
        fill!(u_prev, zero(ComplexF64))
        fill!(u_curr, zero(ComplexF64))
    end
    upmem = u_prev.mem
    ucmem = u_curr.mem
    tref = I.tape.ref
    uaref = seq.u_assignments.ref
    nua = length(seq.u_assignments)
    @inbounds for idx in 1:nua
        i, k = memref_get(uaref, idx)
        val = memref_get(tref, k).val
        upmem[i] = val[K]
        ucmem[i] = val[K + 1]
    end
    return K
end
