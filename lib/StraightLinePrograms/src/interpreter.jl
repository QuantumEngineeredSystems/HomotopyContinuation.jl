@eval @data ExecRun begin
    $(
        map(instances(OpType.T)) do op
            Expr(:struct, false, Symbol(op), Expr(:block, :(stop::Int32)))
        end...
    )
end

@doc """
    ExecRun

Sum type for run-length encoded opcode dispatch: one variant per [`OpType.T`](@ref),
carrying the inclusive end index `stop::Int32` of a contiguous run of instructions
sharing that opcode. Built by [`compile_exec_runs`](@ref).
""" ExecRun

const ExecRunT = typeof(ExecRun.OP_STOP(Int32(0)))

@doc """
    ExecRunT

Concrete sum-type representation of [`ExecRun`](@ref) variants stored in an
[`Interpreter`](@ref).
""" ExecRunT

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

"""
    compile_exec_runs(instructions::Vector{Instruction}) -> Vector{ExecRunT}

Group contiguous runs of [`Instruction`](@ref)s sharing the same [`OpType.T`](@ref)
into a run-length encoded dispatch schedule for [`Interpreter`](@ref).
"""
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
    generate_run_arms(arm_body, run_mod; use_memref = false, use_ptr = false) -> Vector{Expr}

The arms of a `Moshi.Match.@match` over an `ExecRun`, one per opcode, for
generating a run-length encoded execute loop over `instructions` from `i` to `stop`.
`arm_body(op, operands)` returns the expression executing `op` for `instr = instructions[i]`,
with `operands` given as `tape[inp[k]]` (or `memref_get(tref, inp[k])` when `use_memref`,
or `unsafe_load(tptr, inp[k])` when `use_ptr`) or `inp[k]` for an immediate operand.
"""
function generate_run_arms(
        arm_body::Function, run_mod; use_memref::Bool = false, use_ptr::Bool = false,
    )::Vector{Expr}
    mod_name = nameof(run_mod)
    return map(collect(instances(OpType.T))) do op
        pattern = Expr(:call, Expr(:., mod_name, QuoteNode(Symbol(op))), :stop)
        if op == OpType.OP_STOP
            return Expr(:call, :(=>), pattern, :(return nothing))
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

let
    function run_dispatch(
            arm_body::Function; use_memref::Bool = false, use_ptr::Bool = false,
        )::Expr
        branches = Tuple{Expr, Expr}[]
        for op in instances(OpType.T)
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
    voff = first(vr) - 1
    nv = length(vr)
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
    poff = first(pr) - 1
    np = length(pr)
    vr = I.sequence.variables_range
    voff = first(vr) - 1
    nv = length(vr)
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

Base.@propagate_inbounds function extract_u!(u::AbstractVector, I::Interpreter)::Nothing
    I.sequence.all_u_assigned || fill!(u, zero(eltype(u)))
    @inbounds for (i, k) in I.sequence.u_assignments
        u[i] = I.tape[k]
    end
    return nothing
end

Base.@propagate_inbounds function extract_u!(
        u::AbstractVector, I::Interpreter{Vector{T}},
    )::Nothing where {T}
    seq = I.sequence
    seq.all_u_assigned || fill!(u, zero(eltype(u)))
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
        U::AbstractMatrix, I::Interpreter{Vector{T}},
    )::Nothing where {T}
    seq = I.sequence
    seq.all_U_assigned || fill!(U, zero(eltype(U)))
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
    seq.all_u_assigned || fill!(u, zero(T))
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
    seq.all_u_assigned || fill!(u, zero(T))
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
        fill!(u_prev, zero(T))
        fill!(u_curr, zero(T))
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
