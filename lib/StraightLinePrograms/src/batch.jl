# 4-wide SIMD multi-path tape interpreter driving the same `InstructionSequence` and
# `ExecRunT` schedule as `Interpreter`. Each `ComplexVec4` stores 4 real and 4 imaginary
# `Float64` lanes in two `NTuple{4, Float64}`s, lowering to 256-bit AVX2 vector ops.

struct ComplexVec4
    re::NTuple{4, Float64}
    im::NTuple{4, Float64}
end

@inline ComplexVec4(z::ComplexF64) = ComplexVec4(
    (real(z), real(z), real(z), real(z)),
    (imag(z), imag(z), imag(z), imag(z)),
)
@inline Base.zero(::Type{ComplexVec4}) =
    ComplexVec4((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
@inline Base.one(::Type{ComplexVec4}) =
    ComplexVec4((1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0))

@inline function map_lanes(f::F, a::ComplexVec4)::ComplexVec4 where {F}
    z1 = f(ComplexF64(a.re[1], a.im[1]))
    z2 = f(ComplexF64(a.re[2], a.im[2]))
    z3 = f(ComplexF64(a.re[3], a.im[3]))
    z4 = f(ComplexF64(a.re[4], a.im[4]))
    return ComplexVec4(
        (real(z1), real(z2), real(z3), real(z4)),
        (imag(z1), imag(z2), imag(z3), imag(z4)),
    )
end

@inline function map_lanes2(f::F, a::ComplexVec4, b::ComplexVec4)::ComplexVec4 where {F}
    z1 = f(ComplexF64(a.re[1], a.im[1]), ComplexF64(b.re[1], b.im[1]))
    z2 = f(ComplexF64(a.re[2], a.im[2]), ComplexF64(b.re[2], b.im[2]))
    z3 = f(ComplexF64(a.re[3], a.im[3]), ComplexF64(b.re[3], b.im[3]))
    z4 = f(ComplexF64(a.re[4], a.im[4]), ComplexF64(b.re[4], b.im[4]))
    return ComplexVec4(
        (real(z1), real(z2), real(z3), real(z4)),
        (imag(z1), imag(z2), imag(z3), imag(z4)),
    )
end

@inline batch_op_identity(a::ComplexVec4) = a
@inline batch_op_neg(a::ComplexVec4) = ComplexVec4(
    (-a.re[1], -a.re[2], -a.re[3], -a.re[4]),
    (-a.im[1], -a.im[2], -a.im[3], -a.im[4]),
)
@inline batch_op_add(a::ComplexVec4, b::ComplexVec4) = ComplexVec4(
    (a.re[1] + b.re[1], a.re[2] + b.re[2], a.re[3] + b.re[3], a.re[4] + b.re[4]),
    (a.im[1] + b.im[1], a.im[2] + b.im[2], a.im[3] + b.im[3], a.im[4] + b.im[4]),
)
@inline batch_op_sub(a::ComplexVec4, b::ComplexVec4) = ComplexVec4(
    (a.re[1] - b.re[1], a.re[2] - b.re[2], a.re[3] - b.re[3], a.re[4] - b.re[4]),
    (a.im[1] - b.im[1], a.im[2] - b.im[2], a.im[3] - b.im[3], a.im[4] - b.im[4]),
)
@inline batch_op_add3(a::ComplexVec4, b::ComplexVec4, c::ComplexVec4) =
    batch_op_add(batch_op_add(a, b), c)
@inline batch_op_add4(a::ComplexVec4, b::ComplexVec4, c::ComplexVec4, d::ComplexVec4) =
    batch_op_add(batch_op_add(a, b), batch_op_add(c, d))

@inline function batch_op_mul(a::ComplexVec4, b::ComplexVec4)::ComplexVec4
    return ComplexVec4(
        (
            muladd(a.re[1], b.re[1], -(a.im[1] * b.im[1])),
            muladd(a.re[2], b.re[2], -(a.im[2] * b.im[2])),
            muladd(a.re[3], b.re[3], -(a.im[3] * b.im[3])),
            muladd(a.re[4], b.re[4], -(a.im[4] * b.im[4])),
        ),
        (
            muladd(a.re[1], b.im[1], a.im[1] * b.re[1]),
            muladd(a.re[2], b.im[2], a.im[2] * b.re[2]),
            muladd(a.re[3], b.im[3], a.im[3] * b.re[3]),
            muladd(a.re[4], b.im[4], a.im[4] * b.re[4]),
        ),
    )
end

@inline batch_op_mul3(a::ComplexVec4, b::ComplexVec4, c::ComplexVec4) =
    batch_op_mul(batch_op_mul(a, b), c)
@inline batch_op_mul4(a::ComplexVec4, b::ComplexVec4, c::ComplexVec4, d::ComplexVec4) =
    batch_op_mul(batch_op_mul(a, b), batch_op_mul(c, d))

@inline function batch_op_sqr(a::ComplexVec4)::ComplexVec4
    return ComplexVec4(
        (
            (a.re[1] + a.im[1]) * (a.re[1] - a.im[1]),
            (a.re[2] + a.im[2]) * (a.re[2] - a.im[2]),
            (a.re[3] + a.im[3]) * (a.re[3] - a.im[3]),
            (a.re[4] + a.im[4]) * (a.re[4] - a.im[4]),
        ),
        (
            (a.re[1] + a.re[1]) * a.im[1],
            (a.re[2] + a.re[2]) * a.im[2],
            (a.re[3] + a.re[3]) * a.im[3],
            (a.re[4] + a.re[4]) * a.im[4],
        ),
    )
end

@inline batch_op_cb(a::ComplexVec4) = batch_op_mul(batch_op_sqr(a), a)

@inline function batch_op_muladd(
        a::ComplexVec4, b::ComplexVec4, c::ComplexVec4,
    )::ComplexVec4
    return ComplexVec4(
        (
            muladd(a.re[1], b.re[1], muladd(-a.im[1], b.im[1], c.re[1])),
            muladd(a.re[2], b.re[2], muladd(-a.im[2], b.im[2], c.re[2])),
            muladd(a.re[3], b.re[3], muladd(-a.im[3], b.im[3], c.re[3])),
            muladd(a.re[4], b.re[4], muladd(-a.im[4], b.im[4], c.re[4])),
        ),
        (
            muladd(a.re[1], b.im[1], muladd(a.im[1], b.re[1], c.im[1])),
            muladd(a.re[2], b.im[2], muladd(a.im[2], b.re[2], c.im[2])),
            muladd(a.re[3], b.im[3], muladd(a.im[3], b.re[3], c.im[3])),
            muladd(a.re[4], b.im[4], muladd(a.im[4], b.re[4], c.im[4])),
        ),
    )
end

@inline function batch_op_mulsub(
        a::ComplexVec4, b::ComplexVec4, c::ComplexVec4,
    )::ComplexVec4
    return ComplexVec4(
        (
            muladd(a.re[1], b.re[1], muladd(-a.im[1], b.im[1], -c.re[1])),
            muladd(a.re[2], b.re[2], muladd(-a.im[2], b.im[2], -c.re[2])),
            muladd(a.re[3], b.re[3], muladd(-a.im[3], b.im[3], -c.re[3])),
            muladd(a.re[4], b.re[4], muladd(-a.im[4], b.im[4], -c.re[4])),
        ),
        (
            muladd(a.re[1], b.im[1], muladd(a.im[1], b.re[1], -c.im[1])),
            muladd(a.re[2], b.im[2], muladd(a.im[2], b.re[2], -c.im[2])),
            muladd(a.re[3], b.im[3], muladd(a.im[3], b.re[3], -c.im[3])),
            muladd(a.re[4], b.im[4], muladd(a.im[4], b.re[4], -c.im[4])),
        ),
    )
end

@inline function batch_op_submul(
        a::ComplexVec4, b::ComplexVec4, c::ComplexVec4,
    )::ComplexVec4
    return ComplexVec4(
        (
            muladd(-a.re[1], b.re[1], muladd(a.im[1], b.im[1], c.re[1])),
            muladd(-a.re[2], b.re[2], muladd(a.im[2], b.im[2], c.re[2])),
            muladd(-a.re[3], b.re[3], muladd(a.im[3], b.im[3], c.re[3])),
            muladd(-a.re[4], b.re[4], muladd(a.im[4], b.im[4], c.re[4])),
        ),
        (
            muladd(-a.re[1], b.im[1], muladd(-a.im[1], b.re[1], c.im[1])),
            muladd(-a.re[2], b.im[2], muladd(-a.im[2], b.re[2], c.im[2])),
            muladd(-a.re[3], b.im[3], muladd(-a.im[3], b.re[3], c.im[3])),
            muladd(-a.re[4], b.im[4], muladd(-a.im[4], b.re[4], c.im[4])),
        ),
    )
end

@inline function batch_op_mulmuladd(
        a::ComplexVec4, b::ComplexVec4, c::ComplexVec4, d::ComplexVec4,
    )::ComplexVec4
    return batch_op_muladd(a, b, batch_op_mul(c, d))
end

@inline function batch_op_mulmulsub(
        a::ComplexVec4, b::ComplexVec4, c::ComplexVec4, d::ComplexVec4,
    )::ComplexVec4
    return batch_op_submul(c, d, batch_op_mul(a, b))
end

@inline batch_op_inv(a::ComplexVec4) = map_lanes(op_inv, a)
@inline batch_op_sqrt(a::ComplexVec4) = map_lanes(op_sqrt, a)
@inline batch_op_sin(a::ComplexVec4) = map_lanes(op_sin, a)
@inline batch_op_cos(a::ComplexVec4) = map_lanes(op_cos, a)
@inline batch_op_tan(a::ComplexVec4) = map_lanes(op_tan, a)
@inline batch_op_asin(a::ComplexVec4) = map_lanes(op_asin, a)
@inline batch_op_acos(a::ComplexVec4) = map_lanes(op_acos, a)
@inline batch_op_atan(a::ComplexVec4) = map_lanes(op_atan, a)
@inline batch_op_sinh(a::ComplexVec4) = map_lanes(op_sinh, a)
@inline batch_op_cosh(a::ComplexVec4) = map_lanes(op_cosh, a)
@inline batch_op_tanh(a::ComplexVec4) = map_lanes(op_tanh, a)
@inline batch_op_exp(a::ComplexVec4) = map_lanes(op_exp, a)
@inline batch_op_log(a::ComplexVec4) = map_lanes(op_log, a)
@inline batch_op_pow(a::ComplexVec4, b::ComplexVec4) = map_lanes2(op_pow, a, b)

@inline function batch_op_pow_int_pos(x::ComplexVec4, k::Int)::ComplexVec4
    k == 1 && return x
    k == 2 && return batch_op_sqr(x)
    k == 3 && return batch_op_cb(x)
    b = x
    t = trailing_zeros(k) + 1
    k >>= t
    while (t -= 1) > 0
        b = batch_op_sqr(b)
    end
    y = b
    while k > 0
        t = trailing_zeros(k) + 1
        k >>= t
        while (t -= 1) >= 0
            b = batch_op_sqr(b)
        end
        y = batch_op_mul(y, b)
    end
    return y
end

@inline function batch_op_pow_int(x::ComplexVec4, n::Int32)::ComplexVec4
    n == Int32(0) && return one(ComplexVec4)
    n > Int32(0) && return batch_op_pow_int_pos(x, Int(n))
    return batch_op_inv(batch_op_pow_int_pos(x, -Int(n)))
end

"""
    BatchInterpreter(seq::InstructionSequence)

A 4-wide SIMD tape interpreter that evaluates `seq` simultaneously at up to 4 `ComplexF64`
input points using [`execute_batch!`](@ref). Uses hardware FMA (`muladd`) and balanced
4-ary grouping, so results agree with scalar [`Interpreter`](@ref) to floating-point
accuracy rather than bit-for-bit. The tape is mutable task-local state.
"""
struct BatchInterpreter
    sequence::InstructionSequence
    runs::Vector{ExecRunT}
    tape::Vector{ComplexVec4}
end

function Base.show(io::IO, I::BatchInterpreter)
    print(io, "BatchInterpreter($(length(I.sequence)) instructions)")
    return nothing
end

function BatchInterpreter(
        seq::InstructionSequence, runs::Vector{ExecRunT} = compile_exec_runs(seq.instructions),
    )::BatchInterpreter
    tape = Vector{ComplexVec4}(undef, seq.tape_space_needed)
    z = zero(ComplexVec4)
    @inbounds for j in eachindex(tape)
        tape[j] = z
    end
    @inbounds for (i, k) in enumerate(seq.constants_range)
        tape[k] = ComplexVec4(seq.constants[i])
    end
    return BatchInterpreter(seq, runs, tape)
end

let
    branches = Tuple{Expr, Expr}[]
    for op in DISPATCH_OP_ORDER
        variant = Expr(:., :ExecRun, QuoteNode(Symbol(op)))
        cond = :(isa_variant(run, $variant))
        if op == OpType.OP_STOP
            push!(branches, (cond, :(return nothing)))
            continue
        end
        args = Any[
            should_use_index_not_reference(op, k) ? :(inp[$k]) : :(unsafe_load(tptr, inp[$k]))
                for k in 1:arity(op)
        ]
        fn_name = Symbol(:batch_, op_call(op))
        body = quote
            stop = variant_getfield(run, $variant, 1)
            while i <= stop
                instr = unsafe_load(iptr, i)
                inp = instr.input
                unsafe_store!(tptr, $(Expr(:call, fn_name, args...)), instr.output)
                i += Int32(1)
            end
        end
        push!(branches, (cond, body))
    end
    disp_batch = nested_ifs(branches, :(return nothing))

    @eval @noinline function execute_batch_instructions!(
            tape::Vector{ComplexVec4},
            instructions::Vector{Instruction},
            runs::Vector{ExecRunT},
        )::Nothing
        nruns = length(runs)
        GC.@preserve tape instructions runs begin
            tptr = pointer(tape)
            iptr = pointer(instructions)
            rptr = pointer(runs)
            i = Int32(1)
            @inbounds for r_idx in 1:nruns
                run = unsafe_load(rptr, r_idx)
                $disp_batch
            end
        end
        return nothing
    end
end

@inline function load_batch_col!(
        tape::Vector{ComplexVec4}, offset::Int, X::AbstractMatrix{ComplexF64},
        nrows::Int, nlanes::Int,
    )::Nothing
    @inbounds for i in 1:nrows
        z1 = X[i, 1]
        z2 = nlanes >= 2 ? X[i, 2] : z1
        z3 = nlanes >= 3 ? X[i, 3] : z1
        z4 = nlanes >= 4 ? X[i, 4] : z1
        tape[offset + i] = ComplexVec4(
            (real(z1), real(z2), real(z3), real(z4)),
            (imag(z1), imag(z2), imag(z3), imag(z4)),
        )
    end
    return nothing
end

@inline function load_batch_shared_params!(
        tape::Vector{ComplexVec4}, seq::InstructionSequence, p::AbstractVector{ComplexF64},
    )::Nothing
    pr = seq.parameters_range
    poff = first(pr) - 1
    @inbounds for i in 1:length(pr)
        tape[poff + i] = ComplexVec4(p[i])
    end
    return nothing
end

@inline function extract_batch_u!(
        u::AbstractMatrix{ComplexF64}, I::BatchInterpreter, nlanes::Int,
    )::Nothing
    seq = I.sequence
    if !seq.all_u_assigned
        z = zero(ComplexF64)
        @inbounds for l in 1:nlanes, i in 1:seq.output_dim
            u[i, l] = z
        end
    end
    tape = I.tape
    @inbounds for (i, k) in seq.u_assignments
        v = tape[k]
        u[i, 1] = ComplexF64(v.re[1], v.im[1])
        nlanes >= 2 && (u[i, 2] = ComplexF64(v.re[2], v.im[2]))
        nlanes >= 3 && (u[i, 3] = ComplexF64(v.re[3], v.im[3]))
        nlanes >= 4 && (u[i, 4] = ComplexF64(v.re[4], v.im[4]))
    end
    return nothing
end

@inline function extract_batch_U!(
        U::AbstractArray{ComplexF64, 3}, I::BatchInterpreter, nlanes::Int,
    )::Nothing
    seq = I.sequence
    if !seq.all_U_assigned
        z = zero(ComplexF64)
        m = seq.output_dim
        nx = length(seq.variables_range)
        @inbounds for l in 1:nlanes, c in 1:nx, r in 1:m
            U[r, c, l] = z
        end
    end
    tape = I.tape
    @inbounds for a in seq.U_assignments
        v = tape[a.slot]
        r = Int(a.row)
        c = Int(a.col)
        U[r, c, 1] = ComplexF64(v.re[1], v.im[1])
        nlanes >= 2 && (U[r, c, 2] = ComplexF64(v.re[2], v.im[2]))
        nlanes >= 3 && (U[r, c, 3] = ComplexF64(v.re[3], v.im[3]))
        nlanes >= 4 && (U[r, c, 4] = ComplexF64(v.re[4], v.im[4]))
    end
    return nothing
end

@noinline throw_batch_width(nlanes::Int) =
    throw(DimensionMismatch(lazy"batch width must be in 1:4, got $nlanes"))

function check_batch_inputs(
        u::AbstractMatrix{ComplexF64}, I::BatchInterpreter,
        X::AbstractMatrix{ComplexF64}, np::Int,
    )::Int
    Base.require_one_based_indexing(u, X)
    seq = I.sequence
    nlanes = size(X, 2)
    (1 <= nlanes <= 4) || throw_batch_width(nlanes)
    nx = length(seq.variables_range)
    size(X, 1) == nx || throw_execute_size("X rows", size(X, 1), nx)
    np == length(seq.parameters_range) ||
        throw_execute_size("p", np, length(seq.parameters_range))
    size(u, 1) >= seq.output_dim || throw_execute_size("u rows", size(u, 1), seq.output_dim)
    size(u, 2) >= nlanes || throw_execute_size("u columns", size(u, 2), nlanes)
    return nlanes
end

"""
    execute_batch!(u, I::BatchInterpreter, X[, p])
    execute_batch!(u, U, I::BatchInterpreter, X[, p])

Evaluate the program of `I` simultaneously on the `k in 1:4` column vectors of `X`
(`n x k`), writing values into the columns of `u` (`m x k`) and, when `U` (`m x n x k`)
is given, the Jacobians into the slices `U[:, :, l]`. `p` may be omitted for a
parameter-free program, a shared parameter vector, or a parameter matrix (`nparams x k`).
Evaluates with hardware FMA and balanced 4-ary grouping, matching scalar [`execute!`](@ref)
to floating-point accuracy rather than bit-for-bit.
"""
function execute_batch!(
        u::AbstractMatrix{ComplexF64}, I::BatchInterpreter, X::AbstractMatrix{ComplexF64},
    )
    nlanes = check_batch_inputs(u, I, X, 0)
    vr = I.sequence.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, I.sequence.instructions, I.runs)
    extract_batch_u!(u, I, nlanes)
    return u
end

function execute_batch!(
        u::AbstractMatrix{ComplexF64}, I::BatchInterpreter,
        X::AbstractMatrix{ComplexF64}, p::AbstractVector{ComplexF64},
    )
    Base.require_one_based_indexing(p)
    nlanes = check_batch_inputs(u, I, X, length(p))
    load_batch_shared_params!(I.tape, I.sequence, p)
    vr = I.sequence.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, I.sequence.instructions, I.runs)
    extract_batch_u!(u, I, nlanes)
    return u
end

function execute_batch!(
        u::AbstractMatrix{ComplexF64}, I::BatchInterpreter,
        X::AbstractMatrix{ComplexF64}, P::AbstractMatrix{ComplexF64},
    )
    Base.require_one_based_indexing(P)
    nlanes = check_batch_inputs(u, I, X, size(P, 1))
    size(P, 2) >= nlanes || throw_execute_size("P columns", size(P, 2), nlanes)
    pr = I.sequence.parameters_range
    load_batch_col!(I.tape, first(pr) - 1, P, length(pr), nlanes)
    vr = I.sequence.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, I.sequence.instructions, I.runs)
    extract_batch_u!(u, I, nlanes)
    return u
end

function execute_batch!(
        u::AbstractMatrix{ComplexF64}, U::AbstractArray{ComplexF64, 3},
        I::BatchInterpreter, X::AbstractMatrix{ComplexF64},
    )
    Base.require_one_based_indexing(U)
    nlanes = check_batch_inputs(u, I, X, 0)
    seq = I.sequence
    size(U, 1) >= seq.output_dim || throw_execute_size("U rows", size(U, 1), seq.output_dim)
    size(U, 2) >= length(seq.variables_range) ||
        throw_execute_size("U columns", size(U, 2), length(seq.variables_range))
    size(U, 3) >= nlanes || throw_execute_size("U slices", size(U, 3), nlanes)
    vr = seq.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, seq.instructions, I.runs)
    extract_batch_U!(U, I, nlanes)
    extract_batch_u!(u, I, nlanes)
    return u
end

function execute_batch!(
        u::AbstractMatrix{ComplexF64}, U::AbstractArray{ComplexF64, 3},
        I::BatchInterpreter, X::AbstractMatrix{ComplexF64}, p::AbstractVector{ComplexF64},
    )
    Base.require_one_based_indexing(U, p)
    nlanes = check_batch_inputs(u, I, X, length(p))
    seq = I.sequence
    size(U, 1) >= seq.output_dim || throw_execute_size("U rows", size(U, 1), seq.output_dim)
    size(U, 2) >= length(seq.variables_range) ||
        throw_execute_size("U columns", size(U, 2), length(seq.variables_range))
    size(U, 3) >= nlanes || throw_execute_size("U slices", size(U, 3), nlanes)
    load_batch_shared_params!(I.tape, seq, p)
    vr = seq.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, seq.instructions, I.runs)
    extract_batch_U!(U, I, nlanes)
    extract_batch_u!(u, I, nlanes)
    return u
end

function execute_batch!(
        u::AbstractMatrix{ComplexF64}, U::AbstractArray{ComplexF64, 3},
        I::BatchInterpreter, X::AbstractMatrix{ComplexF64}, P::AbstractMatrix{ComplexF64},
    )
    Base.require_one_based_indexing(U, P)
    nlanes = check_batch_inputs(u, I, X, size(P, 1))
    seq = I.sequence
    size(P, 2) >= nlanes || throw_execute_size("P columns", size(P, 2), nlanes)
    size(U, 1) >= seq.output_dim || throw_execute_size("U rows", size(U, 1), seq.output_dim)
    size(U, 2) >= length(seq.variables_range) ||
        throw_execute_size("U columns", size(U, 2), length(seq.variables_range))
    size(U, 3) >= nlanes || throw_execute_size("U slices", size(U, 3), nlanes)
    pr = seq.parameters_range
    load_batch_col!(I.tape, first(pr) - 1, P, length(pr), nlanes)
    vr = seq.variables_range
    load_batch_col!(I.tape, first(vr) - 1, X, length(vr), nlanes)
    execute_batch_instructions!(I.tape, seq.instructions, I.runs)
    extract_batch_U!(U, I, nlanes)
    extract_batch_u!(u, I, nlanes)
    return u
end
