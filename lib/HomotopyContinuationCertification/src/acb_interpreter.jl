# Arb balls carry their own precision and mutate in place, which the value-semantics
# `Interpreter{V}` cannot express, so this loop dispatches to in-place `Arblib.*!` ops.

Base.@propagate_inbounds function acb_op_cb!(t, x, m)
    Arblib.sqr!(m[1], x)
    return Arblib.mul!(t, m[1], x)
end
Base.@propagate_inbounds acb_op_cos!(t, x, m) = Arblib.cos!(t, x)
Base.@propagate_inbounds acb_op_inv!(t, x, m) = Arblib.inv!(t, x)
Base.@propagate_inbounds acb_op_neg!(t, x, m) = Arblib.neg!(t, x)
Base.@propagate_inbounds acb_op_sin!(t, x, m) = Arblib.sin!(t, x)
Base.@propagate_inbounds acb_op_sqr!(t, x, m) = Arblib.sqr!(t, x)

# A ball meeting a branch cut breaks the Krawczyk hypotheses, so reject it as the
# `IComplex{Float64}` operations do. Arb answers on a narrow straddling ball.
acb_on_negative_axis(x::Arblib.AcbOrRef)::Bool =
    Arblib.contains_negative(Arblib.realref(x)) &&
    Arblib.contains_zero(Arblib.imagref(x))

function acb_on_inverse_trig_cut(x::Arblib.AcbOrRef)::Bool
    Arblib.contains_zero(Arblib.imagref(x)) || return false
    re = Arblib.realref(x)
    return Arblib.ubound(re) > 1 || Arblib.lbound(re) < -1
end

function acb_on_atan_cut(x::Arblib.AcbOrRef)::Bool
    Arblib.contains_zero(Arblib.realref(x)) || return false
    im = Arblib.imagref(x)
    return Arblib.ubound(im) >= 1 || Arblib.lbound(im) <= -1
end

Base.@propagate_inbounds acb_op_sqrt!(t, x::Arblib.AcbOrRef, m) =
    acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.sqrt!(t, x)
Base.@propagate_inbounds acb_op_identity!(t, x, m) = Arblib.set!(t, x)
Base.@propagate_inbounds acb_op_exp!(t, x, m) = Arblib.exp!(t, x)
Base.@propagate_inbounds acb_op_log!(t, x::Arblib.AcbOrRef, m) =
    acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.log!(t, x)
Base.@propagate_inbounds acb_op_sinh!(t, x, m) = Arblib.sinh!(t, x)
Base.@propagate_inbounds acb_op_cosh!(t, x, m) = Arblib.cosh!(t, x)
Base.@propagate_inbounds acb_op_tan!(t, x, m) = Arblib.tan!(t, x)
Base.@propagate_inbounds acb_op_tanh!(t, x, m) = Arblib.tanh!(t, x)
Base.@propagate_inbounds acb_op_asin!(t, x::Arblib.AcbOrRef, m) =
    acb_on_inverse_trig_cut(x) ? Arblib.indeterminate!(t) : Arblib.asin!(t, x)
Base.@propagate_inbounds acb_op_acos!(t, x::Arblib.AcbOrRef, m) =
    acb_on_inverse_trig_cut(x) ? Arblib.indeterminate!(t) : Arblib.acos!(t, x)
Base.@propagate_inbounds acb_op_atan!(t, x::Arblib.AcbOrRef, m) =
    acb_on_atan_cut(x) ? Arblib.indeterminate!(t) : Arblib.atan!(t, x)

Base.@propagate_inbounds acb_op_add!(t, x, y, m) = Arblib.add!(t, x, y)
Base.@propagate_inbounds acb_op_mul!(t, x, y, m) = Arblib.mul!(t, x, y)
Base.@propagate_inbounds acb_op_sub!(t, x, y, m) = Arblib.sub!(t, x, y)
Base.@propagate_inbounds acb_op_pow_int!(t, x, k, m) = Arblib.pow!(t, x, convert(Int, k))
Base.@propagate_inbounds acb_op_pow!(t, x::Arblib.AcbOrRef, y, m) =
    acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.pow!(t, x, y)

Base.@propagate_inbounds function acb_op_add3!(t, x, y, z, m)
    Arblib.add!(m[1], x, y)
    return Arblib.add!(t, m[1], z)
end
Base.@propagate_inbounds function acb_op_mul3!(t, x, y, z, m)
    Arblib.mul!(m[1], x, y)
    return Arblib.mul!(t, m[1], z)
end
Base.@propagate_inbounds function acb_op_muladd!(t, x, y, z, m)
    Arblib.mul!(m[1], x, y)
    return Arblib.add!(t, m[1], z)
end
Base.@propagate_inbounds function acb_op_mulsub!(t, x, y, z, m)
    Arblib.mul!(m[1], x, y)
    return Arblib.sub!(t, m[1], z)
end
Base.@propagate_inbounds function acb_op_submul!(t, x, y, z, m)
    Arblib.mul!(m[1], x, y)
    return Arblib.sub!(t, z, m[1])
end

Base.@propagate_inbounds function acb_op_add4!(t, x, y, z, w, m)
    Arblib.add!(m[1], x, y)
    Arblib.add!(m[2], z, w)
    return Arblib.add!(t, m[1], m[2])
end
Base.@propagate_inbounds function acb_op_mul4!(t, x, y, z, w, m)
    Arblib.mul!(m[1], x, y)
    Arblib.mul!(m[2], z, w)
    return Arblib.mul!(t, m[1], m[2])
end
Base.@propagate_inbounds function acb_op_mulmuladd!(t, x, y, z, w, m)
    Arblib.mul!(m[1], x, y)
    Arblib.mul!(m[2], z, w)
    return Arblib.add!(t, m[1], m[2])
end
Base.@propagate_inbounds function acb_op_mulmulsub!(t, x, y, z, w, m)
    Arblib.mul!(m[1], x, y)
    Arblib.mul!(m[2], z, w)
    return Arblib.sub!(t, m[1], m[2])
end

acb_op_call(op::OpType.T)::Symbol = Symbol(:acb_, op_call(op), :!)

acb_arm(op::OpType.T, operands::Vector{Any})::Expr =
    :(@inbounds $(Expr(:call, acb_op_call(op), :(tape[instr.output]), operands..., :m)))

let arms = generate_run_arms(acb_arm, ExecRun)
    @eval Base.@propagate_inbounds function execute_acb_instructions!(
            tape::AcbRefVector,
            instructions::Vector{Instruction},
            runs::Vector{ExecRunT},
            m::Tuple{Arblib.Acb, Arblib.Acb},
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

# `setprecision!` updates the tape and scratch balls to a new working precision, so
# neither field can be `const`.
"""
    AcbInterpreter(sequence::InstructionSequence; prec = 128)

Executes the instruction sequence of a system (as `instruction_sequences(F)` returns
it) in Arb ball arithmetic at precision `prec` bits, so that every value is an
enclosure of the exact one. An operation that Arb answers only with a discontinuous
enclosure, such as a function evaluated on a ball that crosses its branch cut,
returns a non-finite ball.
"""
mutable struct AcbInterpreter
    const sequence::InstructionSequence
    const runs::Vector{ExecRunT}
    tape::AcbRefVector
    scratch::Tuple{Arblib.Acb, Arblib.Acb}
end

function Base.show(io::IO, I::AcbInterpreter)
    return print(io, "AcbInterpreter for ", length(I.sequence), " instructions")
end

# An interval tape encloses the exact constant, so that it evaluates the system as given.
tape_constant(::Type{IComplexF64}, ::ComplexF64, exact::Complex{Rational{BigInt}}) =
    IComplexF64(exact)

function set_exact!(z::AcbRef, val::Complex{Rational{BigInt}})::AcbRef
    set_exact!(Arblib.realref(z), real(val))
    set_exact!(Arblib.imagref(z), imag(val))
    return z
end

function set_exact!(x::ArbRef, val::Rational{BigInt})::ArbRef
    Arblib.set!(x, numerator(val))
    return Arblib.div!(x, x, Arblib.Arb(denominator(val); prec = precision(x)))
end

function AcbInterpreter(seq::InstructionSequence; prec::Int = 128)
    runs = compile_exec_runs(seq.instructions)
    tape = AcbRefVector(seq.tape_space_needed; prec = prec)
    @inbounds for (i, k) in enumerate(seq.constants_range)
        set_exact!(tape[k], seq.exact_constants[i])
    end
    scratch = (Arblib.Acb(; prec = prec), Arblib.Acb(; prec = prec))
    return AcbInterpreter(seq, runs, tape, scratch)
end

# The tape data is shared and only the precision view changes, so the constants are
# enclosed again at the new precision.
"""
    setprecision!(I::AcbInterpreter, prec::Int) -> AcbInterpreter

Set the working precision of `I` to `prec` bits.
"""
function setprecision!(I::AcbInterpreter, prec::Int)
    I.tape = Base.setprecision(I.tape, prec)
    I.scratch = (Arblib.Acb(; prec = prec), Arblib.Acb(; prec = prec))
    @inbounds for (i, k) in enumerate(I.sequence.constants_range)
        set_exact!(I.tape[k], I.sequence.exact_constants[i])
    end
    return I
end

Base.@propagate_inbounds function acb_load!(I::AcbInterpreter, x, p)::Nothing
    @inbounds for (i, k) in enumerate(I.sequence.parameters_range)
        Arblib.set!(I.tape[k], p[i])
    end
    @inbounds for (i, k) in enumerate(I.sequence.variables_range)
        Arblib.set!(I.tape[k], x[i])
    end
    return nothing
end

Base.@propagate_inbounds function acb_extract_u!(u, I::AcbInterpreter)::Nothing
    I.sequence.all_u_assigned || Arblib.zero!(u)
    @inbounds for (i, k) in I.sequence.u_assignments
        Arblib.set!(u[i], I.tape[k])
    end
    return nothing
end
Base.@propagate_inbounds function acb_extract_U!(U, I::AcbInterpreter)::Nothing
    I.sequence.all_U_assigned || Arblib.zero!(U)
    @inbounds for a in I.sequence.U_assignments
        Arblib.set!(U[a.row, a.col], I.tape[a.slot])
    end
    return nothing
end

"""
    acb_execute!(u, I::AcbInterpreter, x, p) -> u
    acb_execute!(u, U, I::AcbInterpreter, x, p) -> u

Enclose the values of the system of `I` at the variables `x` and parameters `p`, each
a vector of numbers or Arb balls, in `u`; with `U`, also its Jacobian, which needs `I`
built from the Jacobian sequence.
"""
Base.@propagate_inbounds function acb_execute!(
        u::AcbRefMatrix, I::AcbInterpreter, x, p,
    )
    acb_load!(I, x, p)
    execute_acb_instructions!(I.tape, I.sequence.instructions, I.runs, I.scratch)
    acb_extract_u!(u, I)
    return u
end

"""
    acb_execute_jacobian!(U, I::AcbInterpreter, x, p) -> U

Enclose the Jacobian of the system of `I`, built from the Jacobian sequence, at the
variables `x` and parameters `p` in `U`.
"""
Base.@propagate_inbounds function acb_execute_jacobian!(
        U::AcbRefMatrix, I::AcbInterpreter, x, p,
    )
    acb_load!(I, x, p)
    execute_acb_instructions!(I.tape, I.sequence.instructions, I.runs, I.scratch)
    acb_extract_U!(U, I)
    return U
end

Base.@propagate_inbounds function acb_execute!(
        u::AcbRefMatrix, U::AcbRefMatrix, I::AcbInterpreter, x, p,
    )
    acb_execute_jacobian!(U, I, x, p)
    acb_extract_u!(u, I)
    return u
end
