# Arb balls carry their own precision and mutate in place, so certification drives
# `InPlaceInterpreter` through `AcbBackend` and `Arblib.*!` kernels.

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

function set_exact!(z::AcbRef, val::Complex{Rational{BigInt}})::AcbRef
    set_exact!(Arblib.realref(z), real(val))
    set_exact!(Arblib.imagref(z), imag(val))
    return z
end

function set_exact!(x::ArbRef, val::Rational{BigInt})::ArbRef
    Arblib.set!(x, numerator(val))
    return Arblib.div!(x, x, Arblib.Arb(denominator(val); prec = precision(x)))
end

struct AcbBackend <: AbstractTapeBackend end

@inline tape_set!(::AcbBackend, t::Arblib.AcbOrRef, x) = Arblib.set!(t, x)
@inline tape_constant!(
    ::AcbBackend, t::AcbRef, ::ComplexF64, exact::Complex{Rational{BigInt}},
) = set_exact!(t, exact)
@inline tape_zero!(::AcbBackend, dst) = Arblib.zero!(dst)

@inline tape_apply!(::AcbBackend, ::typeof(-), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.neg!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(inv), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.inv!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(op_sqr), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.sqr!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(sqrt), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.sqrt!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(sin), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.sin!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(cos), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.cos!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(tan), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.tan!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(asin), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    acb_on_inverse_trig_cut(x) ? Arblib.indeterminate!(t) : Arblib.asin!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(acos), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    acb_on_inverse_trig_cut(x) ? Arblib.indeterminate!(t) : Arblib.acos!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(atan), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    acb_on_atan_cut(x) ? Arblib.indeterminate!(t) : Arblib.atan!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(sinh), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.sinh!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(cosh), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.cosh!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(tanh), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.tanh!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(exp), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    Arblib.exp!(t, x)
@inline tape_apply!(::AcbBackend, ::typeof(log), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef) =
    acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.log!(t, x)

@inline tape_apply!(
    ::AcbBackend, ::typeof(+), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef, y::Arblib.AcbOrRef,
) = Arblib.add!(t, x, y)
@inline tape_apply!(
    ::AcbBackend, ::typeof(-), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef, y::Arblib.AcbOrRef,
) = Arblib.sub!(t, x, y)
@inline tape_apply!(
    ::AcbBackend, ::typeof(*), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef, y::Arblib.AcbOrRef,
) = Arblib.mul!(t, x, y)
@inline tape_apply!(
    ::AcbBackend, ::typeof(^), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef, k::Int,
) = Arblib.pow!(t, x, k)
@inline tape_apply!(
    ::AcbBackend, ::typeof(^), t::Arblib.AcbOrRef, x::Arblib.AcbOrRef, y::Arblib.AcbOrRef,
) = acb_on_negative_axis(x) ? Arblib.indeterminate!(t) : Arblib.pow!(t, x, y)

check_tape_backend(AcbBackend, AcbRef, Arblib.Acb)

"""
    AcbInterpreter(sequence::InstructionSequence; prec = 128)

Executes the instruction sequence of a system (as `instruction_sequences(F)` returns
it) in Arb ball arithmetic at precision `prec` bits, so that every value is an
enclosure of the exact one. An operation that Arb answers only with a discontinuous
enclosure, such as a function evaluated on a ball that crosses its branch cut,
returns a non-finite ball.
"""
struct AcbInterpreter
    inner::InPlaceInterpreter{AcbBackend, AcbRefVector, Tuple{Arblib.Acb, Arblib.Acb}}
end

function Base.show(io::IO, I::AcbInterpreter)
    return print(io, "AcbInterpreter for ", length(I.inner), " instructions")
end

# An interval tape encloses the exact constant, so that it evaluates the system as given.
tape_constant(::Type{IComplexF64}, ::ComplexF64, exact::Complex{Rational{BigInt}}) =
    IComplexF64(exact)

function AcbInterpreter(seq::InstructionSequence; prec::Int = 128)
    t = AcbRefVector(tape_length(seq); prec = prec)
    scratch = (Arblib.Acb(; prec = prec), Arblib.Acb(; prec = prec))
    return AcbInterpreter(InPlaceInterpreter(AcbBackend(), seq, t, scratch))
end

# The tape data is shared and only the precision view changes, so the constants are
# enclosed again at the new precision.
"""
    setprecision!(I::AcbInterpreter, prec::Int) -> AcbInterpreter

Set the working precision of `I` to `prec` bits.
"""
function setprecision!(I::AcbInterpreter, prec::Int)
    new_tape = Base.setprecision(tape(I.inner), prec)
    new_scratch = (Arblib.Acb(; prec = prec), Arblib.Acb(; prec = prec))
    reset_tape!(I.inner, new_tape, new_scratch)
    return I
end

"""
    acb_execute!(u, I::AcbInterpreter, x, p) -> u
    acb_execute!(u, U, I::AcbInterpreter, x, p) -> u

Enclose the values of the system of `I` at the variables `x` and parameters `p`, each
a vector of numbers or Arb balls, in `u`; with `U`, also its Jacobian, which needs `I`
built from the Jacobian sequence.
"""
Base.@propagate_inbounds acb_execute!(u::AcbRefMatrix, I::AcbInterpreter, x, p) =
    execute!(u, I.inner, x, p)

"""
    acb_execute_jacobian!(U, I::AcbInterpreter, x, p) -> U

Enclose the Jacobian of the system of `I`, built from the Jacobian sequence, at the
variables `x` and parameters `p` in `U`.
"""
Base.@propagate_inbounds acb_execute_jacobian!(U::AcbRefMatrix, I::AcbInterpreter, x, p) =
    execute_jacobian!(U, I.inner, x, p)

Base.@propagate_inbounds acb_execute!(
    u::AcbRefMatrix, U::AcbRefMatrix, I::AcbInterpreter, x, p,
) = execute!(u, U, I.inner, x, p)
