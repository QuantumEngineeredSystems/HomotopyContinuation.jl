# Interval arithmetic for solution certification following Mayer, "Interval Analysis".
# The arithmetic follows IntervalArithmetic.jl
# (https://github.com/JuliaIntervals/IntervalArithmetic.jl), MIT "Expat" licensed.

"""
    Interval(lo, hi)
    Interval(a)

The closed real interval `[lo, hi]`, or the point interval `[a, a]`. Every operation
encloses the exact result: each endpoint comes from one correctly rounded operation
followed by outward widening by one unit in the last place, so the result contains
every value the operation takes on its arguments. An interval with a NaN endpoint is
empty and contains nothing.
"""
struct Interval{T <: Real}
    lo::T
    hi::T
end

Interval{T}(a::T) where {T <: Real} = Interval(a, a)
# Comparisons of a float with a `Rational`, `BigFloat`, `Integer` or `Irrational` are
# exact, so stepping outward from `T(a)` until they hold encloses `a` however
# `T(a)` rounded; a conversion that rounds twice is off by more than one ulp.
function Interval{Float64}(a::Rational{BigInt})
    num = numerator(a)
    iszero(num) && return Interval(0.0, 0.0)
    den = denominator(a)
    if ndigits(num; base = 2) <= 53
        if isone(den)
            f = Float64(Int64(num))
            return Interval(f, f)
        end
        tz = trailing_zeros(den)
        if tz <= 1022 && ndigits(den; base = 2) == tz + 1
            f = ldexp(Float64(Int64(num)), -tz)
            return Interval(f, f)
        end
    end
    lo = hi = Float64(a)
    while lo > a
        lo = prevfloat(lo)
    end
    while hi < a
        hi = nextfloat(hi)
    end
    return Interval(lo, hi)
end

function Interval{T}(a::Real) where {T <: AbstractFloat}
    lo = hi = T(a)
    while lo > a
        lo = prevfloat(lo)
    end
    while hi < a
        hi = nextfloat(hi)
    end
    return Interval(lo, hi)
end
Interval{T}(a::Interval{S}) where {T <: Real, S <: Real} =
    Interval(Interval{T}(a.lo).lo, Interval{T}(a.hi).hi)
Interval(a::T) where {T <: Real} = Interval(a, a)
Interval(a::Union{Rational, AbstractIrrational}) = Interval{Float64}(a)
function Interval(a::T, b::S) where {T <: Real, S <: Real}
    P = float(promote_type(T, S))
    return Interval(Interval{P}(a).lo, Interval{P}(b).hi)
end
Interval(a::T, b::T) where {T <: Integer} =
    Interval(Interval{Float64}(a).lo, Interval{Float64}(b).hi)

Base.convert(::Type{Interval{T}}, a::Interval{S}) where {T, S} = Interval{T}(a)
Base.convert(::Type{Interval{T}}, a::Real) where {T} = Interval{T}(a)

# `power_by_squaring` copies its argument for the exponent one.
Base.copy(a::Interval) = a
Base.hash(x::Interval, h::UInt) = hash(x.hi, hash(x.lo, h))
Base.:(==)(a::Interval, b::Interval) = a.lo == b.lo && a.hi == b.hi
Base.eltype(::Interval{T}) where {T} = T

Base.promote_rule(::Type{Interval{T}}, ::Type{Interval{S}}) where {T <: Real, S <: Real} =
    Interval{promote_type(T, S)}
Base.promote_rule(::Type{Interval{T}}, ::Type{S}) where {T <: Real, S <: Real} =
    Interval{promote_type(T, S)}

round_up(a::AbstractFloat) = nextfloat(a)
round_down(a::AbstractFloat) = prevfloat(a)
macro round(a, b)
    return :(Interval(round_down($(esc(a))), round_up($(esc(b)))))
end

"""
    mid(a)

The midpoint of the interval `a`, rounded to nearest; for an [`IComplex`](@ref) the
complex number of the midpoints of its parts.
"""
mid(a::Interval) = (a.lo + a.hi) / 2

"""
    diam(a)

An upper bound on the width `a.hi - a.lo` of the interval `a`; for an
[`IComplex`](@ref) the larger such bound of its two parts.
"""
diam(a::Interval) = round_up(a.hi - a.lo)

"""
    rad(a)

An upper bound on the distance from [`mid`](@ref)`(a)` to every point of the interval
`a`; for an [`IComplex`](@ref) the larger such bound of its two parts, so that the
square of that half-width around the midpoint contains the box.
"""
function rad(a::Interval)
    m = mid(a)
    return round_up(max(m - a.lo, a.hi - m))
end
"""
    mag(a)

The magnitude of the interval `a`: the largest absolute value of its points,
`max |x|` over `x ∈ a`. For an [`IComplex`](@ref) the larger magnitude of its two
parts, which bounds `|z|` only up to a factor `√2`.
"""
mag(a::Interval) = max(abs(a.lo), abs(a.hi))

"""
    mig(a)

The mignitude of the interval `a`: the smallest absolute value of its points,
`min |x|` over `x ∈ a`, which is zero when `a` contains zero.
"""
function mig(a::Interval{T}) where {T}
    zero(T) ∈ a && return zero(T)
    return min(abs(a.lo), abs(a.hi))
end
"""
    hull(a, b)

The smallest interval that contains both intervals `a` and `b`.
"""
hull(a::Interval, b::Interval) = Interval(min(a.lo, b.lo), max(a.hi, b.hi))

Base.issubset(a::Interval, b::Interval) = (a.lo ≥ b.lo) && (a.hi ≤ b.hi)
"""
    isinterior(a, b) -> Bool

Whether `a` lies in the interior of `b`, coordinatewise for an [`IComplex`](@ref).
The Krawczyk test certifies a solution exactly when the Krawczyk image lies in the
interior of the box it was computed from. A comparison with NaN is false, so an empty
interval lies in nothing.
"""
isinterior(a::Interval, b::Interval) = (a.lo > b.lo) && (a.hi < b.hi)
Base.isdisjoint(a::Interval, b::Interval) = (b.hi < a.lo) || (a.hi < b.lo)
function Base.intersect(a::Interval, b::Interval)
    c = Interval(max(a.lo, b.lo), min(a.hi, b.hi))
    c.lo ≤ c.hi || return Interval(convert(eltype(c), NaN))
    return c
end
Base.isempty(a::Interval) = isnan(a.lo) || isnan(a.hi)
Base.in(x::Number, a::Interval) = a.lo ≤ x ≤ a.hi

function Base.show(io::IO, a::Interval)
    print(io, mid(a), " ± ")
    return Printf.@printf(io, "%.5g", rad(a))
end
Base.print(io::IO, a::Interval) = print(io, mid(a), " ± ", rad(a))

Base.zero(::Interval{T}) where {T} = Interval(zero(T))
Base.zero(::Type{Interval{T}}) where {T} = Interval(zero(T))
Base.one(::Interval{T}) where {T} = Interval(one(T))
Base.one(::Type{Interval{T}}) where {T} = Interval(one(T))

Base.:+(a::Interval) = a
Base.:+(a::Interval, b::Real) = @round(a.lo + b, a.hi + b)
Base.:+(b::Real, a::Interval) = a + b
Base.:+(a::Interval, b::Interval) = @round(a.lo + b.lo, a.hi + b.hi)

Base.:-(a::Interval) = Interval(-a.hi, -a.lo)
Base.:-(a::Interval, b::Real) = @round(a.lo - b, a.hi - b)
Base.:-(b::Real, a::Interval) = @round(b - a.hi, b - a.lo)
Base.:-(a::Interval, b::Interval) = @round(a.lo - b.hi, a.hi - b.lo)

function Base.:*(x::Real, a::Interval)
    # 0 * [NaN] and 0 * ∞ are indeterminate, so the zero product needs both factors
    # finite; the general path below then yields NaN.
    isempty(a) && return Interval(a.lo * x, a.hi * x)
    if (iszero(x) && isfinite(a.lo) && isfinite(a.hi)) || (iszero(a) && isfinite(x))
        return Interval(zero(a.lo * x))
    end
    if x ≥ 0.0
        return @round(a.lo * x, a.hi * x)
    else
        return @round(a.hi * x, a.lo * x)
    end
end
Base.:*(a::Interval, x::Real) = x * a
function Base.:*(a::Interval, b::Interval)
    if b.lo >= zero(b.lo)
        a.lo >= zero(a.lo) && return @round(a.lo * b.lo, a.hi * b.hi)
        a.hi <= zero(a.hi) && return @round(a.lo * b.hi, a.hi * b.lo)
        return @round(a.lo * b.hi, a.hi * b.hi)   # zero(T) ∈ a
    elseif b.hi <= zero(b.hi)
        a.lo >= zero(a.lo) && return @round(a.hi * b.lo, a.lo * b.hi)
        a.hi <= zero(a.hi) && return @round(a.hi * b.hi, a.lo * b.lo)
        return @round(a.hi * b.lo, a.lo * b.lo)   # zero(T) ∈ a
    else
        a.lo > zero(a.lo) && return @round(a.hi * b.lo, a.hi * b.hi)
        a.hi < zero(a.hi) && return @round(a.lo * b.hi, a.lo * b.lo)
        return @round(min(a.lo * b.hi, a.hi * b.lo), max(a.lo * b.lo, a.hi * b.hi))
    end
end

# Each endpoint is one `fma`, rounded once, so one ulp of widening encloses it; `muladd`
# may round twice, which under cancellation is many ulps of the result.
function Base.muladd(a::Interval, b::Interval, c::Interval)
    lo = let
        lo1 = fma(a.lo, b.lo, c.lo)
        lo2 = fma(a.lo, b.hi, c.lo)
        lo3 = fma(a.hi, b.lo, c.lo)
        lo4 = fma(a.hi, b.hi, c.lo)
        round_down(min(lo1, lo2, lo3, lo4))
    end
    hi = let
        hi1 = fma(a.lo, b.lo, c.hi)
        hi2 = fma(a.lo, b.hi, c.hi)
        hi3 = fma(a.hi, b.lo, c.hi)
        hi4 = fma(a.hi, b.hi, c.hi)
        round_up(max(hi1, hi2, hi3, hi4))
    end
    return Interval(lo, hi)
end
function Base.muladd(a::Interval{T}, b::T, c::Interval) where {T}
    lo = let
        lo1 = fma(a.lo, b, c.lo)
        lo2 = fma(a.hi, b, c.lo)
        round_down(min(lo1, lo2))
    end
    hi = let
        hi1 = fma(a.lo, b, c.hi)
        hi2 = fma(a.hi, b, c.hi)
        round_up(max(hi1, hi2))
    end
    return Interval(lo, hi)
end
function Base.muladd(a::T, b::Interval{T}, c::Interval) where {T}
    lo = let
        lo1 = fma(a, b.lo, c.lo)
        lo2 = fma(a, b.hi, c.lo)
        round_down(min(lo1, lo2))
    end
    hi = let
        hi1 = fma(a, b.lo, c.hi)
        hi2 = fma(a, b.hi, c.hi)
        round_up(max(hi1, hi2))
    end
    return Interval(lo, hi)
end

function Base.inv(a::Interval{T}) where {T <: Real}
    zero(T) ∈ a && return Interval(convert(T, NaN))
    return @round(inv(a.hi), inv(a.lo))
end

function Base.:/(a::Interval{T}, x::T) where {T <: Real}
    (iszero(x) || !isfinite(x) || isempty(a)) && return Interval(convert(T, NaN))
    iszero(a) && return zero(Interval{T})
    if x ≥ 0.0
        return @round(a.lo / x, a.hi / x)
    else
        return @round(a.hi / x, a.lo / x)
    end
end
function Base.:/(a::Interval{T}, b::Interval{T}) where {T <: Real}
    S = typeof(a.lo / b.lo)
    # `0 ∈ b` (including `b == [0,0]`) makes `a / b` indeterminate, so the
    # zero-numerator fast path applies only when `b` is bounded away from zero.
    if b.lo > zero(T)
        iszero(a) && return zero(Interval{S})
        a.lo >= zero(T) && return @round(a.lo / b.hi, a.hi / b.lo)
        a.hi <= zero(T) && return @round(a.lo / b.lo, a.hi / b.hi)
        return @round(a.lo / b.lo, a.hi / b.lo)  # zero(T) ∈ a
    elseif b.hi < zero(T)
        iszero(a) && return zero(Interval{S})
        a.lo >= zero(T) && return @round(a.hi / b.hi, a.lo / b.lo)
        a.hi <= zero(T) && return @round(a.hi / b.lo, a.lo / b.hi)
        return @round(a.hi / b.hi, a.lo / b.hi)  # zero(T) ∈ a
    else   # b contains zero → indeterminate (this covers b == [0,0])
        return Interval(convert(S, NaN))
    end
end

"""
    sqr(a::Interval)

An enclosure of `{x² : x ∈ a}`, which is tighter than `a * a` when `a` contains zero.
"""
function sqr(a::Interval{T}) where {T <: Real}
    if a.lo ≥ zero(T)
        return @round(a.lo^2, a.hi^2)
    elseif a.hi ≤ zero(T)
        return @round(a.hi^2, a.lo^2)
    end
    return @round(mig(a)^2, mag(a)^2)
end
Base.literal_pow(::typeof(^), a::Interval, ::Val{2}) = sqr(a)

function Base.:^(x::Interval, n::Integer)
    n == 0 && return one(x)   # x^0 ≡ 1 for every x (including 0 ∈ x)
    n < 0 && return inv(x^(-n))
    isempty(x) && return x
    if iseven(n) && 0 ∈ x
        return hull(
            zero(x),
            hull(
                Base.power_by_squaring(Interval(mig(x)), n),
                Base.power_by_squaring(Interval(mag(x)), n),
            ),
        )
    else
        return hull(
            Base.power_by_squaring(Interval(x.lo), n),
            Base.power_by_squaring(Interval(x.hi), n),
        )
    end
end

"""
    IComplex(re::Interval, im::Interval)
    IComplex(z::Complex)

The complex box `re + im·i`, with the enclosure contract of [`Interval`](@ref) on
both parts.
"""
struct IComplex{T} <: Number
    re::Interval{T}
    im::Interval{T}
end
IComplex(x::Real, y::Interval) = IComplex(promote(x, y)...)
IComplex(x::Interval, y::Real) = IComplex(promote(x, y)...)
function IComplex(x::Real, y::Real)
    ix, iy = promote(x, y)
    return IComplex(Interval(ix), Interval(iy))
end
IComplex(re::Interval{T}, im::Interval{S}) where {T <: Real, S <: Real} =
    IComplex{promote_type(T, S)}(promote(re, im)...)
IComplex(x::Union{Interval, Real}) = IComplex(x, zero(x))
IComplex(z::Complex) = IComplex(real(z), imag(z))
IComplex(z::IComplex) = z
Base.complex(x::Interval, y::Real) = IComplex(x, y)
Base.complex(x::Real, y::Interval) = IComplex(x, y)
Base.complex(x::Interval, y::Interval) = IComplex(x, y)
Base.complex(x::IComplex) = x

"""
    IComplexF64

[`IComplex`](@ref) with `Float64` endpoints. `IComplexF64(z::Arblib.AcbLike)` encloses
an Arb ball, rounding outward.
"""
const IComplexF64 = IComplex{Float64}
IComplex{T}(x::Complex{S}) where {T <: Real, S <: Real} =
    IComplex(Interval{T}(real(x)), Interval{T}(imag(x)))
IComplex{T}(x::IComplex{S}) where {T <: Real, S <: Real} =
    IComplex(Interval{T}(real(x)), Interval{T}(imag(x)))
# Constrained to `Real`/`Interval` (rather than an untyped `x`) so it does not
# clash with Base's `TwicePrecision`/`AbstractChar` `Number` constructors.
IComplex{T}(x::Union{Real, Interval}) where {T <: Real} = IComplex(Interval{T}(x))

Base.zero(::IComplex{T}) where {T} = IComplex(zero(Interval{T}))
Base.zero(::Type{IComplex{T}}) where {T} = IComplex(zero(Interval{T}))
Base.one(::IComplex{T}) where {T} = IComplex(one(Interval{T}))
Base.one(::Type{IComplex{T}}) where {T} = IComplex(one(Interval{T}))

function Base.show(io::IO, c::IComplex)
    print(io, "(")
    show(io, c.re)
    print(io, ") + (")
    show(io, c.im)
    return print(io, ")im")
end
Base.print(io::IO, c::IComplex) = print(io, "(", c.re, ") + (", c.im, ")im")
Base.broadcastable(z::IComplex) = z
Base.promote_rule(::Type{IComplex{T}}, ::Type{S}) where {T, S <: Real} =
    IComplex{promote_type(T, S)}
Base.promote_rule(::Type{IComplex{T}}, ::Type{Complex{S}}) where {T, S} =
    IComplex{promote_type(T, S)}
Base.promote_rule(::Type{IComplex{T}}, ::Type{Interval{S}}) where {T, S <: Real} =
    IComplex{promote_type(T, S)}
Base.promote_rule(::Type{IComplex{T}}, ::Type{IComplex{S}}) where {T, S} =
    IComplex{promote_type(T, S)}
Base.convert(::Type{IComplex{T}}, x::IComplex) where {T} = IComplex{T}(x)
Base.convert(::Type{IComplex{T}}, x::Interval) where {T} = IComplex{T}(x)

Base.widen(::Type{IComplex{T}}) where {T} = IComplex{widen(T)}

Base.real(z::IComplex) = z.re
Base.real(::Type{IComplex{T}}) where {T} = Interval{T}
Base.imag(z::IComplex) = z.im
Base.imag(::Type{IComplex{T}}) where {T} = Interval{T}
Base.reim(z::IComplex) = (real(z), imag(z))
Base.conj(z::IComplex) = IComplex(real(z), -imag(z))

Base.:+(z::IComplex) = z
Base.:+(x::Union{Interval, Real}, z::IComplex) = IComplex(x + real(z), imag(z))
Base.:+(z::IComplex, x::Union{Interval, Real}) = IComplex(x + real(z), imag(z))
Base.:+(z::IComplex, w::IComplex) = IComplex(real(z) + real(w), imag(z) + imag(w))
Base.:-(z::IComplex) = IComplex(-real(z), -imag(z))
Base.:-(z::IComplex, w::IComplex) = IComplex(real(z) - real(w), imag(z) - imag(w))
Base.:-(x::Union{Interval, Real}, z::IComplex) = IComplex(x - real(z), -imag(z))
Base.:-(z::IComplex, x::Union{Interval, Real}) = IComplex(real(z) - x, imag(z))

Base.:*(z::IComplex, w::IComplex) =
    IComplex(real(z) * real(w) - imag(z) * imag(w), real(z) * imag(w) + imag(z) * real(w))
Base.:*(x::Union{Interval, Real}, z::IComplex) = IComplex(x * real(z), x * imag(z))
Base.:*(z::IComplex, x::Union{Interval, Real}) = IComplex(x * real(z), x * imag(z))

# One factor must carry intervals: a product of two floating-point numbers is
# rounded before any widening can enclose it.
Base.muladd(z::IComplex, w::Union{Complex, IComplex}, x::IComplex) =
    IComplex(
    muladd(real(z), real(w), real(x)) - imag(z) * imag(w),
    muladd(real(z), imag(w), muladd(imag(z), real(w), imag(x))),
)
Base.muladd(z::Complex, w::IComplex, x::IComplex) = muladd(w, z, x)
Base.muladd(z::Complex, w::Complex, x::IComplex) = muladd(IComplex(z), w, x)

function Base.inv(b::IComplex{T}) where {T}
    bre, bim = reim(b)
    denom = bre^2 + bim^2
    return IComplex(bre / denom, (-bim) / denom)
end
Base.:/(a::R, z::S) where {R <: Real, S <: IComplex} = (T = promote_type(R, S); a * inv(T(z)))
Base.:/(z::IComplex, x::Union{Interval, Real}) = IComplex(real(z) / x, imag(z) / x)
function Base.:/(a::IComplex{T}, b::IComplex{T}) where {T}
    are, aim = reim(a)
    bre, bim = reim(b)
    denom = bre^2 + bim^2
    return IComplex((are * bre + aim * bim) / denom, (aim * bre - are * bim) / denom)
end

# `Float64(π)` rounds down, so `π` lies between it and its successor.
const PI = Interval(Float64(π), nextfloat(Float64(π)))
const HALF_PI = PI / 2.0
const TWO_PI = 2.0 * PI

# Base's libm wrappers are accurate to well under one ulp, so two ulps on each
# side is a rigorous enclosure.
enclose(x::Float64) = Interval(prevfloat(x, 2), nextfloat(x, 2))

const EMPTY_ICOMPLEX = IComplex(Interval(NaN), Interval(NaN))

# A wholly negative `a` is empty (`NaN`); a straddling `a` is restricted to its
# nonnegative part.
function Base.sqrt(a::Interval{Float64})::Interval{Float64}
    (isempty(a) || a.hi < 0.0) && return Interval(NaN)
    lo = a.lo ≤ 0.0 ? 0.0 : max(enclose(sqrt(a.lo)).lo, 0.0)
    return Interval(lo, enclose(sqrt(a.hi)).hi)
end

Base.sinh(a::Interval{Float64})::Interval{Float64} =
    Interval(enclose(sinh(a.lo)).lo, enclose(sinh(a.hi)).hi)

# `exp ≥ 0`, and two ulps below an underflowed endpoint is negative.
Base.exp(a::Interval{Float64})::Interval{Float64} =
    Interval(max(enclose(exp(a.lo)).lo, 0.0), enclose(exp(a.hi)).hi)

Base.atan(a::Interval{Float64})::Interval{Float64} =
    Interval(enclose(atan(a.lo)).lo, enclose(atan(a.hi)).hi)

# An `a` reaching zero or below is empty (`NaN`): the enclosure there is unbounded
# below, which no later operation can narrow.
function Base.log(a::Interval{Float64})::Interval{Float64}
    (isempty(a) || a.lo ≤ 0.0) && return Interval(NaN)
    return Interval(enclose(log(a.lo)).lo, enclose(log(a.hi)).hi)
end

function Base.cosh(a::Interval{Float64})::Interval{Float64}
    a.lo ≥ 0.0 && return Interval(enclose(cosh(a.lo)).lo, enclose(cosh(a.hi)).hi)
    a.hi ≤ 0.0 && return Interval(enclose(cosh(a.hi)).lo, enclose(cosh(a.lo)).hi)
    # `cosh ≥ 1` everywhere, with equality at 0 ∈ a.
    return Interval(1.0, max(enclose(cosh(a.lo)).hi, enclose(cosh(a.hi)).hi))
end

# True when some `offset + k*period`, `k ∈ ℤ`, can meet `[lo, hi]`. `offset` and
# `period` are enclosures, so a "maybe" answers true.
function meets_lattice(
        lo::Float64, hi::Float64, offset::Interval{Float64}, period::Interval{Float64},
    )::Bool
    k = floor((lo - mid(offset)) / mid(period))
    for j in (k - 1.0):(k + 2.0)
        c = offset + j * period
        c.hi ≥ lo && c.lo ≤ hi && return true
    end
    return false
end

function Base.sin(a::Interval{Float64})::Interval{Float64}
    isempty(a) && return a
    (!isfinite(a.lo) || !isfinite(a.hi)) && return Interval(-1.0, 1.0)
    diam(a) ≥ TWO_PI.lo && return Interval(-1.0, 1.0)
    ends = hull(enclose(sin(a.lo)), enclose(sin(a.hi)))
    lo = meets_lattice(a.lo, a.hi, -HALF_PI, TWO_PI) ? -1.0 : max(ends.lo, -1.0)
    hi = meets_lattice(a.lo, a.hi, HALF_PI, TWO_PI) ? 1.0 : min(ends.hi, 1.0)
    return Interval(lo, hi)
end

function Base.cos(a::Interval{Float64})::Interval{Float64}
    isempty(a) && return a
    (!isfinite(a.lo) || !isfinite(a.hi)) && return Interval(-1.0, 1.0)
    diam(a) ≥ TWO_PI.lo && return Interval(-1.0, 1.0)
    ends = hull(enclose(cos(a.lo)), enclose(cos(a.hi)))
    lo = meets_lattice(a.lo, a.hi, PI, TWO_PI) ? -1.0 : max(ends.lo, -1.0)
    hi = meets_lattice(a.lo, a.hi, zero(Interval{Float64}), TWO_PI) ?
        1.0 : min(ends.hi, 1.0)
    return Interval(lo, hi)
end

# √z = u + i·sign(Im z)·v; only the well-conditioned difference is evaluated and the
# other root comes from 2uv = Im z. A box meeting the negative real axis is empty.
function Base.sqrt(z::IComplex{Float64})::IComplex{Float64}
    x, y = real(z), imag(z)
    (x.lo < 0.0 && 0.0 ∈ y) && return EMPTY_ICOMPLEX
    r = sqrt(sqr(x) + sqr(y))
    if x.lo ≥ 0.0
        u = sqrt((r + x) / 2.0)
        u.lo > 0.0 && return IComplex(u, y / (2.0 * u))
    else
        v = sqrt((r - x) / 2.0)
        if v.lo > 0.0
            y.lo ≥ 0.0 && return IComplex(y / (2.0 * v), v)
            return IComplex((-y) / (2.0 * v), -v)
        end
    end
    # Neither difference stays positive: no well-conditioned root to divide by.
    u = sqrt((r + x) / 2.0)
    v = sqrt((r - x) / 2.0)
    y.lo ≥ 0.0 && return IComplex(u, v)
    y.hi ≤ 0.0 && return IComplex(u, -v)
    return IComplex(u, Interval(-v.hi, v.hi))
end

Base.sin(z::IComplex{Float64})::IComplex{Float64} =
    IComplex(sin(real(z)) * cosh(imag(z)), cos(real(z)) * sinh(imag(z)))

Base.cos(z::IComplex{Float64})::IComplex{Float64} =
    IComplex(cos(real(z)) * cosh(imag(z)), -(sin(real(z)) * sinh(imag(z))))

Base.sinh(z::IComplex{Float64})::IComplex{Float64} =
    IComplex(sinh(real(z)) * cos(imag(z)), cosh(real(z)) * sin(imag(z)))

Base.cosh(z::IComplex{Float64})::IComplex{Float64} =
    IComplex(cosh(real(z)) * cos(imag(z)), sinh(real(z)) * sin(imag(z)))

Base.exp(z::IComplex{Float64})::IComplex{Float64} =
    (e = exp(real(z)); IComplex(e * cos(imag(z)), e * sin(imag(z))))

# The denominator straddles zero exactly where the box holds a pole, and overflows
# to `Inf/Inf`, so the empty result is the pole check.

# tan(x + iy) = (sin 2x + i sinh 2y) / (cos 2x + cosh 2y)
function Base.tan(z::IComplex{Float64})::IComplex{Float64}
    x2 = 2.0 * real(z)
    y2 = 2.0 * imag(z)
    d = cos(x2) + cosh(y2)
    return IComplex(sin(x2) / d, sinh(y2) / d)
end

# tanh(x + iy) = (sinh 2x + i sin 2y) / (cosh 2x + cos 2y)
function Base.tanh(z::IComplex{Float64})::IComplex{Float64}
    x2 = 2.0 * real(z)
    y2 = 2.0 * imag(z)
    d = cosh(x2) + cos(y2)
    return IComplex(sinh(x2) / d, sin(y2) / d)
end

# A box meeting the negative real axis, origin included, is empty; the argument uses
# whichever of y/x and x/y cannot straddle a pole, keeping the enclosure tight.
function Base.log(z::IComplex{Float64})::IComplex{Float64}
    x, y = real(z), imag(z)
    (x.lo ≤ 0.0 && 0.0 ∈ y) && return EMPTY_ICOMPLEX
    lr = log(sqr(x) + sqr(y)) / 2.0
    arg = if x.lo > 0.0
        atan(y / x)
    elseif y.lo > 0.0
        HALF_PI - atan(x / y)
    else
        -HALF_PI - atan(x / y)
    end
    return IComplex(lr, arg)
end

# asin(z) = -i log(iz + √(1 - z²)), acos(z) = -i log(z + i√(1 - z²)); `sqrt` and `log`
# reject the cut |Re z| > 1 and the origin a wide box far up the imaginary axis straddles.
function Base.asin(z::IComplex{Float64})::IComplex{Float64}
    r = sqrt(one(IComplex{Float64}) - z * z)
    w = log(IComplex(real(r) - imag(z), imag(r) + real(z)))
    return IComplex(imag(w), -real(w))
end

function Base.acos(z::IComplex{Float64})::IComplex{Float64}
    r = sqrt(one(IComplex{Float64}) - z * z)
    w = log(IComplex(real(z) - imag(r), imag(z) + real(r)))
    return IComplex(imag(w), -real(w))
end

# atan(z) = (1 / 2i) log((1 + iz) / (1 - iz)); division and `log` reject the cut
# Re z = 0, |Im z| ≥ 1.
function Base.atan(z::IComplex{Float64})::IComplex{Float64}
    x, y = real(z), imag(z)
    u = IComplex(one(Interval{Float64}) - y, x)
    v = IComplex(one(Interval{Float64}) + y, -x)
    w = log(u / v)
    return IComplex(imag(w) / 2.0, -real(w) / 2.0)
end

# An integer exponent goes through `power_by_squaring` instead, with no branch cut.
Base.:^(z::IComplex{Float64}, w::IComplex{Float64})::IComplex{Float64} = exp(w * log(z))

mid(z::IComplex) = Complex(mid(real(z)), mid(imag(z)))
diam(z::IComplex) = max(diam(real(z)), diam(imag(z)))
rad(z::IComplex) = max(rad(real(z)), rad(imag(z)))
mag(z::IComplex) = max(mag(real(z)), mag(imag(z)))
isinterior(a::IComplex, b::IComplex) =
    isinterior(real(a), real(b)) && isinterior(imag(a), imag(b))
Base.issubset(a::IComplex, b::IComplex) = real(a) ⊆ real(b) && imag(a) ⊆ imag(b)
Base.isdisjoint(a::IComplex, b::IComplex) =
    isdisjoint(real(a), real(b)) || isdisjoint(imag(a), imag(b))
Base.intersect(a::IComplex, b::IComplex) =
    IComplex(intersect(real(a), real(b)), intersect(imag(a), imag(b)))
Base.in(x::Number, a::IComplex) = in(real(x), real(a)) && in(imag(x), imag(a))

"""
    inf_norm_bound(A::AbstractMatrix{<:IComplex})

An upper bound on the operator infinity norm `maxᵢ ∑ⱼ |Aᵢⱼ|` over every complex
matrix in the box `A`.
"""
function inf_norm_bound(A::AbstractMatrix{IComplex{T}}) where {T}
    # ||A|| = maxᵢ ∑ⱼ|Aᵢⱼ| ≤ √2 * maxᵢ ∑ⱼ max(|real(Aᵢⱼ)|,|imag(Aᵢⱼ)|)
    bound = zero(T)
    for i in 1:size(A, 1)
        # use again an interval to account for accumulation error
        bᵢ = Interval(zero(T))
        for j in 1:size(A, 2)
            bᵢ += mag(A[i, j])
        end
        bound = max(bound, mag(bᵢ))
    end
    # Upper bound √2 by 1.41422, this also accounts for the multiplication error in √2 * bound
    return 1.41422 * bound
end
