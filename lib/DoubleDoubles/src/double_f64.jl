"""
    quick_two_sum(a::T, b::T) -> (s, e) where {T <: Union{Float32, Float64}}

Error-free sum for `abs(a) >= abs(b)` (or `a == 0`): `s = fl(a + b)` and `s + e == a + b`
exactly. Without the magnitude precondition `e` may be inexact; use [`two_sum`](@ref)
then.
"""
@inline function quick_two_sum(a::T, b::T) where {T <: Union{Float32, Float64}}
    s = a + b
    e = b - (s - a)
    return s, e
end

"""
    two_sum(a::T, b::T) -> (s, e) where {T <: Union{Float32, Float64}}

Error-free sum: `s = fl(a + b)` and `s + e == a + b` exactly, for any finite `a`, `b`
whose sum does not overflow.
"""
@inline function two_sum(a::T, b::T) where {T <: Union{Float32, Float64}}
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e
end

"""
    two_diff(a::T, b::T) -> (s, e) where {T <: Union{Float32, Float64}}

Error-free difference: `s = fl(a - b)` and `s + e == a - b` exactly, for any finite `a`,
`b` whose difference does not overflow.
"""
@inline function two_diff(a::T, b::T) where {T <: Union{Float32, Float64}}
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return s, e
end

"""
    two_prod(a::T, b::T) -> (p, e) where {T <: Union{Float32, Float64}}

Error-free product: `p = fl(a * b)` and `p + e == a * b` exactly, computed with one
`fma`, for finite `a`, `b` whose product does not overflow and with
`exponent(a) + exponent(b) >= -970` (`>= -103` for `Float32`). Below that bound the error
term `e` falls into the subnormal range and is rounded.
"""
@inline function two_prod(a::T, b::T) where {T <: Union{Float32, Float64}}
    p = a * b
    e = fma(a, b, -p)
    return p, e
end

@inline function two_square(a::Float64)
    p = a * a
    e = fma(a, a, -p)
    return p, e
end

"""
    DoubleF64 <: AbstractFloat

Double-precision floating-point number represented as the unevaluated sum of
two `Float64` values (`hi` and `lo`), giving approximately 31 decimal digits
of precision.
"""
struct DoubleF64 <: AbstractFloat
    hi::Float64
    lo::Float64
end

"""
    ComplexDF64

`Complex{DoubleF64}`, a complex number with double-double real and imaginary parts.
"""
const ComplexDF64 = Complex{DoubleF64}

DoubleF64(x::DoubleF64) = DoubleF64(x.hi, x.lo)

function DoubleF64(x::Float64)
    return DoubleF64(x, 0.0)
end

function DoubleF64(x::Float32)
    return DoubleF64(convert(Float64, x), 0.0)
end

function DoubleF64(x::Float16)
    return DoubleF64(convert(Float64, x), 0.0)
end

# Integers below 2^53 in magnitude are exact in `hi`. A larger one leaves an
# integer remainder of at most half an ulp of `hi`, which `lo` holds exactly.
function DoubleF64(x::Integer)
    hi = convert(Float64, x)
    (abs(hi) < 0x1p53 || !isfinite(hi)) && return DoubleF64(hi, 0.0)
    return DoubleF64(hi, convert(Float64, x - trunc(BigInt, hi)))
end

function DoubleF64(x::Union{Int64, UInt64})
    hi = convert(Float64, x)
    abs(hi) < 0x1p53 && return DoubleF64(hi, 0.0)
    return DoubleF64(hi, convert(Float64, Int128(x) - trunc(Int128, hi)))
end

function DoubleF64(x::BigFloat)
    z = convert(Float64, x)
    # `x - z` is NaN once `x` overflows to an infinite `z`.
    isfinite(z) || return DoubleF64(z, 0.0)
    return DoubleF64(z, convert(Float64, x - z))
end

function DoubleF64(x::Irrational)
    return DoubleF64(big(x))
end

function DoubleF64(x::Rational)
    return DoubleF64(numerator(x)) / DoubleF64(denominator(x))
end

# Resolves the ambiguity between Base's `(::Type{T})(x::Real, ::RoundingMode)` and
# the two-limb constructor.
function DoubleF64(x::Real, r::RoundingMode)
    y = DoubleF64(x)
    down = r isa RoundingMode{:Down} ||
        (r isa RoundingMode{:ToZero} && y > 0.0) ||
        (r isa RoundingMode{:FromZero} && y < 0.0)
    up = r isa RoundingMode{:Up} ||
        (r isa RoundingMode{:ToZero} && y < 0.0) ||
        (r isa RoundingMode{:FromZero} && y > 0.0)
    exact = exact_comparand(x)
    down && y > exact && return prevfloat(y)
    up && y < exact && return nextfloat(y)
    return y
end

# Compared without a rounding to `DoubleF64`, so directed rounding is exact.
exact_comparand(x::Union{Integer, Rational}) = Rational{BigInt}(x)
exact_comparand(x::AbstractIrrational) = big(x)
exact_comparand(x::Real) = x

hi(x::DoubleF64) = x.hi
lo(x::DoubleF64) = x.lo

Base.zero(::DoubleF64) = DoubleF64(0.0, 0.0)
Base.zero(::Type{DoubleF64}) = DoubleF64(0.0, 0.0)

Base.one(::DoubleF64) = DoubleF64(1.0, 0.0)
Base.one(::Type{DoubleF64}) = DoubleF64(1.0, 0.0)

# A broad `convert(::Type{T}, ::DoubleF64) where T <: Number` caused 419
# invalidations, so conversions stay on concrete constructors.
Base.Float64(a::DoubleF64) = a.hi
Base.Float32(a::DoubleF64) = Float32(a.hi)
Base.Float16(a::DoubleF64) = Float16(a.hi)
Base.BigFloat(a::DoubleF64) = big(a.hi) + big(a.lo)

Base.Int8(a::DoubleF64) = Int8(a.hi)
Base.Int16(a::DoubleF64) = Int16(a.hi)
Base.Int64(a::DoubleF64) = Int64(a.hi)
Base.Int32(a::DoubleF64) = Int32(a.hi)
Base.Int128(a::DoubleF64) = Int128(a.hi)
Base.UInt8(a::DoubleF64) = UInt8(a.hi)
Base.UInt16(a::DoubleF64) = UInt16(a.hi)
Base.UInt32(a::DoubleF64) = UInt32(a.hi)
Base.UInt64(a::DoubleF64) = UInt64(a.hi)
Base.UInt128(a::DoubleF64) = UInt128(a.hi)
Base.BigInt(a::DoubleF64) = BigInt(big(a.hi) + big(a.lo))
Base.Integer(a::DoubleF64) = Int64(a)
Base.Signed(a::DoubleF64) = Int64(a)
Base.Unsigned(a::DoubleF64) = UInt64(a)

Base.promote_rule(::Type{DoubleF64}, ::Type{<:Integer}) = DoubleF64
Base.promote_rule(::Type{DoubleF64}, ::Type{BigInt}) = BigFloat
Base.promote_rule(::Type{DoubleF64}, ::Type{BigFloat}) = BigFloat
Base.promote_rule(::Type{DoubleF64}, ::Type{<:AbstractFloat}) = DoubleF64

Base.big(x::DoubleF64) = big(x.hi) + big(x.lo)

const double_2pi = DoubleF64(2 * BigFloat(Base.pi))
const double_pi = DoubleF64(BigFloat(Base.pi))
const double_pi2 = DoubleF64(BigFloat(Base.pi) * 0.5)
const double_pi4 = DoubleF64(BigFloat(Base.pi) * 0.25)
const double_3pi4 = DoubleF64(BigFloat(Base.pi) * 0.75)
const double_nan = DoubleF64(NaN, NaN)
const double_inf = DoubleF64(Inf)

const double_eps = 5.048709793414476e-29 # 2^-94, conservative for basic arithmetic

# A step of `double_eps * |hi|` exceeds the rounding error of adding it, so the sum
# lands strictly past `x`; the subnormal floor keeps the step nonzero.
function Base.nextfloat(x::DoubleF64)
    isnan(x) && return x
    isinf(x.hi) && return x.hi > 0.0 ? x : -floatmax(DoubleF64)
    y = x + max(double_eps * abs(x.hi), nextfloat(0.0))
    return isfinite(y.hi) ? y : double_inf
end
Base.prevfloat(x::DoubleF64) = -nextfloat(-x)

@inline function wide_add(a::Float64, b::Float64)
    hi, lo = two_sum(a, b)
    return DoubleF64(hi, lo)
end

@inline function Base.:+(a::DoubleF64, b::Float64)
    hi, lo = two_sum(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

Base.:+(a::Float64, b::DoubleF64) = b + a
Base.:+(a::Integer, b::DoubleF64) = b + float(a)
Base.:+(a::Bool, b::DoubleF64) = b + float(a)
Base.:+(a::DoubleF64, b::Integer) = a + float(b)
Base.:+(a::DoubleF64, b::Bool) = a + float(b)

@inline function Base.:+(a::DoubleF64, b::DoubleF64)
    hi, lo = two_sum(a.hi, b.hi)
    lo += (a.lo + b.lo)
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

@inline function Base.:-(a::DoubleF64, b::Float64)
    hi, lo = two_diff(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

@inline function Base.:-(a::Float64, b::DoubleF64)
    hi, lo = two_diff(a, b.hi)
    lo -= b.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

@inline function Base.:-(a::DoubleF64, b::DoubleF64)
    hi, lo = two_diff(a.hi, b.hi)
    lo += a.lo
    lo -= b.lo
    hi, lo = quick_two_sum(hi, lo)
    return DoubleF64(hi, lo)
end

Base.:-(a::DoubleF64) = DoubleF64(-a.hi, -a.lo)

@inline function Base.:*(a::DoubleF64, b::Float64)
    p1, p2 = two_prod(a.hi, b)
    p2 += a.lo * b
    p1, p2 = quick_two_sum(p1, p2)
    return DoubleF64(p1, p2)
end

Base.:*(a::Float64, b::DoubleF64) = b * a
Base.:*(a::Integer, b::DoubleF64) = b * float(a)
Base.:*(a::Bool, b::DoubleF64) = b * convert(Float64, a)
Base.:*(a::DoubleF64, b::Bool) = b ? a : zero(a)
Base.:*(a::DoubleF64, b::Integer) = a * float(b)

@inline function Base.:*(a::DoubleF64, b::DoubleF64)
    p1, p2 = two_prod(a.hi, b.hi)
    p2 += a.hi * b.lo + a.lo * b.hi
    p1, p2 = quick_two_sum(p1, p2)
    return DoubleF64(p1, p2)
end

@inline function Base.:/(a::DoubleF64, b::Float64)
    q1 = a.hi / b
    p1, p2 = two_prod(q1, b)
    s, e = two_diff(a.hi, p1)
    e += a.lo
    e -= p2
    q2 = (s + e) / b
    hi, lo = quick_two_sum(q1, q2)
    return DoubleF64(hi, lo)
end

@inline function Base.:/(a::DoubleF64, b::DoubleF64)
    q1 = a.hi / b.hi
    r = b * q1
    s1, s2 = two_diff(a.hi, r.hi)
    s2 -= r.lo
    s2 += a.lo
    q2 = (s1 + s2) / b.hi
    hi, lo = quick_two_sum(q1, q2)
    return DoubleF64(hi, lo)
end

Base.:/(a::Float64, b::DoubleF64) = DoubleF64(a) / b
Base.:/(a::Integer, b::DoubleF64) = float(a) / b
Base.:/(a::DoubleF64, b::Integer) = a / float(b)

Base.inv(a::DoubleF64) = 1.0 / a

# Base's generic complex `inv` divides by `abs2(z)`, which flushes the low limb below
# about 1e-276. Inside [2^-450, 2^450], `abs2` stays far from underflow/overflow without
# `ldexp`; outside, power-of-two scaling is exact and keeps the divisor in [1, 8).
const COMPLEX_DD_FAST_MIN = ldexp(1.0, -450)
const COMPLEX_DD_FAST_MAX = ldexp(1.0, 450)

@inline function Base.inv(z::ComplexDF64)::ComplexDF64
    x, y = reim(z)
    m = max(abs(x.hi), abs(y.hi))
    if COMPLEX_DD_FAST_MIN <= m <= COMPLEX_DD_FAST_MAX
        inv_d = inv(square(x) + square(y))
        return ComplexDF64(x * inv_d, -y * inv_d)
    end
    return complex_df64_inv_slow(x, y, m)
end

@noinline function complex_df64_inv_slow(
        x::DoubleF64, y::DoubleF64, m::Float64,
    )::ComplexDF64
    (iszero(m) || !isfinite(m)) && return ComplexDF64(inv(ComplexF64(x.hi, y.hi)))
    k = exponent(m)
    xs, ys = ldexp(x, -k), ldexp(y, -k)
    inv_d = inv(square(xs) + square(ys))
    return ComplexDF64(ldexp(xs * inv_d, -k), ldexp(-ys * inv_d, -k))
end

@inline in_complex_dd_fast(x::Float64)::Bool =
    x == 0.0 || (COMPLEX_DD_FAST_MIN <= abs(x) <= COMPLEX_DD_FAST_MAX)

@inline function Base.:/(a::ComplexDF64, b::ComplexDF64)::ComplexDF64
    ar, ai = reim(a)
    br, bi = reim(b)
    if in_complex_dd_fast(ar.hi) && in_complex_dd_fast(ai.hi) &&
            in_complex_dd_fast(br.hi) && in_complex_dd_fast(bi.hi) &&
            (br.hi != 0.0 || bi.hi != 0.0)
        inv_d = inv(square(br) + square(bi))
        return ComplexDF64((ar * br + ai * bi) * inv_d, (ai * br - ar * bi) * inv_d)
    end
    return complex_df64_div_slow(
        ar, ai, br, bi, max(abs(ar.hi), abs(ai.hi)), max(abs(br.hi), abs(bi.hi)),
    )
end

@noinline function complex_df64_div_slow(
        ar::DoubleF64, ai::DoubleF64, br::DoubleF64, bi::DoubleF64,
        ma::Float64, mb::Float64,
    )::ComplexDF64
    if !isfinite(ma) || !isfinite(mb) || iszero(mb)
        return ComplexDF64(ComplexF64(ar.hi, ai.hi) / ComplexF64(br.hi, bi.hi))
    end
    kb = exponent(mb)
    brs, bis = ldexp(br, -kb), ldexp(bi, -kb)
    inv_d = inv(square(brs) + square(bis))
    u = brs * inv_d
    v = -bis * inv_d
    if iszero(ma)
        return ComplexDF64(ar * u - ai * v, ai * u + ar * v)
    end
    ka = exponent(ma)
    sa = min(-kb, 1020 - ka)
    ars, ais = ldexp(ar, sa), ldexp(ai, sa)
    shift = -kb - sa
    return ComplexDF64(
        ldexp(ars * u - ais * v, shift),
        ldexp(ais * u + ars * v, shift),
    )
end

function Base.divrem(a::DoubleF64, b::DoubleF64)
    (!isfinite(a) || !isfinite(b) || iszero(b)) &&
        return (DoubleF64(NaN), DoubleF64(NaN))
    q = trunc(a / b)
    r = a - q * b
    ab = abs(b)
    if !iszero(r) && signbit(r) != signbit(a)
        q += signbit(a) == signbit(b) ? -one(DoubleF64) : one(DoubleF64)
        r = a - q * b
    elseif abs(r) >= ab
        q += signbit(r) == signbit(b) ? one(DoubleF64) : -one(DoubleF64)
        r = a - q * b
    end
    return (q, r)
end

function Base.mod(x::DoubleF64, y::DoubleF64)
    (!isfinite(x) || !isfinite(y) || iszero(y)) && return DoubleF64(NaN)
    q = floor(x / y)
    r = x - q * y
    if !iszero(r) && signbit(r) != signbit(y)
        q -= one(DoubleF64)
        r = x - q * y
    elseif abs(r) >= abs(y)
        q += one(DoubleF64)
        r = x - q * y
    end
    return iszero(r) ? copysign(zero(DoubleF64), y) : r
end

# Base defines `rem(x, y, ::RoundingMode{M})` for each mode `M` listed, so each
# needs its own method here to stay unambiguous.
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, ::RoundingMode{:ToZero}) =
    divrem(a, DoubleF64(b))[2]
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, ::RoundingMode{:Down}) =
    mod(a, DoubleF64(b))
for R in (
        :RoundingMode, :(RoundingMode{:Nearest}),
        :(RoundingMode{:Up}), :(RoundingMode{:FromZero}),
    )
    @eval Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}, r::$R) =
        a - round(a / b, r) * b
end
Base.rem(a::DoubleF64, b::Union{Float64, DoubleF64}) = rem(a, b, RoundToZero)

@inline function square(a::DoubleF64)
    p1, p2 = two_square(a.hi)
    p2 += 2.0 * a.hi * a.lo
    p2 += a.lo * a.lo
    hi, lo = quick_two_sum(p1, p2)
    return DoubleF64(hi, lo)
end

@inline Base.abs2(z::ComplexDF64) = square(real(z)) + square(imag(z))

square(a::Float64) = wide_square(a)

@inline function wide_square(a::Float64)
    hi, lo = two_square(a)
    return DoubleF64(hi, lo)
end

@inline function power_by_squaring(x::DoubleF64, p::Integer)
    if p == 1
        return copy(x)
    elseif p == 0
        return one(x)
    elseif p == 2
        return square(x)
    end
    P = abs(p)
    t = trailing_zeros(P) + 1
    P >>= t
    while (t -= 1) > 0
        x = square(x)
    end
    y = x
    while P > 0
        t = trailing_zeros(P) + 1
        P >>= t
        while (t -= 1) >= 0
            x = square(x)
        end
        y *= x
    end
    if p < 0
        return 1.0 / y
    end
    return y
end

Base.:^(a::DoubleF64, p::Integer) = power_by_squaring(a, p)

@inline function Base.sqrt(a::DoubleF64)
    # Karp's trick: with x ≈ 1/√a, √a ≈ a·x + (a - (a·x)²)·x/2 to twice the accuracy of x.
    if a.hi < 0
        throw(
            DomainError(
                "sqrt will only return a complex result if called with a complex argument.",
            ),
        )
    end
    if iszero(a)
        return zero(a)
    end
    if isinf(a.hi)
        return DoubleF64(Inf, 0.0)
    end
    x = inv(sqrt(a.hi))
    ax = a.hi * x
    return wide_add(ax, (a - square(ax)).hi * (x * 0.5))
end

# An infinite `hi` stands for itself and a finite `hi` with non-finite `lo` is NaN;
# normalized limbs order lexicographically and a NaN `hi` fails every comparison.
@inline function limbs(a::DoubleF64)
    isinf(a.hi) && return (a.hi, 0.0)
    isfinite(a.lo) && return (a.hi, a.lo)
    return (NaN, NaN)
end

function Base.:<(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi < b_hi || (a_hi == b_hi && a_lo < b_lo)
end

function Base.:<=(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi < b_hi || (a_hi == b_hi && a_lo <= b_lo)
end

# Without this the fallback is `===`, which separates `0.0` from `-0.0` in either
# limb and equates two NaNs.
@inline function Base.:(==)(a::DoubleF64, b::DoubleF64)
    a_hi, a_lo = limbs(a)
    b_hi, b_lo = limbs(b)
    return a_hi == b_hi && a_lo == b_lo
end

Base.:<(a::DoubleF64, b::Float64) = a < DoubleF64(b)
Base.:<(a::Float64, b::DoubleF64) = DoubleF64(a) < b
Base.:<=(a::DoubleF64, b::Float64) = a <= DoubleF64(b)
Base.:<=(a::Float64, b::DoubleF64) = DoubleF64(a) <= b
Base.:(==)(a::DoubleF64, b::Float64) = a == DoubleF64(b)
Base.:(==)(a::Float64, b::DoubleF64) = DoubleF64(a) == b

# Base's `==` with a `Rational` multiplies by the denominator and its `==` with a
# `BigInt` promotes to `BigFloat`; both round. The ordering is exact.
Base.:(==)(a::DoubleF64, q::Rational) = !isnan(a) && !(a < q) && !(q < a)
Base.:(==)(q::Rational, a::DoubleF64) = a == q
Base.:(==)(a::DoubleF64, n::BigInt) = a == Rational{BigInt}(n)
Base.:(==)(n::BigInt, a::DoubleF64) = a == n

# Base's `isequal` and `isless` for `AbstractFloat` build on `isnan`, `signbit`
# and `<`, which gives the IEEE total order with NaN last and -0.0 before 0.0.
Base.signbit(a::DoubleF64) = signbit(a.hi)

# `isequal` values hash alike: a NaN or a zero `lo` hashes as the `Float64` it
# equals, and any other value as the exact `BigFloat` sum `hi + lo`.
function Base.hash(a::DoubleF64, h::UInt)::UInt
    hi, lo = limbs(a)
    (iszero(lo) || isnan(hi)) && return hash(hi, h)
    m_hi, e_hi, d_hi = Base.decompose(hi)
    m_lo, e_lo, d_lo = Base.decompose(lo)
    shift = e_hi - e_lo
    if d_hi != 0 && d_lo != 0 && 0 <= shift <= 65
        num = Int128(d_hi) * (Int128(m_hi) << shift) + Int128(d_lo) * Int128(m_lo)
        iszero(num) && return hash(0.0, h)
        pow = e_lo
        nz = trailing_zeros(num)
        num >>= nz
        pow += nz
        left = (128 - leading_zeros(abs(num))) + pow
        if -1074 <= pow
            if 0 <= pow
                left <= 63 && return hash(Int64(num) << Int(pow), h)
                left <= 64 && !signbit(num) && return hash(UInt64(num) << Int(pow), h)
            end
            left <= 1024 && left - pow <= 53 && return hash(ldexp(Float64(num), pow), h)
        end
        h = Base.hash_integer(pow, h)
        h = Base.hash_integer(pow > 0 ? (num << (pow % 8)) : num, h)
        return h
    end
    return hash(big(hi) + big(lo), h)
end

Base.iszero(a::DoubleF64) = a.hi == 0.0 && a.lo == 0.0
Base.isone(a::DoubleF64) = a.hi == 1.0 && a.lo == 0.0
Base.abs(a::DoubleF64) = signbit(a.hi) ? -a : a

Base.eps(::DoubleF64) = double_eps
Base.eps(::Type{DoubleF64}) = double_eps

Base.floatmin(::Type{DoubleF64}) = 2.0041683600089728e-292  # = 2^(-1022 + 53)
Base.floatmax(::Type{DoubleF64}) =
    DoubleF64(1.79769313486231570815e+308, 9.97920154767359795037e+291)

# `Base.isnan(x::AbstractFloat) = x != x` already matches `limbs` without
# invalidating `isnan(::AbstractFloat)`. Exactly one of `isnan`, `isinf` and
# `isfinite` holds.
Base.isinf(a::DoubleF64) = isinf(a.hi)
Base.isfinite(a::DoubleF64) = isfinite(a.hi) & isfinite(a.lo)

# Disambiguate specific RoundingModes that Base defines methods for on AbstractFloat
Base.round(a::DoubleF64, ::RoundingMode{:Down}) = floor(a)
Base.round(a::DoubleF64, ::RoundingMode{:Up}) = ceil(a)
Base.round(a::DoubleF64, ::RoundingMode{:ToZero}) = trunc(a)
Base.round(a::DoubleF64, ::RoundingMode{:FromZero}) =
    iszero(a) ? a : (signbit(a) ? floor(a) : ceil(a))
Base.round(a::DoubleF64, ::RoundingMode{:NearestTiesAway}) =
    iszero(a) ? a : (signbit(a) ? ceil(a - DoubleF64(0.5)) : floor(a + DoubleF64(0.5)))
Base.round(a::DoubleF64, ::RoundingMode{:NearestTiesUp}) = round_nearest(a, RoundNearestTiesUp)
Base.round(a::DoubleF64, ::RoundingMode{:Nearest}) = round_nearest(a, RoundNearest)

@inline function round_nearest(a::DoubleF64, r::RoundingMode)
    isfinite(a.hi) || return DoubleF64(a.hi, 0.0)
    isfinite(a.lo) || return DoubleF64(NaN, NaN)
    hi = round(a.hi, r)
    lo = 0.0

    if hi == a.hi
        lo = round(a.lo, r)
        hi, lo = two_sum(hi, lo)
    elseif abs(hi - a.hi) == 0.5
        if a.lo > 0.0 && hi < a.hi
            hi += 1.0
        elseif a.lo < 0.0 && hi > a.hi
            hi -= 1.0
        end
    end

    return DoubleF64(hi, lo)
end

@inline function Base.round(a::DoubleF64, r::RoundingMode = RoundNearest)
    r == RoundDown && return floor(a)
    r == RoundUp && return ceil(a)
    r == RoundToZero && return trunc(a)
    r == RoundFromZero && return round(a, RoundFromZero)
    r == RoundNearestTiesAway && return round(a, RoundNearestTiesAway)
    r == RoundNearestTiesUp && return round_nearest(a, RoundNearestTiesUp)
    return round_nearest(a, r)
end

@inline function Base.floor(a::DoubleF64)
    isfinite(a.hi) || return DoubleF64(a.hi, 0.0)
    isfinite(a.lo) || return DoubleF64(NaN, NaN)
    hi = floor(a.hi)
    lo = 0.0

    if hi == a.hi
        lo = floor(a.lo)
        hi, lo = two_sum(hi, lo)
    end

    return DoubleF64(hi, lo)
end

# A broad `floor(::Type{I}, ::DoubleF64) where I <: Integer` invalidates like a broad
# `convert`, so integer rounding stays on concrete helpers.
@inline function floor_int64(a::DoubleF64)::Int64
    hi = floor(Int64, a.hi)
    lo = zero(Int64)
    if hi == a.hi
        lo = floor(Int64, a.lo)
    end
    return hi + lo
end

@inline function Base.ceil(a::DoubleF64)
    isfinite(a.hi) || return DoubleF64(a.hi, 0.0)
    isfinite(a.lo) || return DoubleF64(NaN, NaN)
    hi = ceil(a.hi)
    lo = 0.0

    if hi == a.hi
        lo = ceil(a.lo)
        hi, lo = two_sum(hi, lo)
    end

    return DoubleF64(hi, lo)
end

@inline function ceil_int64(a::DoubleF64)::Int64
    hi = ceil(Int64, a.hi)
    lo = zero(Int64)
    if hi == a.hi
        lo = ceil(Int64, a.lo)
    end
    return hi + lo
end

Base.trunc(a::DoubleF64) = a.hi >= 0.0 ? floor(a) : ceil(a)
trunc_int64(a::DoubleF64)::Int64 = a.hi >= 0.0 ? floor_int64(a) : ceil_int64(a)
Base.trunc(::Type{Int64}, a::DoubleF64)::Int64 = trunc_int64(a)
Base.isinteger(x::DoubleF64)::Bool = iszero(x - trunc(x))

# Base orders `Rational`s against `AbstractFloat`s through `decompose`. The exponent
# gap between the limbs is unbounded, so the exact numerator is a `BigInt`.
function Base.decompose(a::DoubleF64)::Tuple{BigInt, Int, Int}
    hi, lo = limbs(a)
    num1, pow1, den1 = Base.decompose(hi)
    (iszero(lo) || !isfinite(hi)) && return BigInt(num1), pow1, den1
    num2, pow2, den2 = Base.decompose(lo)
    pow = min(pow1, pow2)
    num = den1 * (BigInt(num1) << (pow1 - pow)) + den2 * (BigInt(num2) << (pow2 - pow))
    return abs(num), pow, signbit(num) ? -1 : 1
end

function Base.ldexp(a::DoubleF64, exp::Int)
    hi = ldexp(a.hi, exp)
    isfinite(hi) || return DoubleF64(hi, 0.0)
    return DoubleF64(hi, ldexp(a.lo, exp))
end

# Exact when `b` is a power of 2.
mul_pwr2(a::DoubleF64, b::Float64) = DoubleF64(a.hi * b, a.lo * b)

const INV_FACTORIAL = ntuple(
    n -> DoubleF64(one(BigFloat) / BigFloat(factorial(big(n)))), 32,
)
const double_log2 = DoubleF64(log(BigFloat(2)))
const LOG2_F64 = 0.6931471805599453
# exp overflows above log(prevfloat(Inf)) and flushes to zero below log(nextfloat(0)).
const EXP_MAX = 709.79
const EXP_MIN = -745.2

# The reduced argument in [-log2/2, log2/2] is scaled by 2⁻⁶ so the Taylor series
# converges in a few terms, then squared back up six times.
function Base.exp(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    a.hi >= EXP_MAX && return double_inf
    a.hi <= EXP_MIN && return zero(DoubleF64)
    iszero(a) && return one(DoubleF64)

    m = round(a.hi / LOG2_F64)
    r = mul_pwr2(a - double_log2 * m, 1 / 64)

    r2 = r * r
    s = r + mul_pwr2(r2, 0.5)
    p = r2 * r
    for n in 3:11
        s += p * INV_FACTORIAL[n]
        p = p * r
    end
    # Undo the 1/64 scaling: exp(2r) - 1 = 2(exp(r) - 1) + (exp(r) - 1)².
    for _ in 1:6
        s = mul_pwr2(s, 2.0) + s * s
    end
    return ldexp(s + 1.0, Int(m))
end

const SINCOS_TBL_S, SINCOS_TBL_C = let
    S = Vector{DoubleF64}(undef, 64)
    C = Vector{DoubleF64}(undef, 64)
    setprecision(BigFloat, 256) do
        for k in 0:63
            θ = BigFloat(k) * BigFloat(pi) / BigFloat(64)
            s = sin(θ)
            c = cos(θ)
            s_hi = Float64(s)
            c_hi = Float64(c)
            S[k + 1] = DoubleF64(s_hi, Float64(s - BigFloat(s_hi)))
            C[k + 1] = DoubleF64(c_hi, Float64(c - BigFloat(c_hi)))
        end
    end
    (Tuple(S), Tuple(C))
end
const INV_PI_OVER_64 = 64.0 / Float64(pi)
const PI_OVER_64_C1, PI_OVER_64_C2, PI_OVER_64_C3 = let
    setprecision(BigFloat, 256) do
        p = BigFloat(pi) / BigFloat(64)
        c1 = Float64(p)
        c2 = Float64(p - BigFloat(c1))
        c3 = Float64(p - BigFloat(c1) - BigFloat(c2))
        (c1, c2, c3)
    end
end
const S_C3 = INV_FACTORIAL[3]
const S_C5 = INV_FACTORIAL[5]
const S_C7 = INV_FACTORIAL[7]
const S_C9 = Float64(INV_FACTORIAL[9])
const S_C11 = Float64(INV_FACTORIAL[11])
const S_C13 = Float64(INV_FACTORIAL[13])
const C_C2 = INV_FACTORIAL[2]
const C_C4 = INV_FACTORIAL[4]
const C_C6 = INV_FACTORIAL[6]
const C_C8 = INV_FACTORIAL[8]
const C_C10 = Float64(INV_FACTORIAL[10])
const C_C12 = Float64(INV_FACTORIAL[12])

# Taylor series on |x| <= π/4 (used only for the cold 2^45 <= |a| < 2^53 fallback).
function sin_taylor(x::DoubleF64)::DoubleF64
    x2 = x * x
    s = x
    p = x
    for n in 3:2:31
        p = p * x2
        t = p * INV_FACTORIAL[n]
        s = isodd((n - 1) ÷ 2) ? s - t : s + t
    end
    return s
end

function cos_taylor(x::DoubleF64)::DoubleF64
    x2 = x * x
    s = one(DoubleF64)
    p = one(DoubleF64)
    for n in 2:2:30
        p = p * x2
        t = p * INV_FACTORIAL[n]
        s = isodd(n ÷ 2) ? s - t : s + t
    end
    return s
end

function Base.sincos(a::DoubleF64)::Tuple{DoubleF64, DoubleF64}
    isfinite(a) || return (double_nan, double_nan)
    iszero(a) && return (zero(DoubleF64), one(DoubleF64))

    # Reducing `a` by 2π leaves an absolute error of ~|a|·2⁻¹⁰⁶, so past 2⁵³ the angle
    # is summed from its two limbs, each reduced exactly by Base.
    if abs(a.hi) >= 0x1p53
        shi, chi = sincos(a.hi)
        slo, clo = sincos(a.lo)
        return (
            DoubleF64(shi * clo + chi * slo),
            DoubleF64(chi * clo - shi * slo),
        )
    end

    if abs(a.hi) < 0x1p45
        kf = round(a.hi * INV_PI_OVER_64)
        # Exact 3-limb Cody-Waite reduction to |r| <= π/128 (< 0.0246).
        p1_hi, p1_lo = two_prod(kf, PI_OVER_64_C1)
        p2_hi, p2_lo = two_prod(kf, PI_OVER_64_C2)
        r = ((a - DoubleF64(p1_hi, p1_lo)) - DoubleF64(p2_hi, p2_lo)) - DoubleF64(kf * PI_OVER_64_C3)
        r2 = square(r)
        r2f = r2.hi

        sp_hi = muladd(-r2f, muladd(-r2f, S_C13, S_C11), S_C9)
        sp = S_C7 - r2 * DoubleF64(sp_hi)
        sp = S_C5 - r2 * sp
        sp = S_C3 - r2 * sp
        sr = r - (r * r2) * sp

        cp_hi = muladd(-r2f, C_C12, C_C10)
        cp = C_C8 - r2 * DoubleF64(cp_hi)
        cp = C_C6 - r2 * cp
        cp = C_C4 - r2 * cp
        cp = C_C2 - r2 * cp
        cr_m1 = -(r2 * cp)

        q = Int(mod(Int64(kf), Int64(128)))
        neg = q >= 64
        idx = (neg ? q - 64 : q) + 1
        sk = @inbounds SINCOS_TBL_S[idx]
        ck = @inbounds SINCOS_TBL_C[idx]
        s = sk + (sk * cr_m1 + ck * sr)
        c = ck + (ck * cr_m1 - sk * sr)
        return neg ? (-s, -c) : (s, c)
    end

    t = a - double_2pi * round(a / double_2pi)
    quadrant = round(t / double_pi2)
    t = t - double_pi2 * quadrant
    s = sin_taylor(t)
    c = cos_taylor(t)

    j = mod(Int(trunc_int64(quadrant)), 4)
    j == 0 && return (s, c)
    j == 1 && return (c, -s)
    j == 2 && return (-s, -c)
    return (-c, s)
end

Base.sin(a::DoubleF64)::DoubleF64 = sincos(a)[1]
Base.cos(a::DoubleF64)::DoubleF64 = sincos(a)[2]

# Past this magnitude e^-|a| sits below the double-double ulp of e^|a|, so both
# functions equal e^|a|/2 and forming `e ± 1/e` would yield NaN.
const SINH_LARGE = 40.0

function Base.cosh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isinf(a) && return double_inf
    iszero(a) && return one(DoubleF64)
    abs(a.hi) > SINH_LARGE && return exp(abs(a) - double_log2)
    e = exp(a)
    return mul_pwr2(e + inv(e), 0.5)
end

function Base.sinh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isinf(a) && return a.hi > 0.0 ? double_inf : -double_inf
    iszero(a) && return zero(DoubleF64)
    if abs(a.hi) > SINH_LARGE
        s = exp(abs(a) - double_log2)
        return a.hi > 0.0 ? s : -s
    end
    if abs(a.hi) > 0.05
        e = exp(a)
        return mul_pwr2(e - inv(e), 0.5)
    end
    # (e - 1/e)/2 cancels catastrophically near zero, so sum the series directly.
    x2 = a * a
    s = a
    p = a
    for n in 3:2:17
        p = p * x2
        s += p * INV_FACTORIAL[n]
    end
    return s
end

# Past this magnitude `1 - |tanh a| = 2e^(-2|a|)` sits below the double-double ulp
# of 1, so tanh saturates.
const TANH_SATURATE = 40.0

function Base.tanh(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    iszero(a) && return zero(a)
    if abs(a.hi) > TANH_SATURATE
        return a.hi > 0.0 ? one(DoubleF64) : -one(DoubleF64)
    end
    if abs(a.hi) > 0.05
        e = exp(a)
        e_inv = inv(e)
        return (e - e_inv) / (e + e_inv)
    end
    # `e ∓ 1/e` loses its leading digits near zero, where `sinh` sums a series
    # instead and `cosh = sqrt(1 + sinh²)` inherits that accuracy.
    s = sinh(a)
    return s / sqrt(one(DoubleF64) + square(s))
end

# One Newton step on `exp` from a `Float64` seed doubles the ~53 correct bits to
# the full double-double width.
function Base.log(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    isone(a) && return zero(DoubleF64)
    iszero(a) && return -double_inf
    a.hi < 0.0 && throw(DomainError(a, "log of a negative DoubleF64 is not real"))
    isinf(a) && return double_inf

    # The Newton step evaluates `exp(-x)`, which underflows the double-double range
    # (`floatmin(DoubleF64) = 2e-292`) and loses the low limb once `a` leaves it.
    k = exponent(a.hi)
    m = ldexp(a, -k)

    # The correction is a difference of two values near 1, so `log(m)` carries the
    # absolute accuracy of `m * exp(-x)` (~2⁻¹⁰⁵), not its relative accuracy.
    x = DoubleF64(log(m.hi))
    x = x + m * exp(-x) - 1.0
    return x + double_log2 * k
end

# One Newton step on whichever of `sin` or `cos` has the larger derivative at the
# `Float64` seed angle doubles its ~53 correct bits.
function Base.atan(y::DoubleF64, x::DoubleF64)::DoubleF64
    (isnan(x) || isnan(y)) && return double_nan
    if isinf(x) || isinf(y)
        sy = isinf(y) ? sign(y.hi) : 0.0
        sx = isinf(x) ? sign(x.hi) : 0.0
        iszero(sx) && return sy > 0.0 ? double_pi2 : -double_pi2
        if iszero(sy)
            sx > 0.0 && return DoubleF64(copysign(0.0, y.hi))
            return signbit(y) ? -double_pi : double_pi
        end
        sx == sy && return sy > 0.0 ? double_pi4 : -double_3pi4
        return sy > 0.0 ? double_3pi4 : -double_pi4
    end
    # A zero `y` keeps its sign, and the sign of `x` (signed zeros included)
    # selects between the positive axis and π.
    if iszero(y)
        signbit(x.hi) || return DoubleF64(copysign(0.0, y.hi))
        return signbit(y.hi) ? -double_pi : double_pi
    end
    iszero(x) && return y.hi > 0.0 ? double_pi2 : -double_pi2
    iszero(x - y) && return y.hi > 0.0 ? double_pi4 : -double_3pi4
    iszero(x + y) && return y.hi > 0.0 ? double_3pi4 : -double_pi4

    # Scale out the common exponent whenever either coordinate approaches the IEEE-754 extremes
    # so products cannot overflow or flush their low limbs into subnormals.
    ax_hi = abs(x.hi)
    ay_hi = abs(y.hi)
    m = max(ax_hi, ay_hi)
    mn = min(ax_hi, ay_hi)
    if 0x1p-900 <= mn && m <= 0x1p900
        xs, ys = x, y
    else
        e = exponent(m)
        xs = ldexp(x, -e)
        ys = ldexp(y, -e)
    end

    z = DoubleF64(atan(ys.hi, xs.hi))
    s, c = sincos(z)
    # tan(atan(ys, xs) - z) = (ys*c - xs*s) / (xs*c + ys*s) = δ + O(δ³) with |δ| < 2⁻⁵²,
    # so one Float64 division resolves the low 53 bits without `sqrt` or DD divisions.
    num = ys * c - xs * s
    den = xs * c + ys * s
    return z + DoubleF64(num.hi / den.hi)
end

Base.atan(a::DoubleF64)::DoubleF64 = atan(a, one(DoubleF64))

function Base.tan(a::DoubleF64)::DoubleF64
    s, c = sincos(a)
    iszero(c) && return double_inf
    return s / c
end

function Base.asin(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    abs(a) > 1.0 && throw(DomainError(a, "asin is defined on [-1, 1]"))
    a == 1.0 && return double_pi2
    a == -1.0 && return -double_pi2
    return atan(a, sqrt(one(DoubleF64) - square(a)))
end

function Base.acos(a::DoubleF64)::DoubleF64
    isnan(a) && return double_nan
    abs(a) > 1.0 && throw(DomainError(a, "acos is defined on [-1, 1]"))
    a == 1.0 && return zero(DoubleF64)
    a == -1.0 && return double_pi
    return atan(sqrt(one(DoubleF64) - square(a)), a)
end

# Base's versions of the complex methods below route through `log1p`, `asinh` and
# `typemax`, whose thresholds are tuned to `Float64`.

function Base.hypot(x::DoubleF64, y::DoubleF64)::DoubleF64
    ax = abs(x)
    ay = abs(y)
    (isinf(ax) || isinf(ay)) && return double_inf
    (isnan(ax) || isnan(ay)) && return double_nan
    hi, lo = ax >= ay ? (ax, ay) : (ay, ax)
    iszero(hi) && return zero(DoubleF64)
    if 0x1p-480 <= hi.hi <= 0x1p480
        return sqrt(square(hi) + square(lo))
    end
    # Scale out the common exponent so `hi² + lo²` cannot overflow or flush.
    e = exponent(hi.hi)
    hs = ldexp(hi, -e)
    ls = ldexp(lo, -e)
    return ldexp(sqrt(square(hs) + square(ls)), e)
end

function Base.log(z::ComplexDF64)::ComplexDF64
    x, y = reim(z)
    ax, ay = abs(x), abs(y)
    hi = ax >= ay ? ax : ay
    re = if 0x1p-480 <= hi.hi <= 0x1p480 && isfinite(ax) && isfinite(ay)
        mul_pwr2(log(square(ax) + square(ay)), 0.5)
    else
        log(hypot(x, y))
    end
    return ComplexDF64(re, atan(y, x))
end

@inline function sinhcosh(a::DoubleF64)::Tuple{DoubleF64, DoubleF64}
    isnan(a) && return (double_nan, double_nan)
    iszero(a) && return (zero(DoubleF64), one(DoubleF64))
    isinf(a) && return (a.hi > 0.0 ? double_inf : -double_inf, double_inf)
    if abs(a.hi) > SINH_LARGE
        s = exp(abs(a) - double_log2)
        return (a.hi > 0.0 ? s : -s, s)
    end
    if abs(a.hi) > 0.05
        e = exp(a)
        e_inv = inv(e)
        return (mul_pwr2(e - e_inv, 0.5), mul_pwr2(e + e_inv, 0.5))
    end
    s = sinh(a)
    return (s, sqrt(one(DoubleF64) + square(s)))
end

# Base's `_cpow` needs a real `^` on the limbs, which has no direct algorithm here.
function Base.:^(z::ComplexDF64, w::ComplexDF64)::ComplexDF64
    if iszero(z)
        iszero(w) && return one(ComplexDF64)
        return real(w).hi > 0.0 ? zero(ComplexDF64) :
            ComplexDF64(double_nan, double_nan)
    end
    return exp(w * log(z))
end

# tan(x + iy) = (sin 2x + i sinh 2y) / (cos 2x + cosh 2y)
function Base.tan(z::ComplexDF64)::ComplexDF64
    x = real(z)
    y = imag(z)
    # cosh 2y dominates every other term, leaving ±i (unless x is NaN).
    if abs(y.hi) > TANH_SATURATE && !isnan(x)
        return ComplexDF64(zero(DoubleF64), DoubleF64(sign(y.hi)))
    end
    sh, ch = sinhcosh(mul_pwr2(y, 2.0))
    s, c = sincos(mul_pwr2(x, 2.0))
    inv_d = inv(c + ch)
    return ComplexDF64(s * inv_d, sh * inv_d)
end

# tanh(x + iy) = (sinh 2x + i sin 2y) / (cosh 2x + cos 2y)
function Base.tanh(z::ComplexDF64)::ComplexDF64
    x = real(z)
    y = imag(z)
    if abs(x.hi) > TANH_SATURATE && !isnan(y)
        return ComplexDF64(DoubleF64(sign(x.hi)), zero(DoubleF64))
    end
    sh, ch = sinhcosh(mul_pwr2(x, 2.0))
    s, c = sincos(mul_pwr2(y, 2.0))
    inv_d = inv(ch + c)
    return ComplexDF64(sh * inv_d, s * inv_d)
end

# asin(z) = -i log(iz + √(1 - z²)), acos(z) = -i log(z + i√(1 - z²)); near the origin
# only absolute accuracy survives: `asin(1e-8)` is relative-accurate to ~1e-24.
function Base.asin(z::ComplexDF64)::ComplexDF64
    r = sqrt(one(ComplexDF64) - z * z)
    w = log(ComplexDF64(real(r) - imag(z), imag(r) + real(z)))
    return ComplexDF64(imag(w), -real(w))
end

function Base.acos(z::ComplexDF64)::ComplexDF64
    r = sqrt(one(ComplexDF64) - z * z)
    w = log(ComplexDF64(real(z) - imag(r), imag(z) + real(r)))
    return ComplexDF64(imag(w), -real(w))
end

# atan(z) = (1 / 2i) log((1 + iz) / (1 - iz)), cut along Re z = 0, |Im z| ≥ 1.
function Base.atan(z::ComplexDF64)::ComplexDF64
    x, y = real(z), imag(z)
    iszero(y) && return ComplexDF64(atan(x), y)
    if iszero(x)
        isnan(y) && return ComplexDF64(double_nan, double_nan)
        isinf(y) && return ComplexDF64(
            signbit(x.hi) ? -double_pi2 : double_pi2,
            DoubleF64(copysign(0.0, y.hi)),
        )
        ay = abs(y)
        re_part = ay > one(DoubleF64) ? (signbit(x.hi) ? -double_pi2 : double_pi2) : x
        im_part = ay == one(DoubleF64) ? DoubleF64(copysign(Inf, y.hi)) :
            mul_pwr2(log(abs((one(DoubleF64) + y) / (one(DoubleF64) - y))), 0.5)
        return ComplexDF64(re_part, im_part)
    end
    u = ComplexDF64(one(DoubleF64) - y, x)
    v = ComplexDF64(one(DoubleF64) + y, -x)
    w = log(u / v)
    return ComplexDF64(mul_pwr2(imag(w), 0.5), mul_pwr2(-real(w), 0.5))
end

function Base.show(io::IO, x::DoubleF64)
    return Printf.@printf io "%.32g" big(x)
end
