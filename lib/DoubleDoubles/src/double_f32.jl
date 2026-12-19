# Double-single (`DoubleF32`) arithmetic for FP32-only GPU backends (about 14 decimal digits).

@inline function quick_two_sum_f32(a::Float32, b::Float32)
    s = a + b
    e = b - (s - a)
    return s, e
end

@inline function two_sum_f32(a::Float32, b::Float32)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e
end

@inline function two_diff_f32(a::Float32, b::Float32)
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return s, e
end

@inline function two_prod_f32(a::Float32, b::Float32)
    p = a * b
    e = fma(a, b, -p)
    return p, e
end

"""
    DoubleF32 <: AbstractFloat

Double-single floating-point number represented as the unevaluated sum of two
`Float32` values (`hi` and `lo`), giving approximately 14 decimal digits of precision
using only 32-bit floating-point hardware operations.

`DoubleF32` keeps the exponent range of `Float32`: `lo` turns subnormal once
`|hi|` falls below about `1e-31`, and the relative precision degrades from there
to that of `Float32` and below. Mixing with `Float64` has no promotion, so arithmetic
with a `Float64` operand throws; convert explicitly.
"""
struct DoubleF32 <: AbstractFloat
    hi::Float32
    lo::Float32
    DoubleF32(hi::Float32, lo::Float32) = new(hi, lo)
end

DoubleF32(hi::Real, lo::Real) = DoubleF32(Float32(hi), Float32(lo))

"""
    ComplexDF32

`Complex{DoubleF32}`, a complex number with double-single real and imaginary parts.
"""
const ComplexDF32 = Complex{DoubleF32}

DoubleF32(x::DoubleF32) = x
DoubleF32(x::Float32) = DoubleF32(x, 0.0f0)
function DoubleF32(x::Float64)
    hi = Float32(x)
    isfinite(hi) || return DoubleF32(hi, 0.0f0)
    return DoubleF32(hi, Float32(x - Float64(hi)))
end
DoubleF32(x::Integer) = DoubleF32(Float64(x))

Base.zero(::DoubleF32) = DoubleF32(0.0f0, 0.0f0)
Base.zero(::Type{DoubleF32}) = DoubleF32(0.0f0, 0.0f0)
Base.one(::DoubleF32) = DoubleF32(1.0f0, 0.0f0)
Base.one(::Type{DoubleF32}) = DoubleF32(1.0f0, 0.0f0)

Base.Float32(a::DoubleF32) = a.hi
Base.Float64(a::DoubleF32) = Float64(a.hi) + Float64(a.lo)

Base.promote_rule(::Type{DoubleF32}, ::Type{Float32}) = DoubleF32
Base.promote_rule(::Type{DoubleF32}, ::Type{<:Integer}) = DoubleF32

Base.isfinite(a::DoubleF32) = isfinite(a.hi) && isfinite(a.lo)
Base.isnan(a::DoubleF32) = isnan(a.hi) || isnan(a.lo)
Base.isinf(a::DoubleF32) = isinf(a.hi)
Base.iszero(a::DoubleF32) = iszero(a.hi) && iszero(a.lo)
Base.signbit(a::DoubleF32) = signbit(a.hi)
Base.abs(a::DoubleF32) = a.hi < 0.0f0 ? DoubleF32(-a.hi, -a.lo) : a
Base.:-(a::DoubleF32) = DoubleF32(-a.hi, -a.lo)

Base.:(==)(a::DoubleF32, b::DoubleF32) = a.hi == b.hi && a.lo == b.lo
Base.:<(a::DoubleF32, b::DoubleF32) = a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo)
Base.:<=(a::DoubleF32, b::DoubleF32) = a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo)

@inline function Base.:+(a::DoubleF32, b::DoubleF32)
    hi, lo = two_sum_f32(a.hi, b.hi)
    lo += a.lo + b.lo
    hi, lo = quick_two_sum_f32(hi, lo)
    return DoubleF32(hi, lo)
end

@inline function Base.:+(a::DoubleF32, b::Float32)
    hi, lo = two_sum_f32(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum_f32(hi, lo)
    return DoubleF32(hi, lo)
end
Base.:+(a::Float32, b::DoubleF32) = b + a

@inline function Base.:-(a::DoubleF32, b::DoubleF32)
    hi, lo = two_diff_f32(a.hi, b.hi)
    lo += a.lo - b.lo
    hi, lo = quick_two_sum_f32(hi, lo)
    return DoubleF32(hi, lo)
end

@inline function Base.:-(a::DoubleF32, b::Float32)
    hi, lo = two_diff_f32(a.hi, b)
    lo += a.lo
    hi, lo = quick_two_sum_f32(hi, lo)
    return DoubleF32(hi, lo)
end

@inline function Base.:-(a::Float32, b::DoubleF32)
    hi, lo = two_diff_f32(a, b.hi)
    lo -= b.lo
    hi, lo = quick_two_sum_f32(hi, lo)
    return DoubleF32(hi, lo)
end

@inline function Base.:*(a::DoubleF32, b::DoubleF32)
    p1, p2 = two_prod_f32(a.hi, b.hi)
    p2 += a.hi * b.lo + a.lo * b.hi
    p1, p2 = quick_two_sum_f32(p1, p2)
    return DoubleF32(p1, p2)
end

@inline function Base.:*(a::DoubleF32, b::Float32)
    p1, p2 = two_prod_f32(a.hi, b)
    p2 += a.lo * b
    p1, p2 = quick_two_sum_f32(p1, p2)
    return DoubleF32(p1, p2)
end
Base.:*(a::Float32, b::DoubleF32) = b * a

@inline function Base.:/(a::DoubleF32, b::DoubleF32)
    q1 = a.hi / b.hi
    r = a - b * q1
    q2 = r.hi / b.hi
    r = r - b * q2
    q3 = r.hi / b.hi
    q1, q2 = quick_two_sum_f32(q1, q2)
    return DoubleF32(q1, q2) + q3
end

@inline Base.inv(a::DoubleF32) = DoubleF32(1.0f0, 0.0f0) / a

@inline function Base.sqrt(a::DoubleF32)
    iszero(a.hi) && return DoubleF32(0.0f0, 0.0f0)
    (a.hi < 0.0f0 || !isfinite(a.hi)) && return DoubleF32(sqrt(a.hi), 0.0f0)
    x = inv(sqrt(a.hi))
    ax = DoubleF32(a.hi * x, 0.0f0)
    return ax + (a - ax * ax) * (0.5f0 * x)
end

@inline function Base.inv(z::ComplexDF32)::ComplexDF32
    x, y = reim(z)
    m = max(abs(x.hi), abs(y.hi))
    if iszero(m) || !isfinite(m)
        r = isinf(m) ? 0.0f0 : NaN32
        return ComplexDF32(
            DoubleF32(copysign(r, x.hi), 0.0f0), DoubleF32(-copysign(r, y.hi), 0.0f0),
        )
    end
    k = exponent(m)
    xs = DoubleF32(ldexp(x.hi, -k), ldexp(x.lo, -k))
    ys = DoubleF32(ldexp(y.hi, -k), ldexp(y.lo, -k))
    d = xs * xs + ys * ys
    inv_d = inv(d)
    rx = xs * inv_d
    ry = -(ys * inv_d)
    return ComplexDF32(
        DoubleF32(ldexp(rx.hi, -k), ldexp(rx.lo, -k)),
        DoubleF32(ldexp(ry.hi, -k), ldexp(ry.lo, -k)),
    )
end
