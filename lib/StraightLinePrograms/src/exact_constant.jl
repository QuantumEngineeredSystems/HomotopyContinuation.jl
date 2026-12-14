# The exact value of a numeric constant of an expression or a tape.
#
# `BigExactConstant` is the public/extension representation exposed on compiled
# `InstructionSequence`s (`tape_constant`). Internally, `ExactConstant` keeps
# values whose odd mantissa and odd denominator fit in `Int64` (with a separate
# `Int32` binary exponent) inline (`re_d != 0`, `big_parts === EMPTY_BIG_PARTS`),
# avoiding `BigInt` and `MPFR` allocations for integers, `Float64` literals, and
# ordinary rationals, and populates `big_parts` (`re_d == 0`) only on overflow.
# The two representations are disjoint: `big_parts` is never used for a value
# representable inline.

const BigExactConstant = Complex{Rational{BigInt}}
const EMPTY_BIG_PARTS = BigInt[]

struct ExactConstant
    re_n::Int64
    re_d::Int64
    im_n::Int64
    im_d::Int64
    re_e::Int32
    im_e::Int32
    big_parts::Vector{BigInt}
end

@inline is_small_exact(c::ExactConstant)::Bool = c.re_d != 0

@inline small_exact(
    rn::Int64, rd::Int64, re::Int32,
    in_::Int64 = Int64(0), id::Int64 = Int64(1), ie::Int32 = Int32(0),
)::ExactConstant = ExactConstant(rn, rd, in_, id, re, ie, EMPTY_BIG_PARTS)

@noinline function big_exact(z::BigExactConstant)::ExactConstant
    re = real(z)
    im = imag(z)
    return ExactConstant(
        Int64(0), Int64(0), Int64(0), Int64(0), Int32(0), Int32(0),
        BigInt[numerator(re), denominator(re), numerator(im), denominator(im)],
    )
end

@noinline function big_exact_value(c::ExactConstant)::BigExactConstant
    bp = c.big_parts
    return BigExactConstant(
        Base.unsafe_rational(bp[1], bp[2]),
        Base.unsafe_rational(bp[3], bp[4]),
    )
end

@inline function Base.:(==)(a::ExactConstant, b::ExactConstant)::Bool
    if is_small_exact(a)
        is_small_exact(b) || return false
        return a.re_n == b.re_n && a.re_d == b.re_d && a.re_e == b.re_e &&
            a.im_n == b.im_n && a.im_d == b.im_d && a.im_e == b.im_e
    end
    is_small_exact(b) && return false
    return a.big_parts == b.big_parts
end

@inline Base.isequal(a::ExactConstant, b::ExactConstant)::Bool = (a == b)

const ZERO_EXACT = small_exact(Int64(0), Int64(1), Int32(0))
const ONE_EXACT = small_exact(Int64(1), Int64(1), Int32(0))
const MINUS_ONE_EXACT = small_exact(Int64(-1), Int64(1), Int32(0))
const TWO_EXACT = small_exact(Int64(1), Int64(1), Int32(1))
const HALF_EXACT = small_exact(Int64(1), Int64(1), Int32(-1))
const IM_EXACT = small_exact(Int64(0), Int64(1), Int32(0), Int64(1), Int64(1), Int32(0))
const MINUS_IM_EXACT = small_exact(Int64(0), Int64(1), Int32(0), Int64(-1), Int64(1), Int32(0))

Base.zero(::Type{ExactConstant})::ExactConstant = ZERO_EXACT
Base.zero(::ExactConstant)::ExactConstant = ZERO_EXACT
Base.one(::Type{ExactConstant})::ExactConstant = ONE_EXACT
Base.one(::ExactConstant)::ExactConstant = ONE_EXACT

# Package-owned 64-bit structural hash (FNV-1a with SplitMix64 finalizer), so canonical
# ordering and compiled instruction order do not depend on Julia's `Base.hash`.
const STRUCT_HASH_OFFSET = UInt64(0xcbf29ce484222325)
const STRUCT_HASH_PRIME = UInt64(0x00000100000001b3)

@inline mix_u64(h::UInt64, x::UInt64)::UInt64 = (h ⊻ x) * STRUCT_HASH_PRIME
@inline mix_int(h::UInt64, x::Integer)::UInt64 = mix_u64(h, reinterpret(UInt64, Int64(x)))

@inline function mix_f64(h::UInt64, x::Float64)::UInt64
    bits = isnan(x) ? UInt64(0x7ff8000000000000) : reinterpret(UInt64, x + 0.0)
    return mix_u64(h, bits)
end

@inline mix_complex(h::UInt64, z::ComplexF64)::UInt64 =
    mix_f64(mix_f64(h, real(z)), imag(z))

@inline function mix_bigint(h::UInt64, x::BigInt)::UInt64
    if typemin(Int64) <= x <= typemax(Int64)
        v = Int64(x)
        h = mix_u64(h, v < 0 ? UInt64(1) : UInt64(0))
        return mix_u64(h, reinterpret(UInt64, v < 0 ? -unsigned(v) : unsigned(v)))
    end
    h = mix_u64(h, x < 0 ? UInt64(1) : UInt64(0))
    n = abs(x)
    while !iszero(n)
        h = mix_u64(h, UInt64(n & 0xffffffffffffffff))
        n >>= 64
    end
    return h
end

@inline mix_rational(h::UInt64, r::Rational{BigInt})::UInt64 =
    mix_bigint(mix_bigint(h, numerator(r)), denominator(r))

@inline function mix_i64_signed(h::UInt64, v::Int64)::UInt64
    h = mix_u64(h, v < 0 ? UInt64(1) : UInt64(0))
    return mix_u64(h, reinterpret(UInt64, v < 0 ? -unsigned(v) : unsigned(v)))
end

@inline function mix_u64_shifted(h::UInt64, mag::UInt64, shift::Int, neg::Bool)::UInt64
    h = mix_u64(h, neg ? UInt64(1) : UInt64(0))
    full_words = shift >> 6
    bit_rem = shift & 63
    for _ in 1:full_words
        h = mix_u64(h, UInt64(0))
    end
    if bit_rem == 0
        h = mix_u64(h, mag)
    else
        lo = mag << bit_rem
        hi = mag >> (64 - bit_rem)
        h = mix_u64(h, lo)
        hi != 0 && (h = mix_u64(h, hi))
    end
    return h
end

@inline function mix_small_part(h::UInt64, n::Int64, d::Int64, e::Int32)::UInt64
    n == 0 && return mix_i64_signed(mix_i64_signed(h, Int64(0)), Int64(1))
    mag_n = unsigned(abs(n))
    mag_d = unsigned(d)
    if e == 0
        return mix_i64_signed(mix_i64_signed(h, n), d)
    elseif e > 0
        h = mix_u64_shifted(h, mag_n, Int(e), n < 0)
        return mix_i64_signed(h, d)
    else
        h = mix_i64_signed(h, n)
        return mix_u64_shifted(h, mag_d, -Int(e), false)
    end
end

@noinline function mix_big_parts(h::UInt64, bp::Vector{BigInt})::UInt64
    h = mix_bigint(mix_bigint(h, bp[1]), bp[2])
    return mix_bigint(mix_bigint(h, bp[3]), bp[4])
end

@inline function mix_exact_constant(h::UInt64, c::ExactConstant)::UInt64
    if is_small_exact(c)
        return mix_small_part(
            mix_small_part(h, c.re_n, c.re_d, c.re_e),
            c.im_n, c.im_d, c.im_e,
        )
    end
    return mix_big_parts(h, c.big_parts)
end

@inline function finalize_u64(h::UInt64)::UInt64
    h = (h ⊻ (h >> 30)) * UInt64(0xbf58476d1ce4e5b9)
    h = (h ⊻ (h >> 27)) * UInt64(0x94d049bb133111eb)
    return h ⊻ (h >> 31)
end

Base.hash(c::ExactConstant, h::UInt)::UInt =
    hash(finalize_u64(mix_exact_constant(STRUCT_HASH_OFFSET, c)), h)

@inline function small_part_from_int64(x::Int64)::Tuple{Int64, Int64, Int32}
    x == 0 && return (Int64(0), Int64(1), Int32(0))
    x == typemin(Int64) && return (Int64(-1), Int64(1), Int32(63))
    tz = trailing_zeros(x)
    return (x >> tz, Int64(1), Int32(tz))
end

@inline function small_part_from_f64(x::Float64)::Tuple{Int64, Int64, Int32}
    bits = reinterpret(UInt64, x)
    raw_exp = Int((bits >> 52) & 0x07ff)
    raw_exp == 0x07ff && throw(ArgumentError("expected a finite Float64, got $x"))
    iszero(x) && return (Int64(0), Int64(1), Int32(0))
    neg = (bits >> 63) != 0
    frac = bits & 0x000f_ffff_ffff_ffff
    if raw_exp == 0
        man = Int64(frac)
        exp2 = Int32(-1074)
    else
        man = Int64(frac | (UInt64(1) << 52))
        exp2 = Int32(raw_exp - 1075)
    end
    tz = trailing_zeros(man)
    n = man >> tz
    return (neg ? -n : n, Int64(1), exp2 + Int32(tz))
end

function try_small_part(r::Rational{BigInt})::Tuple{Bool, Int64, Int64, Int32}
    num = numerator(r)
    iszero(num) && return (true, Int64(0), Int64(1), Int32(0))
    den = denominator(r)
    tz_n = trailing_zeros(num)
    tz_d = trailing_zeros(den)
    exp2 = tz_n - tz_d
    (typemin(Int32) <= exp2 <= typemax(Int32)) ||
        return (false, Int64(0), Int64(1), Int32(0))
    (ndigits(num; base = 2) - tz_n <= 63 && ndigits(den; base = 2) - tz_d <= 63) ||
        return (false, Int64(0), Int64(1), Int32(0))
    odd_num = Int64(tz_n == 0 ? num : (num >> tz_n))
    odd_den = Int64(tz_d == 0 ? den : (den >> tz_d))
    return (true, odd_num, odd_den, Int32(exp2))
end

function exact_from_big(z::BigExactConstant)::ExactConstant
    ok_r, rn, rd, re = try_small_part(real(z))
    ok_r || return big_exact(z)
    ok_i, in_, id, ie = try_small_part(imag(z))
    ok_i || return big_exact(z)
    return small_exact(rn, rd, re, in_, id, ie)
end

function part_to_big(n::Int64, d::Int64, e::Int32)::Rational{BigInt}
    n == 0 && return zero(Rational{BigInt})
    bn = BigInt(n)
    bd = BigInt(d)
    if e > 0
        return Base.unsafe_rational(bn << Int(e), bd)
    elseif e < 0
        return Base.unsafe_rational(bn, bd << (-Int(e)))
    else
        return Base.unsafe_rational(bn, bd)
    end
end

function to_big_exact(c::ExactConstant)::BigExactConstant
    if is_small_exact(c)
        return BigExactConstant(
            part_to_big(c.re_n, c.re_d, c.re_e),
            part_to_big(c.im_n, c.im_d, c.im_e),
        )
    end
    return big_exact_value(c)
end

@inline exact_constant(c::ExactConstant)::ExactConstant = c

@inline function exact_constant(x::Int64)::ExactConstant
    x == 0 && return ZERO_EXACT
    x == 1 && return ONE_EXACT
    x == -1 && return MINUS_ONE_EXACT
    x == 2 && return TWO_EXACT
    rn, rd, re = small_part_from_int64(x)
    return small_exact(rn, rd, re)
end

@inline function exact_constant(x::Integer)::ExactConstant
    typemin(Int64) <= x <= typemax(Int64) && return exact_constant(Int64(x))
    return exact_from_big(BigExactConstant(x))
end

@inline function exact_constant(x::Float64)::ExactConstant
    rn, rd, re = small_part_from_f64(x)
    return small_exact(rn, rd, re)
end
@inline exact_constant(x::Float32)::ExactConstant = exact_constant(Float64(x))
@inline exact_constant(x::Float16)::ExactConstant = exact_constant(Float64(x))

@inline function try_small_part_i64_rat(num::Int64, den::Int64)::Tuple{Int64, Int64, Int32}
    num == 0 && return (Int64(0), Int64(1), Int32(0))
    tz_n = num == typemin(Int64) ? 63 : trailing_zeros(num)
    odd_n = num == typemin(Int64) ? Int64(-1) : (num >> tz_n)
    tz_d = trailing_zeros(den)
    odd_d = den >> tz_d
    return (odd_n, odd_d, Int32(tz_n - tz_d))
end

function exact_constant(r::Rational{T})::ExactConstant where {T <: Integer}
    num = numerator(r)
    den = denominator(r)
    if typemin(Int64) <= num <= typemax(Int64) && 1 <= den <= typemax(Int64)
        rn, rd, re = try_small_part_i64_rat(Int64(num), Int64(den))
        return small_exact(rn, rd, re)
    end
    return exact_from_big(BigExactConstant(r))
end

exact_constant(x::Real)::ExactConstant = exact_from_big(BigExactConstant(x))

function exact_constant(re::Real, im::Real)::ExactConstant
    cr = exact_constant(re)
    ci = exact_constant(im)
    if is_small_exact(cr) && is_small_exact(ci)
        return small_exact(cr.re_n, cr.re_d, cr.re_e, ci.re_n, ci.re_d, ci.re_e)
    end
    return exact_from_big(BigExactConstant(real(to_big_exact(cr)), real(to_big_exact(ci))))
end

exact_constant(z::Complex)::ExactConstant = exact_constant(real(z), imag(z))

@inline Base.iszero(c::ExactConstant)::Bool =
    is_small_exact(c) && c.re_n == 0 && c.im_n == 0

@inline Base.isone(c::ExactConstant)::Bool =
    is_small_exact(c) && c.re_n == 1 && c.re_d == 1 && c.re_e == 0 && c.im_n == 0

@inline is_minus_one(c::ExactConstant)::Bool =
    is_small_exact(c) && c.re_n == -1 && c.re_d == 1 && c.re_e == 0 && c.im_n == 0

@inline is_two(c::ExactConstant)::Bool =
    is_small_exact(c) && c.re_n == 1 && c.re_d == 1 && c.re_e == 1 && c.im_n == 0

@inline Base.isreal(c::ExactConstant)::Bool =
    is_small_exact(c) ? (c.im_n == 0) : iszero(c.big_parts[3])

@inline is_real_negative(c::ExactConstant)::Bool =
    is_small_exact(c) ? (c.im_n == 0 && c.re_n < 0) : (iszero(c.big_parts[3]) && c.big_parts[1] < 0)

@inline is_real_positive(c::ExactConstant)::Bool =
    is_small_exact(c) ? (c.im_n == 0 && c.re_n > 0) : (iszero(c.big_parts[3]) && c.big_parts[1] > 0)

@inline is_real_nonnegative(c::ExactConstant)::Bool =
    is_small_exact(c) ? (c.im_n == 0 && c.re_n >= 0) : (iszero(c.big_parts[3]) && c.big_parts[1] >= 0)

function is_real_in_unit_interval(c::ExactConstant)::Bool
    if is_small_exact(c)
        c.im_n == 0 || return false
        rn, rd, re = c.re_n, c.re_d, c.re_e
        rn == 0 && return true
        re > 62 && return false
        if re >= 0
            return widemul(abs(rn), Int64(1) << re) <= Int128(rd)
        else
            neg_re = -Int64(re)
            neg_re > 62 && return true
            return Int128(abs(rn)) <= widemul(rd, Int64(1) << neg_re)
        end
    end
    val = big_exact_value(c)
    return isreal(val) && (-1 <= real(val) <= 1)
end

@inline function is_real_integer(c::ExactConstant)::Bool
    if is_small_exact(c)
        return c.im_n == 0 && (c.re_n == 0 || (c.re_d == 1 && c.re_e >= 0))
    end
    return iszero(c.big_parts[3]) && isone(c.big_parts[2])
end

function checked_real_int(c::ExactConstant)::Int
    if is_small_exact(c)
        (c.im_n == 0 && (c.re_n == 0 || (c.re_d == 1 && c.re_e >= 0))) ||
            throw(ArgumentError("expected an integer constant"))
        c.re_n == 0 && return 0
        c.re_e <= 62 || throw(ArgumentError("an integer exponent must fit in an `Int`"))
        v = widemul(c.re_n, Int64(1) << c.re_e)
        (typemin(Int) < v <= typemax(Int)) ||
            throw(ArgumentError("an integer exponent must fit in an `Int`, got $v"))
        return Int(v)
    end
    val = big_exact_value(c)
    r = real(val)
    (typemin(Int) < r <= typemax(Int)) ||
        throw(ArgumentError("an integer exponent must fit in an `Int`, got $r"))
    return Int(r)
end

@noinline negate_big_exact(c::ExactConstant)::ExactConstant = big_exact(-big_exact_value(c))
@noinline conj_big_exact(c::ExactConstant)::ExactConstant = big_exact(conj(big_exact_value(c)))

@inline function Base.:-(c::ExactConstant)::ExactConstant
    is_small_exact(c) && return small_exact(-c.re_n, c.re_d, c.re_e, -c.im_n, c.im_d, c.im_e)
    return negate_big_exact(c)
end

@inline function Base.conj(c::ExactConstant)::ExactConstant
    is_small_exact(c) && return small_exact(c.re_n, c.re_d, c.re_e, -c.im_n, c.im_d, c.im_e)
    return conj_big_exact(c)
end

@inline function small_part_to_f64(n::Int64, d::Int64, e::Int32)::Float64
    n == 0 && return 0.0
    lim = Int64(1) << 53
    if d == 1 && abs(n) <= lim
        return ldexp(Float64(n), Int(e))
    elseif abs(n) <= lim && d <= lim && -960 <= e <= 960
        return ldexp(Float64(n) / Float64(d), Int(e))
    end
    e > Int32(1088) && return copysign(Inf, n)
    e < Int32(-1140) && return copysign(0.0, n)
    return Float64(part_to_big(n, d, e))
end

@noinline function big_part_to_f64(num::BigInt, den::BigInt)::Float64
    r = Base.unsafe_rational(num, den)
    ok, n, d, e = try_small_part(r)
    ok && return small_part_to_f64(n, d, e)
    return Float64(r)
end

@noinline big_to_complex_f64(bp::Vector{BigInt})::ComplexF64 =
    ComplexF64(big_part_to_f64(bp[1], bp[2]), big_part_to_f64(bp[3], bp[4]))

@inline function to_complex_f64(c::ExactConstant)::ComplexF64
    if is_small_exact(c)
        return ComplexF64(
            small_part_to_f64(c.re_n, c.re_d, c.re_e),
            small_part_to_f64(c.im_n, c.im_d, c.im_e),
        )
    end
    return big_to_complex_f64(c.big_parts)
end

@inline function real_to_f64(c::ExactConstant)::Float64
    is_small_exact(c) && return small_part_to_f64(c.re_n, c.re_d, c.re_e)
    return big_part_to_f64(c.big_parts[1], c.big_parts[2])
end

function small_part_mul(
        n1::Int64, d1::Int64, e1::Int32, n2::Int64, d2::Int64, e2::Int32,
    )::Tuple{Bool, Int64, Int64, Int32}
    (n1 == 0 || n2 == 0) && return (true, Int64(0), Int64(1), Int32(0))
    sum_e = Int64(e1) + Int64(e2)
    (typemin(Int32) <= sum_e <= typemax(Int32)) ||
        return (false, Int64(0), Int64(1), Int32(0))
    g1 = d2 == 1 ? Int64(1) : gcd(abs(n1), d2)
    g2 = d1 == 1 ? Int64(1) : gcd(abs(n2), d1)
    prod_n = widemul(g1 == 1 ? n1 : div(n1, g1), g2 == 1 ? n2 : div(n2, g2))
    prod_d = widemul(g2 == 1 ? d1 : div(d1, g2), g1 == 1 ? d2 : div(d2, g1))
    lim = Int128(typemax(Int64))
    (abs(prod_n) <= lim && prod_d <= lim) || return (false, Int64(0), Int64(1), Int32(0))
    return (true, Int64(prod_n), Int64(prod_d), Int32(sum_e))
end

function small_part_add(
        n1::Int64, d1::Int64, e1::Int32, n2::Int64, d2::Int64, e2::Int32,
    )::Tuple{Bool, Int64, Int64, Int32}
    n1 == 0 && return (true, n2, d2, e2)
    n2 == 0 && return (true, n1, d1, e1)
    if e1 > e2
        n1, d1, e1, n2, d2, e2 = n2, d2, e2, n1, d1, e1
    end
    de = Int64(e2) - Int64(e1)
    de > 62 && return (false, Int64(0), Int64(1), Int32(0))
    g = (d1 == 1 || d2 == 1) ? Int64(1) : gcd(d1, d2)
    dd1 = g == 1 ? d1 : div(d1, g)
    dd2 = g == 1 ? d2 : div(d2, g)
    den128 = widemul(dd1, d2)
    t1 = widemul(n1, dd2)
    t2_raw = widemul(n2, dd1)
    abs(t2_raw) <= (typemax(Int128) - abs(t1)) >> de ||
        return (false, Int64(0), Int64(1), Int32(0))
    num128 = t1 + (t2_raw << de)
    num128 == 0 && return (true, Int64(0), Int64(1), Int32(0))
    tz = de == 0 ? trailing_zeros(num128) : 0
    tz > 0 && (num128 >>= tz)
    if g > 1
        gc = gcd(abs(num128), Int128(g))
        while gc > 1
            num128 = div(num128, gc)
            den128 = div(den128, gc)
            gc = gcd(abs(num128), gcd(den128, Int128(g)))
        end
    end
    sum_e = Int64(e1) + tz
    lim = Int128(typemax(Int64))
    (abs(num128) <= lim && den128 <= lim && typemin(Int32) <= sum_e <= typemax(Int32)) ||
        return (false, Int64(0), Int64(1), Int32(0))
    return (true, Int64(num128), Int64(den128), Int32(sum_e))
end

@noinline function exact_add_big(a::ExactConstant, b::ExactConstant)::ExactConstant
    va = to_big_exact(a)
    vb = to_big_exact(b)
    z = (isreal(va) && isreal(vb)) ? BigExactConstant(real(va) + real(vb)) : (va + vb)
    return exact_from_big(z)
end

function exact_add(a::ExactConstant, b::ExactConstant)::ExactConstant
    iszero(a) && return b
    iszero(b) && return a
    if is_small_exact(a) && is_small_exact(b)
        ok_r, rn, rd, re = small_part_add(a.re_n, a.re_d, a.re_e, b.re_n, b.re_d, b.re_e)
        if ok_r
            ok_i, in_, id, ie = small_part_add(a.im_n, a.im_d, a.im_e, b.im_n, b.im_d, b.im_e)
            ok_i && return small_exact(rn, rd, re, in_, id, ie)
        end
    end
    return exact_add_big(a, b)
end

exact_sub(a::ExactConstant, b::ExactConstant)::ExactConstant = exact_add(a, -b)

@noinline function exact_mul_big(a::ExactConstant, b::ExactConstant)::ExactConstant
    va = to_big_exact(a)
    vb = to_big_exact(b)
    z = (isreal(va) && isreal(vb)) ? BigExactConstant(real(va) * real(vb)) : (va * vb)
    return exact_from_big(z)
end

function exact_mul(a::ExactConstant, b::ExactConstant)::ExactConstant
    isone(a) && return b
    isone(b) && return a
    (iszero(a) || iszero(b)) && return ZERO_EXACT
    is_minus_one(a) && return -b
    is_minus_one(b) && return -a
    if is_small_exact(a) && is_small_exact(b)
        if a.im_n == 0 && b.im_n == 0
            ok_r, rn, rd, re = small_part_mul(a.re_n, a.re_d, a.re_e, b.re_n, b.re_d, b.re_e)
            ok_r && return small_exact(rn, rd, re)
        else
            ok_ac, ac_n, ac_d, ac_e = small_part_mul(a.re_n, a.re_d, a.re_e, b.re_n, b.re_d, b.re_e)
            ok_bd, bd_n, bd_d, bd_e = small_part_mul(a.im_n, a.im_d, a.im_e, b.im_n, b.im_d, b.im_e)
            ok_ad, ad_n, ad_d, ad_e = small_part_mul(a.re_n, a.re_d, a.re_e, b.im_n, b.im_d, b.im_e)
            ok_bc, bc_n, bc_d, bc_e = small_part_mul(a.im_n, a.im_d, a.im_e, b.re_n, b.re_d, b.re_e)
            if ok_ac && ok_bd && ok_ad && ok_bc
                ok_r, rn, rd, re = small_part_add(ac_n, ac_d, ac_e, -bd_n, bd_d, bd_e)
                if ok_r
                    ok_i, in_, id, ie = small_part_add(ad_n, ad_d, ad_e, bc_n, bc_d, bc_e)
                    ok_i && return small_exact(rn, rd, re, in_, id, ie)
                end
            end
        end
    end
    return exact_mul_big(a, b)
end

@inline exact_mul_int(a::ExactConstant, k::Integer)::ExactConstant =
    exact_mul(a, exact_constant(k))

function Base.inv(c::ExactConstant)::ExactConstant
    if is_small_exact(c) && c.im_n == 0 && c.re_n != 0 && c.re_e != typemin(Int32)
        return small_exact(copysign(c.re_d, c.re_n), abs(c.re_n), -c.re_e)
    end
    return exact_from_big(inv(to_big_exact(c)))
end

function exact_div(a::ExactConstant, b::ExactConstant)::ExactConstant
    isone(b) && return a
    isreal(b) && return exact_mul(a, inv(b))
    return exact_from_big(to_big_exact(a) / to_big_exact(b))
end

@inline function small_part_bits(n::Int64, d::Int64, e::Int32)::Int
    n == 0 && return 1
    nb = 64 - leading_zeros(unsigned(abs(n)))
    db = 64 - leading_zeros(unsigned(d))
    return e >= 0 ? max(nb + Int(e), db) : max(nb, db - Int(e))
end

function constant_bits(val::ExactConstant)::Int
    if is_small_exact(val)
        return max(
            small_part_bits(val.re_n, val.re_d, val.re_e),
            small_part_bits(val.im_n, val.im_d, val.im_e),
        )
    end
    bp = val.big_parts
    return max(
        ndigits(bp[1]; base = 2), ndigits(bp[2]; base = 2),
        ndigits(bp[3]; base = 2), ndigits(bp[4]; base = 2),
    )
end

function exact_sqrt_real(val::ExactConstant)::Tuple{Bool, ExactConstant}
    if is_small_exact(val)
        (val.im_n == 0 && val.re_n >= 0) || return (false, val)
        val.re_n == 0 && return (true, ZERO_EXACT)
        iseven(val.re_e) || return (false, val)
        sn = isqrt(val.re_n)
        sd = isqrt(val.re_d)
        (sn * sn == val.re_n && sd * sd == val.re_d) || return (false, val)
        return (true, small_exact(sn, sd, val.re_e >> 1))
    end
    z = big_exact_value(val)
    (isreal(z) && real(z) >= 0) || return (false, val)
    n, d = numerator(real(z)), denominator(real(z))
    rn, rd = isqrt(n), isqrt(d)
    (rn^2 == n && rd^2 == d) || return (false, val)
    return (true, exact_from_big(BigExactConstant(rn // rd)))
end

Base.show(io::IO, val::ExactConstant) = show(io, to_big_exact(val))
