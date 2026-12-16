using Test
using Random: Random
using DoubleDoubles: DoubleF64, ComplexDF64

setprecision(BigFloat, 256)

relerr(got, want) = iszero(want) ? abs(got) : abs((got - want) / want)
bigc(z::ComplexDF64) = Complex(BigFloat(real(z)), BigFloat(imag(z)))

@testset "construction and conversion" begin
    @test Float64(DoubleF64(1.0)) == 1.0
    @test big(DoubleF64(1.0)) == 1
    @test DoubleF64(Float32(2.0)) == DoubleF64(2.0)
    @test DoubleF64(Float16(2.0)) == DoubleF64(2.0)
    @test DoubleF64(2) == DoubleF64(2.0)
    @test DoubleF64(π) == DoubleF64(big(π))
    @test abs(BigFloat(DoubleF64(big(π))) - big(π)) < 1.0e-31
    @test Float64(DoubleF64(3.14)) == 3.14
    @test Int64(DoubleF64(2.0)) === Int64(2)
    @test UInt8(DoubleF64(2.0)) === UInt8(2)
    @test UInt64(DoubleF64(2.0)) === UInt64(2)
    @test convert(Integer, DoubleF64(2.0)) isa Int64
    @test convert(UInt16, DoubleF64(2.0)) === UInt16(2)
    @test convert(DoubleF64, UInt32(7)) == DoubleF64(7.0)
end

@testset "sums and products of two Float64 values are exact" begin
    Random.seed!(0xdf64)
    for _ in 1:50
        a = randn() * exp2(rand(-60:60))
        b = randn() * exp2(rand(-60:60))
        @test BigFloat(DoubleF64(a) + DoubleF64(b)) == big(a) + big(b)
        @test BigFloat(DoubleF64(a) - DoubleF64(b)) == big(a) - big(b)
        @test BigFloat(DoubleF64(a) * DoubleF64(b)) == big(a) * big(b)
        @test relerr(BigFloat(DoubleF64(a) / DoubleF64(b)), big(a) / big(b)) < 1.0e-31
    end
end

@testset "arithmetic accuracy against BigFloat" begin
    a = DoubleF64(big"1.23456789012345678901234567890")
    b = DoubleF64(big"9.87654321098765432109876543210")
    @test abs(BigFloat(a + b) - (big(a) + big(b))) < 1.0e-29
    @test abs(BigFloat(a - b) - (big(a) - big(b))) < 1.0e-29
    @test abs(BigFloat(a * b) - (big(a) * big(b))) < 1.0e-28
    @test abs(BigFloat(a / b) - (big(a) / big(b))) < 1.0e-28

    Random.seed!(0x5eed)
    for _ in 1:20
        x = DoubleF64(rand()) * 20 - 10
        y = DoubleF64(rand()) * 20 - 10
        u = rand()
        @test x * y ≈ big(x) * big(y) atol = 1.0e-29
        @test x + y ≈ big(x) + big(y) atol = 1.0e-30
        @test x - y ≈ big(x) - big(y) atol = 1.0e-30
        @test x / y ≈ big(x) / big(y) atol = 1.0e-26
        @test x / u ≈ big(x) / big(u) atol = 1.0e-26
        @test x^5 ≈ BigFloat(x)^5 atol = 1.0e-25
    end
    @test abs(BigFloat(DoubleF64(2.0)^10) - big(2.0)^10) < 1.0e-25
    @test DoubleF64(3.0)^0 == DoubleF64(1.0)
    @test DoubleF64(5.0)^1 == DoubleF64(5.0)
    @test abs(BigFloat(sqrt(DoubleF64(2.0))) - sqrt(big(2.0))) < 1.0e-30
end

@testset "comparison and promotion" begin
    x = DoubleF64(2.321)
    @test x < 2 * x
    @test x ≤ x
    @test convert(Float64, x) ≤ x
    @test DoubleF64(2.0) == 2.0
    @test 2.0 == DoubleF64(2.0)
    @test promote_type(DoubleF64, Float64) == DoubleF64
    @test promote_type(DoubleF64, Int) == DoubleF64
    @test promote_type(DoubleF64, UInt8) == DoubleF64
    @test promote_type(DoubleF64, UInt64) == DoubleF64
    @test promote_type(DoubleF64, BigInt) == BigFloat
    @test DoubleF64(1.0) + 2.0 isa DoubleF64
    @test 3 + DoubleF64(1.0) isa DoubleF64
    @test DoubleF64(1.0) + UInt8(2) isa DoubleF64
    @test UInt16(3) + DoubleF64(1.0) isa DoubleF64
    a, b = promote(DoubleF64(1.0), UInt8(2))
    @test a isa DoubleF64
    @test b === DoubleF64(2.0)
end

@testset "comparison follows IEEE semantics" begin
    nan = DoubleF64(NaN)
    one_ = DoubleF64(1.0)
    for (a, b) in ((nan, one_), (one_, nan), (nan, nan), (nan, 1.0), (1.0, nan))
        @test !(a < b)
        @test !(a <= b)
        @test !(a > b)
        @test !(a >= b)
        @test !(a == b)
        @test a != b
    end

    # The low limb orders values that share a high limb.
    x = DoubleF64(1.0) + 1.0e-20
    y = DoubleF64(1.0) - 1.0e-20
    @test y < one_ < x
    @test y < 1.0 < x
    @test y <= y && !(x <= y)
    @test x != one_ && x != 1.0

    @test isless(one_, nan)
    @test !isless(nan, one_)
    @test !isless(nan, nan)
    @test isless(DoubleF64(-0.0), DoubleF64(0.0))
    @test isless(DoubleF64(-Inf), one_) && isless(one_, DoubleF64(Inf))
    @test isless(DoubleF64(Inf), nan)
    vals = [nan, DoubleF64(Inf), x, DoubleF64(-0.0), y, DoubleF64(-Inf), DoubleF64(0.0)]
    @test isequal(sort(vals), [DoubleF64(-Inf), DoubleF64(-0.0), DoubleF64(0.0), y, x, DoubleF64(Inf), nan])
end

@testset "comparison with Rational is exact" begin
    @test DoubleF64(0.5) == 1 // 2
    @test DoubleF64(-0.0) == 0 // 1
    # The low limb sits 600 binades below the high one.
    x = DoubleF64(1.0, 0x1p-600)
    @test x > 1 // 1 && x != 1 // 1 && 1 // 1 < x
    @test -x < -1 // 1
    @test DoubleF64(1.0, -0x1p-600) < 1 // 1
    @test DoubleF64(1.0e-310) == Rational{BigInt}(1.0e-310)
    @test DoubleF64(Inf) > big(10)^400 // 1 && DoubleF64(-Inf) < -big(10)^400 // 1
    @test !(DoubleF64(NaN) == 1 // 2) && !(DoubleF64(NaN) < 1 // 2)
    @test x != big(1) // big(1) && big(1) // big(1) != x
    @test x != big(1) && big(1) != x
    @test DoubleF64(2.0) == big(2) && DoubleF64(0.5) == big(1) // big(2)
end

@testset "directed rounding lands on the requested side of an exact input" begin
    inputs = (
        Int128(2)^126 + Int128(2)^60 + 1, -(Int128(2)^126 + Int128(2)^60 + 1),
        big(2)^300 + big(2)^200 + 1, big(1) // 3, -big(1) // 3, π, -1.0 * π,
    )
    for v in inputs
        exact = v isa AbstractIrrational ? big(v) : v
        @test DoubleF64(v, RoundUp) >= exact
        @test DoubleF64(v, RoundDown) <= exact
        @test abs(big(DoubleF64(v, RoundToZero))) <= abs(big(exact))
        @test abs(big(DoubleF64(v, RoundFromZero))) >= abs(big(exact))
    end
    @test DoubleF64(π, RoundDown) < DoubleF64(π, RoundUp)
    @test DoubleF64(7, RoundUp) === DoubleF64(7.0)
end

@testset "nextfloat and prevfloat step strictly and stay normalized" begin
    tiny = nextfloat(0.0)
    for v in (0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 1.0e-300, -1.0e-300, tiny, 1.0e300, -1.0e300)
        for x in (DoubleF64(v), DoubleF64(v) + v * 0x1p-60, DoubleF64(v) - v * 0x1p-60)
            up, down = nextfloat(x), prevfloat(x)
            @test up > x && big(up) > big(x)
            @test down < x && big(down) < big(x)
        end
    end
    # Just below 2 the step crosses the power of two into a new high limb.
    x = DoubleF64(2.0) - 0x1p-100
    @test nextfloat(x) > x && prevfloat(nextfloat(nextfloat(x))) > x
    # `y` lies between `x` and its successor only through its low limb, which an
    # unnormalized successor orders wrongly.
    x = DoubleF64(1.0, 0x1p-53)
    y = DoubleF64(nextfloat(1.0), -0x1p-53 + 0x1p-95)
    @test big(x) < big(y) < big(nextfloat(x))
    @test x < y < nextfloat(x)
    @test nextfloat(DoubleF64(Inf)) == Inf && prevfloat(DoubleF64(-Inf)) == -Inf
    @test isfinite(nextfloat(DoubleF64(-Inf))) && isfinite(prevfloat(DoubleF64(Inf)))
    @test isnan(nextfloat(DoubleF64(NaN)))
end

@testset "conversion with a rounding direction" begin
    third = big(1) / 3
    @test DoubleF64(third, RoundUp) >= third
    @test DoubleF64(third, RoundDown) <= third
    @test DoubleF64(third, RoundDown) < DoubleF64(third, RoundUp)
    @test DoubleF64(-third, RoundToZero) >= -third
    @test DoubleF64(-third, RoundFromZero) <= -third
    @test DoubleF64(third, RoundNearest) == DoubleF64(third)
    @test DoubleF64(1.5, RoundDown) == 1.5 && DoubleF64(1.5, RoundUp) == 1.5
end

@testset "mod and divrem follow Base" begin
    for (a, b) in ((3.0, 2.0), (-3.0, 2.0), (3.0, -2.0), (-3.0, -2.0), (7.5, 2.0), (-0.5, 3.0))
        x, y = DoubleF64(a), DoubleF64(b)
        @test Float64(mod(x, y)) == mod(a, b)
        q, r = divrem(x, y)
        @test (Float64(q), Float64(r)) == divrem(a, b)
    end
    # Multi-limb boundary values where the low limb crosses an integer multiple.
    m = mod(DoubleF64(3.0, -2.0e-17), DoubleF64(2.0))
    @test m == DoubleF64(1.0, -2.0e-17)
    m2 = mod(DoubleF64(2.0, -2.0e-17), DoubleF64(2.0))
    @test DoubleF64(0.0) <= m2 < DoubleF64(2.0)
    @test m2 == DoubleF64(2.0, -2.0e-17)
    q, r = divrem(DoubleF64(-2.0, 2.0e-17), DoubleF64(2.0))
    @test q == DoubleF64(0.0)
    @test r == DoubleF64(-2.0, 2.0e-17)
end

@testset "abs clears the sign of zero" begin
    @test !signbit(abs(DoubleF64(-0.0)))
    @test abs(DoubleF64(-2.0)) == 2.0 && abs(DoubleF64(2.0)) == 2.0
end

@testset "ldexp overflows to an infinity with a zero low limb" begin
    for lo in (1.0e-17, -1.0e-17)
        z = ldexp(DoubleF64(1.0, lo), 2000)
        @test z === DoubleF64(Inf) && BigFloat(z) == Inf
    end
    @test ldexp(DoubleF64(1.0, 1.0e-17), 3) == DoubleF64(8.0, 8.0e-17)
end

@testset "atan with zero arguments follows Float64 signed zeros" begin
    for y in (0.0, -0.0), x in (0.0, -0.0, 2.0, -2.0, 1.0e-300, -1.0e300)
        @test Float64(atan(DoubleF64(y), DoubleF64(x))) === atan(y, x)
    end
    for y in (1.0, -1.0), x in (0.0, -0.0)
        @test Float64(atan(DoubleF64(y), DoubleF64(x))) === atan(y, x)
    end
end

@testset "atan with an infinite argument lands in the Float64 quadrant" begin
    for y in (Inf, -Inf, 1.0, -1.0), x in (Inf, -Inf, 1.0, -1.0)
        isinf(y) || isinf(x) || continue
        @test Float64(atan(DoubleF64(y), DoubleF64(x))) === atan(y, x)
    end
end

@testset "integers convert exactly" begin
    for n in (2^53 + 1, -(2^53 + 1), typemax(Int64), typemin(Int64), typemax(UInt64), big(2)^70 + 1, Int128(2)^90 - 1)
        d = DoubleF64(n)
        @test big(d) == n
        @test d == n && isequal(d, n)
        @test !(d < n) && !(n < d)
    end
    @test DoubleF64(2^53) != 2^53 + 1
    @test DoubleF64(2^53) < 2^53 + 1
    @test DoubleF64(7) === DoubleF64(7.0)
end

@testset "infinite and NaN values" begin
    for s in (1.0, -1.0)
        inf = DoubleF64(s * Inf)
        @test isinf(inf) && !isnan(inf) && !isfinite(inf)
        @test inf == s * Inf && s * Inf == inf
        @test Float64(inf) === s * Inf
        @test inf == DoubleF64(Float32(s * Inf)) == DoubleF64(Float16(s * Inf))
        @test inf == DoubleF64(big(s * Inf))
        @test inf == DoubleF64(s * big(2.0)^1100)
        # An infinite high limb is the value whatever the low limb holds.
        stray = DoubleF64(s * Inf, NaN)
        @test isinf(stray) && !isnan(stray) && stray == inf
        @test isequal(stray, inf) && hash(stray) == hash(inf)
    end
    @test DoubleF64(-Inf) < DoubleF64(0.0) < DoubleF64(Inf)
    @test isnan(DoubleF64(NaN)) && !isinf(DoubleF64(NaN)) && !isfinite(DoubleF64(NaN))
    @test isnan(DoubleF64(big(NaN)))
    # A finite high limb with a non-finite low limb is NaN.
    for lo in (NaN, Inf)
        z = DoubleF64(1.0, lo)
        @test isnan(z) && !isinf(z) && !isfinite(z)
        @test !(z < DoubleF64(2.0)) && !(z <= DoubleF64(2.0)) && !(z == z)
    end
    x = DoubleF64(1.0) + 1.0e-20
    @test isfinite(x) && !isnan(x) && !isinf(x)
end

@testset "isequal and hash agree" begin
    for v in (2.0, -3.5, 1.0e-300, 1.0e300, 0.0, -0.0, Inf, -Inf, NaN)
        @test isequal(DoubleF64(v), v)
        @test hash(DoubleF64(v)) == hash(v)
    end
    @test !isequal(DoubleF64(0.0), DoubleF64(-0.0))
    @test DoubleF64(0.0) == DoubleF64(-0.0)
    @test signbit(DoubleF64(-0.0)) && !signbit(DoubleF64(0.0))
    x = DoubleF64(1.0) + 1.0e-20
    @test isequal(x, big(x)) && hash(x) == hash(big(x))
    @test hash(x) != hash(1.0)
    @test length(Set([DoubleF64(2.0), DoubleF64(2.0) + 0.0, 2.0])) == 1
end

@testset "special values and rounding" begin
    @test iszero(zero(DoubleF64))
    @test isone(one(DoubleF64))
    @test isnan(DoubleF64(NaN, NaN))
    @test isinf(DoubleF64(Inf))
    @test isfinite(DoubleF64(1.0))
    @test floor(DoubleF64(3.2)) == 3.0
    @test floor(Int, DoubleF64(3.2)) == 3
    @test ceil(DoubleF64(3.2)) == 4.0
    @test ceil(Int, DoubleF64(3.2)) == 4
    @test trunc(DoubleF64(3.2)) == 3.0
    @test trunc(Int, DoubleF64(3.2)) == 3
    @test round(DoubleF64(1.5, -1.0e-17), RoundNearest) == DoubleF64(1.0)
    @test round(DoubleF64(1.5, 1.0e-17), RoundNearest) == DoubleF64(2.0)
    @test round(DoubleF64(2.5, -1.0e-17), RoundNearest) == DoubleF64(2.0)
    @test round(DoubleF64(2.5, 1.0e-17), RoundNearest) == DoubleF64(3.0)
    @test round(DoubleF64(-1.5, -1.0e-17), RoundNearest) == DoubleF64(-2.0)
    @test round(DoubleF64(-1.5, 1.0e-17), RoundNearest) == DoubleF64(-1.0)
    @test round(DoubleF64(-2.5, -1.0e-17), RoundNearest) == DoubleF64(-3.0)
    @test round(DoubleF64(-2.5, 1.0e-17), RoundNearest) == DoubleF64(-2.0)
    @test round(DoubleF64(-1.0, 1.0e-17), RoundToZero) == DoubleF64(0.0)
    @test round(DoubleF64(1.0, -1.0e-17), RoundToZero) == DoubleF64(0.0)
    @test round(DoubleF64(1.0, 1.0e-17), RoundUp) == DoubleF64(2.0)
    @test round(DoubleF64(1.0, -1.0e-17), RoundDown) == DoubleF64(0.0)
    @test round(DoubleF64(0.2), RoundFromZero) == DoubleF64(1.0)
    @test round(DoubleF64(-0.2), RoundFromZero) == DoubleF64(-1.0)
    @test round(DoubleF64(2.5), RoundNearestTiesAway) == DoubleF64(3.0)
    @test round(DoubleF64(-2.5), RoundNearestTiesAway) == DoubleF64(-3.0)
    @test round(DoubleF64(-1.5), RoundNearestTiesUp) == DoubleF64(-1.0)
    @test round(DoubleF64(Inf)) === DoubleF64(Inf)
    @test floor(DoubleF64(Inf)) === DoubleF64(Inf)
    @test ceil(DoubleF64(-Inf)) === DoubleF64(-Inf)
    @test !isinteger(DoubleF64(3.2))
    @test isinteger(DoubleF64(3.0))
    Random.seed!(0xdec0)
    for _ in 1:5
        x = DoubleF64(rand()) * 20 - 10
        n, p, d = Base.decompose(x)
        @test BigFloat(n) * BigFloat(2)^p / BigFloat(d) == BigFloat(x)
    end
end

@testset "real transcendental functions" begin
    args = (0.0, 1.0e-8, 0.05, 0.3, 1.0, 2.7, -3.3, 10.0, -50.25, 100.5)
    @testset "$f" for f in (exp, sin, cos, sinh, cosh, tan, tanh, atan)
        for x in args
            @test relerr(BigFloat(f(DoubleF64(x))), f(BigFloat(x))) < 1.0e-29
        end
    end

    @testset "exp retains low-limb accuracy" begin
        for (hi, lo) in ((0.3, 0x1p-56), (-0.7, -0x1p-57), (10.0, 0x1p-50))
            x = DoubleF64(hi, lo)
            @test relerr(BigFloat(exp(x)), exp(BigFloat(x))) < 1.0e-29
        end
    end

    @test sincos(DoubleF64(0.7)) == (sin(DoubleF64(0.7)), cos(DoubleF64(0.7)))
    @test exp(DoubleF64(0.0)) == DoubleF64(1.0)
    @test iszero(sinh(DoubleF64(0.0)))
    @test cosh(DoubleF64(0.0)) == DoubleF64(1.0)
    @test iszero(exp(DoubleF64(-1000.0)))
    @test isinf(exp(DoubleF64(1000.0)))
    @test isnan(exp(DoubleF64(NaN)))
    for x in (0.4, 3.9, -7.1)
        d = DoubleF64(x)
        @test abs(BigFloat(sin(d)^2 + cos(d)^2 - 1)) < 1.0e-30
        @test abs(BigFloat(cosh(d)^2 - sinh(d)^2 - 1)) < 1.0e-28
    end

    @testset "large arguments keep at least Float64 accuracy" begin
        for x in (0x1p53, 1.0e16, 1.0e20, 1.0e32, -1.0e32, 1.0e300)
            d = DoubleF64(x)
            @test abs(BigFloat(sin(d)) - sin(BigFloat(x))) < 1.0e-15
            @test abs(BigFloat(cos(d)) - cos(BigFloat(x))) < 1.0e-15
            @test abs(BigFloat(sin(d)^2 + cos(d)^2 - 1)) < 1.0e-15
        end
    end

    @testset "sinh and cosh up to and past overflow" begin
        for x in (41.0, -41.0, 300.0, 710.0), f in (sinh, cosh)
            @test relerr(BigFloat(f(DoubleF64(x))), f(BigFloat(x))) < 1.0e-29
        end
        for x in (1000.0, Inf)
            @test Float64(sinh(DoubleF64(x))) == Inf
            @test Float64(sinh(DoubleF64(-x))) == -Inf
            @test Float64(cosh(DoubleF64(x))) == Inf
            @test Float64(cosh(DoubleF64(-x))) == Inf
        end
        @test isnan(sinh(DoubleF64(NaN)))
        @test isnan(cosh(DoubleF64(NaN)))
    end

    @testset "log over the whole exponent range" begin
        for x in (1.0e-320, 1.0e-300, 1.0e-8, 0.5, 2.7, 10.0, 1.0e300, floatmax(Float64))
            @test relerr(BigFloat(log(DoubleF64(x))), log(BigFloat(x))) < 1.0e-29
        end
        # Near 1 the logarithm itself is small, so the bound is absolute.
        for x in (1.0 + 1.0e-7, 1.0 - 1.0e-7, nextfloat(1.0))
            @test abs(BigFloat(log(DoubleF64(x))) - log(BigFloat(x))) < 1.0e-31
        end
        @test iszero(log(DoubleF64(1.0)))
        @test Float64(log(DoubleF64(0.0))) == -Inf
        @test isinf(log(DoubleF64(Inf)))
        @test isnan(log(DoubleF64(NaN)))
        @test_throws DomainError log(DoubleF64(-1.0))
        for x in (0.3, 7.0, 1.0e100)
            @test abs(BigFloat(exp(log(DoubleF64(x))) - x) / x) < 1.0e-29
        end
    end

    @testset "asin and acos" begin
        for x in (-1.0, -0.9999, -0.5, -1.0e-8, 0.0, 1.0e-8, 0.3, 0.9999, 1.0)
            d = DoubleF64(x)
            @test relerr(BigFloat(asin(d)), asin(BigFloat(x))) < 1.0e-29
            @test relerr(BigFloat(acos(d)), acos(BigFloat(x))) < 1.0e-29
            @test abs(BigFloat(asin(d) + acos(d)) - BigFloat(pi) / 2) < 1.0e-31
        end
        @test iszero(asin(DoubleF64(0.0)))
        @test iszero(acos(DoubleF64(1.0)))
        @test isnan(asin(DoubleF64(NaN)))
        @test isnan(acos(DoubleF64(NaN)))
        @test_throws DomainError asin(DoubleF64(1.5))
        @test_throws DomainError acos(DoubleF64(-1.5))
    end

    @testset "atan quadrants and axes" begin
        for y in (-3.0, -1.0, -1.0e-30, 0.0, 1.0e-30, 1.0, 3.0), x in (-3.0, -1.0, 0.0, 1.0, 3.0)
            got = BigFloat(atan(DoubleF64(y), DoubleF64(x)))
            @test relerr(got, atan(BigFloat(y), BigFloat(x))) < 1.0e-29
        end
        @test iszero(atan(DoubleF64(0.0), DoubleF64(0.0)))
        @test atan(DoubleF64(1.0), DoubleF64(0.0)) == DoubleF64(BigFloat(pi) / 2)
        @test atan(DoubleF64(0.0), DoubleF64(-2.0)) == DoubleF64(BigFloat(pi))
        @test atan(DoubleF64(Inf), DoubleF64(Inf)) == DoubleF64(BigFloat(pi) / 4)
        @test atan(DoubleF64(-Inf), DoubleF64(1.0)) == DoubleF64(-BigFloat(pi) / 2)
        @test isnan(atan(DoubleF64(NaN), DoubleF64(1.0)))
        # Neither argument may overflow or underflow when squared.
        for s in (1.0e200, 1.0e-200)
            got = BigFloat(atan(DoubleF64(s), DoubleF64(2s)))
            @test abs(got - atan(big(1.0), big(2.0))) < 1.0e-31
        end
    end

    @testset "tan and tanh" begin
        for x in (0.01, 0.4, -3.9, 7.1, 1.5)
            d = DoubleF64(x)
            @test abs(BigFloat(tan(d) - sin(d) / cos(d))) < 1.0e-29
            @test abs(BigFloat(tanh(d) - sinh(d) / cosh(d))) < 1.0e-30
        end
        for x in (0.01, 0.4, -1.2, 1.5)
            @test abs(BigFloat(atan(tan(DoubleF64(x))) - x)) < 1.0e-30
        end
        @test iszero(tan(DoubleF64(0.0)))
        @test iszero(tanh(DoubleF64(0.0)))
        @test isnan(tanh(DoubleF64(NaN)))
        for x in (41.0, 300.0, 1000.0, Inf)
            @test tanh(DoubleF64(x)) == DoubleF64(1.0)
            @test tanh(DoubleF64(-x)) == DoubleF64(-1.0)
        end
    end
end

@testset "ComplexDF64" begin
    z = Complex(DoubleF64(1.0), DoubleF64(2.0))
    w = Complex(DoubleF64(3.0), DoubleF64(4.0))
    @test z isa ComplexDF64
    @test im * DoubleF64(0.3) isa ComplexDF64
    @test bigc(z + w) == big(4.0) + big(6.0) * im
    @test abs(BigFloat(abs2(z)) - 5) < 1.0e-28
    @test abs(bigc(z * w) - (big(1.0) + 2im) * (big(3.0) + 4im)) < 1.0e-29
    @test abs(bigc(z / w) - (big(1.0) + 2im) / (big(3.0) + 4im)) < 1.0e-30

    fs = (sin, cos, sqrt, exp, log, tan, tanh, sinh, cosh, asin, acos, atan)
    zb = big(0.7) - big(1.3) * im
    @testset "$f near the origin" for f in fs
        @test abs(bigc(f(ComplexDF64(DoubleF64(0.7), DoubleF64(-1.3)))) - f(zb)) / abs(f(zb)) < 1.0e-29
    end

    @testset "away from the origin" begin
        for (a, b) in ((30.0, 45.0), (-2.5, 0.4), (100.0, -0.5), (0.3, 1.0e-20))
            v = ComplexDF64(DoubleF64(a), DoubleF64(b))
            vb = BigFloat(a) + BigFloat(b) * im
            for f in (log, tan, tanh, asin, acos, atan)
                @test abs(bigc(f(v)) - f(vb)) / abs(f(vb)) < 1.0e-27
            end
        end
    end

    # Both saturate where the closed forms would divide two overflowed values.
    @test tanh(ComplexDF64(DoubleF64(50.0), DoubleF64(1.0))) == ComplexDF64(one(DoubleF64))
    @test tan(ComplexDF64(DoubleF64(1.0), DoubleF64(-50.0))) ==
        ComplexDF64(zero(DoubleF64), -one(DoubleF64))
    for f in (tan, tanh, log, asin, acos, atan)
        @test abs(f(ComplexDF64(DoubleF64(1.0e6), DoubleF64(3.0e6)))) < Inf
    end

    # Imaginary axis and branch cut signs of ComplexDF64 atan match Base.atan(::ComplexF64).
    for x in (0.0, -0.0), y in (-Inf, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, Inf, NaN)
        z = ComplexDF64(DoubleF64(x), DoubleF64(y))
        r = atan(z)
        ref = atan(complex(x, y))
        if isnan(y)
            @test isnan(real(r)) && isnan(imag(r))
        else
            @test signbit(real(r)) == signbit(real(ref))
            @test signbit(imag(r)) == signbit(imag(ref))
            if abs(y) == 1.0
                @test iszero(real(r)) && isinf(imag(r))
            elseif isinf(y)
                @test ComplexF64(r) == ref
            else
                @test ComplexF64(r) ≈ ref rtol = 1.0e-15 atol = 1.0e-15
            end
        end
    end

    @testset "hypot" begin
        for (a, b) in (
                (DoubleF64(3.0), DoubleF64(4.0)),
                (DoubleF64(1.0) / DoubleF64(3.0), DoubleF64(2.0) / DoubleF64(7.0)),
                (DoubleF64(1.0e200), DoubleF64(2.5e200)),
                (DoubleF64(1.0e-290), DoubleF64(3.0e-290)),
                (DoubleF64(1.0e-300), DoubleF64(3.0e-300)),
                (DoubleF64(1.0e-308), DoubleF64(3.0e-308)),
                (DoubleF64(1.0e300), DoubleF64(1.0e-300)),
            )
            r = hypot(a, b)
            rb = hypot(BigFloat(a), BigFloat(b))
            # Near `floatmin(Float64)` the low limb enters Float64 subnormals (`nextfloat(0.0)`).
            @test abs(BigFloat(r) - rb) <= max(rb * 1.0e-30, 2 * BigFloat(nextfloat(0.0)))
            @test hypot(b, a) == r
            @test hypot(-a, b) == r
            @test hypot(a, -b) == r
        end

        # Overflow returns +Inf (never NaN or (Inf, -Inf)).
        for (a, b) in (
                (DoubleF64(1.5e308), DoubleF64(1.5e308)),
                (DoubleF64(floatmax(Float64)), DoubleF64(2.0e300)),
                (DoubleF64(floatmax(Float64)), DoubleF64(3.0e300)),
            )
            r = hypot(a, b)
            @test isinf(r) && !signbit(r)
            @test isinf(BigFloat(r)) && BigFloat(r) > 0
        end

        # Special IEEE cases: Inf dominates NaN, signed zeros give +0.0.
        @test isinf(hypot(DoubleF64(Inf), DoubleF64(NaN)))
        @test isinf(hypot(DoubleF64(NaN), DoubleF64(-Inf)))
        @test isnan(hypot(DoubleF64(NaN), DoubleF64(1.0)))
        @test isnan(hypot(DoubleF64(1.0), DoubleF64(NaN)))
        z = hypot(DoubleF64(-0.0), DoubleF64(-0.0))
        @test iszero(z) && !signbit(z)
    end

    @testset "ComplexDF64 division across scales and special values" begin
        vals = (
            ComplexDF64(DoubleF64(1.3, 1.0e-18), DoubleF64(-2.7, -3.0e-18)),
            ComplexDF64(DoubleF64(1.0e280), DoubleF64(-2.0e280)),
            ComplexDF64(DoubleF64(1.0e-280), DoubleF64(3.0e-280)),
            ComplexDF64(DoubleF64(1.0e-310), DoubleF64(-2.0e-310)),
            ComplexDF64(DoubleF64(ldexp(1.0, -450)), DoubleF64(ldexp(1.0, -700))),
            ComplexDF64(DoubleF64(ldexp(1.0, -700)), DoubleF64(ldexp(1.0, -450))),
            ComplexDF64(DoubleF64(ldexp(1.0, 500)), DoubleF64(ldexp(1.0, -600))),
            ComplexDF64(DoubleF64(1.0), DoubleF64(0.0)),
            ComplexDF64(DoubleF64(0.0), DoubleF64(0.0)),
            ComplexDF64(DoubleF64(-0.0), DoubleF64(-0.0)),
        )
        for a in vals, b in vals
            iszero(b) && continue
            q = a / b
            qb = Complex{BigFloat}(BigFloat(real(a)), BigFloat(imag(a))) /
                Complex{BigFloat}(BigFloat(real(b)), BigFloat(imag(b)))
            if iszero(a)
                @test iszero(q)
            elseif 1.0e-290 < abs(qb) < 1.0e290
                qc = Complex{BigFloat}(BigFloat(real(q)), BigFloat(imag(q)))
                @test abs(qc - qb) / abs(qb) < 1.0e-30
            end
        end
        z0 = ComplexDF64(DoubleF64(0.0), DoubleF64(0.0))
        z1 = ComplexDF64(DoubleF64(1.0), DoubleF64(2.0))
        zinf = ComplexDF64(DoubleF64(Inf), DoubleF64(0.0))
        znan = ComplexDF64(DoubleF64(NaN), DoubleF64(1.0))
        @test isnan(z0 / z0)
        @test !isfinite(z1 / z0)
        @test iszero(z1 / zinf)
        @test isnan(znan / z1)
        @test isnan(z1 / znan)
        q_wide = ComplexDF64(DoubleF64(ldexp(1.0, 500)), DoubleF64(ldexp(1.0, -600))) /
            ComplexDF64(DoubleF64(1.0), DoubleF64(0.0))
        @test real(q_wide) == DoubleF64(ldexp(1.0, 500))
        @test imag(q_wide) == DoubleF64(ldexp(1.0, -600))
        q_asym = ComplexDF64(DoubleF64(ldexp(1.0, -450)), DoubleF64(ldexp(1.0, -700))) /
            ComplexDF64(DoubleF64(ldexp(1.0, -700)), DoubleF64(ldexp(1.0, -450)))
        @test abs(BigFloat(real(q_asym)) - ldexp(BigFloat(1.0), -249)) < ldexp(BigFloat(1.0), -349)
    end
end
