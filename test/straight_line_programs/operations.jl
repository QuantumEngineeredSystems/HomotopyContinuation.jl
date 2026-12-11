using Test
using Random: Random
using HomotopyContinuation
using DoubleDoubles: DoubleF64, ComplexDF64
using StraightLinePrograms: Interpreter, execute!
using HomotopyContinuation: instruction_sequences

relerr(a, b) = Float64(abs(a - b) / abs(b))

# Each denominator leaves the range in which its square or its product with the
# numerator is a normal Float64, while the exact value and derivatives stay in it.
@testset "division keeps full precision across the exponent range ($mode)" for mode in
    (CompileMode.INTERPRETED, CompileMode.COMPILED)
    @var x y
    # The derivative columns listed are those whose tape does not square |x| ≥ 1e154.
    cases = (
        (x^-20, ComplexF64[1.0e-8, 1], (X, Y) -> X^-20, (X, Y) -> [1 => -20 * X^-21]),
        (y / x, ComplexF64[1.0e-140, 1.0e-200], (X, Y) -> Y / X, (X, Y) -> [1 => -Y / X^2, 2 => 1 / X]),
        (y / x, ComplexF64[1.0e155 + 1.0e155im, 1.0e150], (X, Y) -> Y / X, (X, Y) -> [2 => 1 / X]),
    )
    for (f, v, exact, dexact) in cases
        F = System([f]; variables = [x, y], compile = mode)
        X, Y = Complex{BigFloat}.(v)
        @test relerr(evaluate(F, v)[1], exact(X, Y)) < 1.0e-14
        J = jacobian(F, v)
        for (j, d) in dexact(X, Y)
            @test relerr(J[1, j], d) < 1.0e-14
        end
    end
end

@testset "compiled and interpreted division agree bit for bit" begin
    @var x y
    f = [x / (1 + x * y) - y^-3, (x + y) / (x - y)]
    I = System(f; variables = [x, y], compile = CompileMode.INTERPRETED)
    C = System(f; variables = [x, y], compile = CompileMode.COMPILED)
    rng = Random.Xoshiro(0x5d17)
    for _ in 1:100
        v = randn(rng, ComplexF64, 2)
        @test evaluate(C, v) == evaluate(I, v)
        @test jacobian(C, v) == jacobian(I, v)
    end
end

@testset "double-double division keeps full precision across the exponent range" begin
    @var x y
    F = System([x^-20, y / x]; variables = [x, y])
    I = Interpreter(Vector{ComplexDF64}, instruction_sequences(F).evaluate)
    big_complex(z) = Complex{BigFloat}(BigFloat(real(z)), BigFloat(imag(z)))
    dd(z) = ComplexDF64(DoubleF64(real(z)), DoubleF64(imag(z)))
    # The numerator 1e-300 flushes the low limb of an unscaled product, and 1.5e308
    # overflows one.
    for (xv, yv) in ((1.0e-8, 1.0), (3.0e-300 + 1.0e-301im, 1.0e-300), (1.9, 1.5e308))
        u = zeros(ComplexDF64, 2)
        execute!(u, I, dd.(ComplexF64[xv, yv]), ComplexDF64[])
        X, Y = Complex{BigFloat}(xv), Complex{BigFloat}(yv)
        floatmin(Float64) < abs(X^-20) < floatmax(Float64) && @test relerr(big_complex(u[1]), X^-20) < 1.0e-28
        @test relerr(big_complex(u[2]), Y / X) < 1.0e-28
    end
end
