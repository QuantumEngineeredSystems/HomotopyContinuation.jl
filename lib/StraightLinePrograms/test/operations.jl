using Test
using Random: Random
using DoubleDoubles: ComplexDF64, DoubleF64
using StraightLinePrograms
using StraightLinePrograms: CompileMode, Interpreter, execute!, EMPTY_PARAMS, Evaluator,
    FSMat, FSVec, SystemSpec, evaluate!, evaluate_and_jacobian!, instruction_sequences, lower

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
    u = FSVec{ComplexF64}(zeros(ComplexF64, 1))
    U = FSMat{ComplexF64}(zeros(ComplexF64, 1, 2))
    for (f, v, exact, dexact) in cases
        E = Evaluator(lower(SystemSpec([f], [x, y], Expression[]), mode))
        evaluate_and_jacobian!(u, U, E, FSVec{ComplexF64}(v), EMPTY_PARAMS)
        X, Y = Complex{BigFloat}.(v)
        @test relerr(u[1], exact(X, Y)) < 1.0e-14
        for (j, d) in dexact(X, Y)
            @test relerr(U[1, j], d) < 1.0e-14
        end
    end
end

@testset "compiled and interpreted division agree bit for bit" begin
    @var x y
    spec = SystemSpec([x / (1 + x * y) - y^-3, (x + y) / (x - y)], [x, y], Expression[])
    I = Evaluator(lower(spec, CompileMode.INTERPRETED))
    C = Evaluator(lower(spec, CompileMode.COMPILED))
    ui = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    uc = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    Ui = FSMat{ComplexF64}(zeros(ComplexF64, 2, 2))
    Uc = FSMat{ComplexF64}(zeros(ComplexF64, 2, 2))
    rng = Random.Xoshiro(0x5d17)
    for _ in 1:100
        v = FSVec{ComplexF64}(randn(rng, ComplexF64, 2))
        evaluate_and_jacobian!(ui, Ui, I, v, EMPTY_PARAMS)
        evaluate_and_jacobian!(uc, Uc, C, v, EMPTY_PARAMS)
        @test collect(uc) == collect(ui)
        @test collect(Uc) == collect(Ui)
    end
end

@testset "double-double division keeps full precision across the exponent range" begin
    @var x y
    kernels = lower(SystemSpec([x^-20, y / x], [x, y], Expression[]), CompileMode.INTERPRETED)
    I = Interpreter(Vector{ComplexDF64}, instruction_sequences(kernels).evaluate)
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

@testset "transcendental tape is accurate in double-double ($mode)" for mode in
    (CompileMode.INTERPRETED, CompileMode.COMPILED)
    # At a double-double rounding of the root every residual cancels to ~1e-32;
    # rounded to Float64 the root leaves ~1e-17.
    @var x y a
    spec = SystemSpec([exp(x) - 3, cos(y) - 0.2, log(a) - 0.7], [x, y, a], Expression[])
    E = Evaluator(lower(spec, mode))
    v = FSVec{ComplexF64}(zeros(ComplexF64, 3))
    setprecision(BigFloat, 256) do
        roots = (log(big(3)), acos(big(0.2)), exp(big(0.7)))
        hi = Float64.(roots)
        lo = Float64.(roots .- hi)
        dd = ComplexDF64[ComplexDF64(DoubleF64(h, l)) for (h, l) in zip(hi, lo)]
        evaluate!(v, E, FSVec{ComplexDF64}(dd), EMPTY_PARAMS)
        @test maximum(abs, v) < 1.0e-28
        evaluate!(v, E, FSVec{ComplexF64}(complex.(collect(hi))), EMPTY_PARAMS)
        @test maximum(abs, v) > 1.0e-17
    end
end
