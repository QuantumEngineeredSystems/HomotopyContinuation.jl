using Test
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: @var, System, Expression, instruction_sequences
using HomotopyContinuationCertification: AcbInterpreter, acb_execute!, acb_execute_jacobian!,
    acb_ref_vector, setprecision!
using CertifiedIntervals: Interval, IComplex, IComplexF64, mid, rad
using StraightLinePrograms: Interpreter, execute!

import DynamicPolynomials as DP
import Arblib

# Systems chosen so the compiled tape covers the fused instructions (mul3/mul4,
# muladd/mulsub/submul, sqr/cb/pow_int) as well as plain add and mul.
function acb_test_systems()
    @polyvar x y z a b
    return [
        (
            "cubic pair",
            [x^3 * y - x * y^2 + x^2 - 3, x^2 * y + y^3 - x + 2],
            [x, y], typeof(x)[],
        ),
        (
            "parametric",
            [x^3 * y - x * y^2 + a * x^2 - 3 * b, x^2 * y + y^3 - a * x + 2 * b],
            [x, y], [a, b],
        ),
        (
            "fused products",
            [
                x * y * z + x^2 * y^2 * z^2 - a,
                (x + y + z + a)^2 - x^5,
                x * y + z * a - b * x^3 * y,
            ],
            [x, y, z], [a, b],
        ),
    ]
end

mp_at(f, vars, x, params, p) = isempty(params) ? f(vars => x) : f(vars => x, params => p)

# Tapes carrying inv from division and the unary sqrt/sin/cos, with value
# and Jacobian written out by hand.
function nonpolynomial_acb_systems()
    @var x y a b
    return [
        (
            "rational",
            [a / x^2 + b * y, x * y - a], [x, y], [a, b],
            (z, p) -> [p[1] / z[1]^2 + p[2] * z[2], z[1] * z[2] - p[1]],
            (z, p) -> [
                -2 * p[1] / z[1]^3 p[2]
                z[2] z[1]
            ],
        ),
        (
            "transcendental",
            [sqrt(a) * x + sin(y), cos(x * y) - b], [x, y], [a, b],
            (z, p) -> [sqrt(p[1]) * z[1] + sin(z[2]), cos(z[1] * z[2]) - p[2]],
            (z, p) -> [
                sqrt(p[1]) cos(z[2])
                -z[2] * sin(z[1] * z[2]) -z[1] * sin(z[1] * z[2])
            ],
        ),
        (
            "exp, tan and hyperbolics",
            [exp(x) + tan(y) - a, sinh(x) * cosh(y) + tanh(b * x)], [x, y], [a, b],
            (z, p) -> [
                exp(z[1]) + tan(z[2]) - p[1],
                sinh(z[1]) * cosh(z[2]) + tanh(p[2] * z[1]),
            ],
            (z, p) -> [
                exp(z[1]) 1 + tan(z[2])^2
                cosh(z[1]) * cosh(z[2]) + p[2] * (1 - tanh(p[2] * z[1])^2) sinh(z[1]) *
                    sinh(z[2])
            ],
        ),
        (
            "inverse trig and a fractional power",
            [asin(x / 4) + (y + 4)^(3 // 2), acos(y / 4) + (x + 4)^(-4 // 3)],
            [x, y], Expression[],
            (z, p) -> [
                asin(z[1] / 4) + (z[2] + 4)^(3 / 2),
                acos(z[2] / 4) + (z[1] + 4)^(-4 / 3),
            ],
            (z, p) -> [
                1 / (4 * sqrt(1 - (z[1] / 4)^2)) (3 / 2) * (z[2] + 4)^(1 / 2)
                (-4 / 3) * (z[1] + 4)^(-7 / 3) -1 / (4 * sqrt(1 - (z[2] / 4)^2))
            ],
        ),
    ]
end

@testset "AcbInterpreter" begin
    @testset "$name" for (name, polys, vars, params) in acb_test_systems()
        F = System(polys; variables = vars, parameters = params)
        m, n, r = length(polys), length(vars), length(params)
        prec = 256

        eval_interp = AcbInterpreter(instruction_sequences(F).evaluate; prec = prec)
        jac_interp = AcbInterpreter(instruction_sequences(F).jacobian; prec = prec)
        @test occursin("AcbInterpreter", sprint(show, eval_interp))

        xv = ComplexF64[0.3 + 0.2im, -1.1 + 0.4im, 0.7 - 0.9im][1:n]
        pv = ComplexF64[1.7 - 0.5im, -0.6 + 1.3im][1:r]

        u = Arblib.AcbRefMatrix(m, 1; prec = prec)
        acb_execute!(u, eval_interp, xv, pv)
        truth = ComplexF64[mp_at(f, vars, xv, params, pv) for f in polys]
        @test ComplexF64.(u) ≈ reshape(truth, m, 1) rtol = 1.0e-12

        U = Arblib.AcbRefMatrix(m, n; prec = prec)
        acb_execute_jacobian!(U, jac_interp, xv, pv)
        truth_J = ComplexF64[
            mp_at(DP.differentiate(polys[i], vars[j]), vars, xv, params, pv)
                for i in 1:m, j in 1:n
        ]
        @test ComplexF64.(U) ≈ truth_J rtol = 1.0e-12

        # The Jacobian can also be requested together with the value.
        u2 = Arblib.AcbRefMatrix(m, 1; prec = prec)
        U2 = Arblib.AcbRefMatrix(m, n; prec = prec)
        acb_execute!(u2, U2, jac_interp, xv, pv)
        @test ComplexF64.(U2) ≈ truth_J rtol = 1.0e-12
        @test ComplexF64.(u2) ≈ reshape(truth, m, 1) rtol = 1.0e-12

        @testset "low precision brackets high precision" begin
            low = AcbInterpreter(instruction_sequences(F).evaluate; prec = 32)
            u_low = Arblib.AcbRefMatrix(m, 1; prec = 32)
            acb_execute!(u_low, low, xv, pv)
            for i in 1:m
                @test Arblib.contains(u_low[i], u[i])
            end

            radius(v, i) = Float64(Arblib.radius(Arblib.realref(v[i])))
            # Re-viewing the same tape at higher precision tightens the balls.
            setprecision!(low, prec)
            u_high = Arblib.AcbRefMatrix(m, 1; prec = prec)
            acb_execute!(u_high, low, xv, pv)
            for i in 1:m
                @test radius(u_high, i) <= radius(u_low, i)
                @test Arblib.contains(u_low[i], u_high[i])
            end
        end
    end

    @testset "non-polynomial tape: $name" for (name, exprs, vars, params, ref, jac_ref) in
        nonpolynomial_acb_systems()

        F = System(exprs; variables = vars, parameters = params)
        m, n, r = length(exprs), length(vars), length(params)
        prec = 256

        eval_interp = AcbInterpreter(instruction_sequences(F).evaluate; prec = prec)
        jac_interp = AcbInterpreter(instruction_sequences(F).jacobian; prec = prec)

        # Off the branch cut of `sqrt` and away from the poles.
        xv = ComplexF64[0.8 + 0.2im, 1.3 - 0.4im][1:n]
        pv = ComplexF64[1.7 - 0.5im, -0.6 + 1.3im][1:r]

        u = Arblib.AcbRefMatrix(m, 1; prec = prec)
        acb_execute!(u, eval_interp, xv, pv)
        @test ComplexF64.(u) ≈ reshape(ref(xv, pv), m, 1) rtol = 1.0e-12

        U = Arblib.AcbRefMatrix(m, n; prec = prec)
        acb_execute_jacobian!(U, jac_interp, xv, pv)
        @test ComplexF64.(U) ≈ jac_ref(xv, pv) rtol = 1.0e-12

        # The ball at 32 bits must still contain the 256-bit value.
        low = AcbInterpreter(instruction_sequences(F).evaluate; prec = 32)
        u_low = Arblib.AcbRefMatrix(m, 1; prec = 32)
        acb_execute!(u_low, low, xv, pv)
        for i in 1:m
            @test Arblib.contains(u_low[i], u[i])
        end
    end

    # The branch-cut rejections, which the systems above stay away from.
    @testset "transcendental op kernels" begin
        prec = 256
        ball(re, im, err) = (
            z = Arblib.Acb(re, im; prec);
            Arblib.add_error!(z, Arblib.Mag(err));
            z
        )
        @var x
        function value(f, z)
            I = AcbInterpreter(instruction_sequences(System([f(x)]; variables = [x])).evaluate; prec)
            u = Arblib.AcbRefMatrix(1, 1; prec)
            acb_execute!(u, I, [z], ComplexF64[])
            return u[1]
        end
        for f in (exp, sinh, cosh, tan, tanh, asin, acos, atan, y -> y^1.5)
            @test ComplexF64(value(f, ball(0.7, -1.3, 0.0))) ≈ f(0.7 - 1.3im) rtol = 1.0e-12
        end

        # These are the widths Arb itself still answers on, with a sound but
        # discontinuous enclosure the Krawczyk hypotheses cannot use.
        for f in (asin, acos)
            @test !isfinite(value(f, ball(2.0, 0.0, 1.0e-12)))
            @test !isfinite(value(f, ball(-2.0, 0.0, 1.0e-12)))
            @test isfinite(value(f, ball(0.3, 0.0, 1.0e-12)))
        end
        @test !isfinite(value(atan, ball(0.0, 2.0, 1.0e-12)))
        @test !isfinite(value(atan, ball(0.0, -2.0, 1.0e-12)))
        @test isfinite(value(atan, ball(0.0, 0.3, 1.0e-12)))
        for f in (sqrt, y -> y^1.5)
            @test !isfinite(value(f, ball(-2.0, 0.0, 1.0e-12)))
            @test isfinite(value(f, ball(2.0, 0.0, 1.0e-12)))
        end
    end
end

# Both arithmetics enclose the exact values of the same tape, so their enclosures of
# every equation must meet, on a point and on a box.
@testset "interval and Arb enclosures of one system meet" begin
    @var x y
    F = System(
        [x^3 - 2x * y + 1 // 3, exp(x) * sin(y) - y^2, (x + 2) / (y + 3) - sqrt(x + 4)];
        variables = [x, y],
    )
    seq = instruction_sequences(F).evaluate
    interval = Interpreter(Vector{IComplexF64}, seq)
    arb = AcbInterpreter(seq; prec = 256)
    point = ComplexF64[0.7 - 0.2im, -1.3 + 0.4im]
    for r in (0.0, 1.0e-6)
        X = [IComplex(Interval(real(z) - r, real(z) + r), Interval(imag(z) - r, imag(z) + r)) for z in point]
        u = Vector{IComplexF64}(undef, 3)
        execute!(u, interval, X, IComplexF64[])
        v = Arblib.AcbRefMatrix(3, 1; prec = 256)
        acb_execute!(v, arb, acb_ref_vector(X), ComplexF64[])
        enclosures = acb_ref_vector(u)
        for i in 1:3
            @test all(isfinite, (mid(u[i]), rad(u[i])))
            @test Arblib.overlaps(enclosures[i], v[i])
        end
    end
end

@testset "a constant is enclosed again at a raised precision" begin
    @var x
    seq = instruction_sequences(System([x - 1 // 3])).evaluate
    interp = AcbInterpreter(seq; prec = 128)
    setprecision!(interp, 512)
    u = Arblib.AcbRefMatrix(1, 1; prec = 512)
    acb_execute!(u, interp, ComplexF64[0], ComplexF64[])
    @test Float64(Arblib.radius(Arblib.realref(u[1]))) < 1.0e-140
end

@testset "Principal logarithm Acb tape" begin
    prec = 256

    @testset "Acb tape value and Jacobian" begin
        @var x
        F = System([log(x + 2)]; variables = [x])
        xv = ComplexF64[0.3 + 0.2im]

        eval_interp = AcbInterpreter(instruction_sequences(F).evaluate; prec = prec)
        jac_interp = AcbInterpreter(instruction_sequences(F).jacobian; prec = prec)

        u = Arblib.AcbRefMatrix(1, 1; prec = prec)
        acb_execute!(u, eval_interp, xv, ComplexF64[])
        @test ComplexF64(u[1]) ≈ log(xv[1] + 2) rtol = 1.0e-12

        U = Arblib.AcbRefMatrix(1, 1; prec = prec)
        acb_execute_jacobian!(U, jac_interp, xv, ComplexF64[])
        @test ComplexF64(U[1, 1]) ≈ inv(xv[1] + 2) rtol = 1.0e-12
    end

    @testset "Acb principal branch cut" begin
        ball(re, im, err) = (
            z = Arblib.Acb(re, im; prec = prec);
            Arblib.add_error!(z, Arblib.Mag(err));
            z
        )
        @var x
        I = AcbInterpreter(instruction_sequences(System([log(x)]; variables = [x])).evaluate; prec)
        u = Arblib.AcbRefMatrix(1, 1; prec)
        value(z) = (acb_execute!(u, I, [z], ComplexF64[]); u[1])

        @test ComplexF64(value(ball(0.7, -1.3, 0.0))) ≈ log(0.7 - 1.3im) rtol = 1.0e-12
        @test !isfinite(value(ball(-2.0, 0.0, 1.0e-12)))
        @test isfinite(value(ball(-2.0, 0.2, 1.0e-12)))
    end
end
