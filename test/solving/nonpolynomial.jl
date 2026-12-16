using Test
using Random: MersenneTwister, rand
using HomotopyContinuation
using HomotopyContinuation: CompileMode, fix_parameters

include("../helpers/test_systems.jl")

const NONPOLY_MODES = (
    CompileMode.INTERPRETED,
    CompileMode.COMPILED,
    CompileMode.COMPILED_ALL,
)

function finite_difference_jacobian(f, x; h = 1.0e-6)
    y = f(x)
    J = zeros(ComplexF64, length(y), length(x))
    for j in eachindex(x)
        step = zeros(ComplexF64, length(x))
        step[j] = h
        J[:, j] .= (f(x .+ step) .- f(x .- step)) ./ (2h)
    end
    return J
end

include("../helpers/solution_sets.jl")


@testset "non-polynomial systems through the public API" begin
    @testset "transcendental parameter continuation follows a known curve" begin
        @var x[1:10] t
        functions = [
            sin(t), cos(t), exp(t), tan(t), asin(t), acos(t), atan(t), sinh(t), cosh(t), tanh(t),
        ]
        at(τ) = ComplexF64[
            sin(τ), cos(τ), exp(τ), tan(τ), asin(τ), acos(τ), atan(τ), sinh(τ), cosh(τ), tanh(τ),
        ]
        F = System(x - functions; variables = x, parameters = [t])
        result = solve(
            F, Continuation([at(π / 4)], ComplexF64[π / 4] => ComplexF64[π / 8]); executor = SerialExecutor(), show_progress = false,
        )
        @test nsolutions(result) == 1
        @test only(solutions(result)) ≈ at(π / 8)
    end

    @testset "sqrt-parameter continuation reaches the analytic target roots" begin
        @var x y a
        F = System([sqrt(a) * x^2 + x - 1, x + y - 1]; variables = [x, y], parameters = [a])
        roots(s) = [(-1 + sign * sqrt(1 + 4s)) / (2s) for sign in (1, -1)]
        starts = [ComplexF64[r, 1 - r] for r in roots(2.0)]

        result = solve(
            F, Continuation(starts, ComplexF64[4] => ComplexF64[9]); executor = SerialExecutor(), show_progress = false,
        )
        @test statistics(result).failed == 0
        @test nsolutions(result) == 2
        @test sort(real.(first.(solutions(result)))) ≈ sort(roots(3.0)) atol = 1.0e-8
    end

    @testset "rational monodromy is backend independent" begin
        @var x y u[1:4]
        for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED_ALL)
            F = System(
                [u[1] / x^2 + u[2], u[3] / y^2 + u[4]];
                variables = [x, y], parameters = u, compile = mode,
            )
            result = solve(
                F,
                Monodromy(; target_solutions_count = 4, max_loops_no_progress = 100); executor = SerialExecutor(), seed = UInt32(0x6e70), show_progress = false,
            )
            @test nsolutions(result) == 4
        end
    end

    @testset "rational triangulation has six critical points" begin
        @var A1[1:3, 1:4] A2[1:3, 1:4]
        @var x[1:3] u1[1:2] u2[1:2]
        y1 = A1 * [x; 1]
        y2 = A2 * [x; 1]
        objective = sum((u1 - y1[1:2] ./ y1[3]) .^ 2) +
            sum((u2 - y2[1:2] ./ y2[3]) .^ 2)
        F = System(
            differentiate(objective, x);
            variables = x, parameters = [u1; u2; vec(A1); vec(A2)],
        )
        result = solve(
            F,
            Monodromy(; max_loops_no_progress = 100, target_solutions_count = 6); executor = SerialExecutor(), seed = UInt32(0x6e71), show_progress = false,
        )
        @test nsolutions(result) == 6
    end

    @testset "completeness detects a missing expression-system solution" begin
        @var x y a b c
        F = System([x^2 + y^2 - 1, a * x + b * y + c]; variables = [x, y], parameters = [a, b, c])
        p = ComplexF64[1, 2, 3]
        roots = [
            ComplexF64[-0.6 - 0.8im, -1.2 + 0.4im],
            ComplexF64[-0.6 + 0.8im, -1.2 - 0.4im],
        ]
        @test return_code(trace_test(F, roots, p; show_progress = false)) == TraceTestCode.COMPLETE
        @test return_code(trace_test(F, roots[1:1], p; show_progress = false)) != TraceTestCode.COMPLETE
    end

    @testset "polynomial-only start methods reject non-polynomial equations" begin
        @var x y
        F = System([x / y - 2, x^2 + y^2 - 5]; variables = [x, y])
        @test_throws ArgumentError solve(F, TotalDegree(); executor = SerialExecutor(), show_progress = false)
        @test_throws ArgumentError solve(F, Polyhedral(); executor = SerialExecutor(), show_progress = false)

        L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
        @test_throws ArgumentError solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), show_progress = false)
    end

    @testset "polyhedral solve agrees between expression and polynomial frontends" begin
        @var x y
        @polyvar u v
        expression_system = System([x^2 + y - 1, x + y^2 - 1]; variables = [x, y])
        polynomial_system = System([u^2 + v - 1, u + v^2 - 1])
        expr_result = solve(expression_system, Polyhedral(); executor = SerialExecutor(), show_progress = false)
        poly_result = solve(polynomial_system, Polyhedral(); executor = SerialExecutor(), show_progress = false)
        @test same_solution_set(solutions(expr_result), solutions(poly_result); atol = 1.0e-7)

        sparse = System([x^3 * y^2 - 3, x^2 * y^3 - 5]; variables = [x, y])
        polyhedral = solve(sparse, Polyhedral(); executor = SerialExecutor(), show_progress = false)
        total_degree = solve(sparse, TotalDegree(); executor = SerialExecutor(), show_progress = false)
        @test nsolutions(polyhedral) == 5
        @test same_solution_set(solutions(polyhedral), solutions(total_degree); atol = 1.0e-7)
    end

    @testset "overdetermined expression system is squared up correctly" begin
        @var x y
        F = System([x^2 + y^2 - 1, x - y, x^3 - y^3]; variables = [x, y])
        result = solve(F, Polyhedral(); executor = SerialExecutor(), show_progress = false)
        root = inv(sqrt(2))
        @test nsolutions(result) == 2
        @test same_solution_set(
            solutions(result),
            [ComplexF64[root, root], ComplexF64[-root, -root]];
            atol = 1.0e-7,
        )
    end

    @testset "sliced solve substitutes parameters through the Expression frontend" begin
        @var x y a
        @polyvar u v b
        L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
        F = System([a * x^2 + y^2 - 1]; variables = [x, y], parameters = [a])
        G = System([b * u^2 + v^2 - 1]; variables = [u, v], parameters = [b])
        expr_result = solve(
            slice(fix_parameters(F, [2.0]), L),
            TotalDegree(); executor = SerialExecutor(), show_progress = false,
        )
        poly_result = solve(
            slice(fix_parameters(G, [2.0]), L),
            TotalDegree(); executor = SerialExecutor(), show_progress = false,
        )
        @test same_solution_set(solutions(expr_result), solutions(poly_result); atol = 1.0e-7)

        H = fix_parameters(
            System([a / x + y - 2]; variables = [x, y], parameters = [a]),
            ComplexF64[3],
        )
        @test evaluate(H, ComplexF64[2, 0.5]) ≈ ComplexF64[0]
    end
end
