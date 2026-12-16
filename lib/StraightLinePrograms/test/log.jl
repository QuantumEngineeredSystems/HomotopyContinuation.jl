using Test
using MultivariatePolynomials: degree, differentiate
using StraightLinePrograms: @var, Expression, CompileMode, EMPTY_PARAMS, Evaluator, FSMat,
    FSVec, SystemSpec, evaluate, evaluate_and_jacobian!, is_polynomial, lower, subs

@testset "Principal logarithm" begin
    @var x

    @testset "Expression frontend" begin
        @test sprint(show, log(x)) == "log(x)"
        @test evaluate(log(Expression(2))) == log(2)
        @test log(Expression(1)) == zero(Expression)
        @test differentiate(log(x), x) == inv(x)
        @test evaluate(subs(log(x + 2), x => 1)) == log(3)
        @test_throws ArgumentError degree(log(x), [x])
        @test !is_polynomial(log(x), [x])
    end

    @testset "value and Jacobian agree across compilation backends" begin
        x0 = 0.3 + 0.2im
        truth = log(x0 + 2)
        jac_truth = inv(x0 + 2)
        spec = SystemSpec([log(x + 2)], [x], Expression[])
        u = FSVec{ComplexF64}(zeros(ComplexF64, 1))
        U = FSMat{ComplexF64}(zeros(ComplexF64, 1, 1))
        xv = FSVec{ComplexF64}(ComplexF64[x0])

        for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
            E = Evaluator(lower(spec, mode))
            evaluate_and_jacobian!(u, U, E, xv, EMPTY_PARAMS)
            @test u[1] ≈ truth rtol = 1.0e-12
            @test U[1, 1] ≈ jac_truth rtol = 1.0e-12
        end
    end
end
