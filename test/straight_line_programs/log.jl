using Test
using HomotopyContinuation
using StraightLinePrograms: is_polynomial

@testset "Principal logarithm" begin
    @var x

    @testset "Expression frontend" begin
        @test sprint(show, log(x)) == "log(x)"
        @test to_number(log(Expression(2))) == log(2)
        @test log(Expression(1)) == zero(Expression)
        @test differentiate(log(x), x) == inv(x)
        @test to_number(subs(log(x + 2), x => 1)) == log(3)
        @test_throws ArgumentError degree(log(x), [x])
        @test !is_polynomial(log(x), [x])
    end

    @testset "value and Jacobian agree across compilation backends" begin
        x0 = 0.3 + 0.2im
        truth = log(x0 + 2)
        jac_truth = inv(x0 + 2)

        for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
            F = System([log(x + 2)]; variables = [x], compile = mode)
            @test only(evaluate(F, [x0])) ≈ truth rtol = 1.0e-12
            @test jacobian(F, [x0])[1, 1] ≈ jac_truth rtol = 1.0e-12
        end
    end
end
