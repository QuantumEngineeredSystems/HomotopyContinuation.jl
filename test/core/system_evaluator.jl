using Test
using HomotopyContinuation
using HomotopyContinuation: system_evaluator, evaluate!, evaluate_and_jacobian!, taylor!,
    taylor_prefix!, TaylorVector, EMPTY_PARAMS, FSVec, FSMat

@testset "System evaluator" begin
    @var x y a
    F = System([x^2 + y - 1, x * y - 0.5]; variables = [x, y])
    xs = ComplexF64[0.3 + 0.1im, 0.7 - 0.2im]
    xv = FSVec{ComplexF64}(xs)
    u = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    U = FSMat{ComplexF64}(zeros(ComplexF64, 2, 2))

    @testset "values and Jacobian agree with the system" begin
        E = system_evaluator(F)
        evaluate!(u, E, xv, EMPTY_PARAMS)
        @test u ≈ F(xs)
        evaluate_and_jacobian!(u, U, E, xv, EMPTY_PARAMS)
        @test u ≈ F(xs)
        @test U ≈ jacobian(F, xs)
    end

    @testset "Taylor coefficients along a line" begin
        E = system_evaluator(F)
        v = ComplexF64[0.5 - 0.3im, -0.2 + 0.4im]
        tx = TaylorVector{4, ComplexF64}(2)
        for i in 1:2
            tx[i] = (xs[i], v[i], 0, 0)
        end
        # Along x + s v, the s-coefficient is J v and the s²-coefficient is (v₁², v₁v₂).
        tx2 = TaylorVector{2, ComplexF64}(2)
        taylor_prefix!(tx2, tx)
        taylor!(u, Val(1), E, tx2, EMPTY_PARAMS)
        @test u ≈ jacobian(F, xs) * v
        tx3 = TaylorVector{3, ComplexF64}(2)
        taylor_prefix!(tx3, tx)
        taylor!(u, Val(2), E, tx3, EMPTY_PARAMS)
        @test u ≈ [v[1]^2, v[1] * v[2]]
        taylor!(u, Val(3), E, tx, EMPTY_PARAMS)
        @test all(iszero, u)
    end

    @testset "parameters and clones" begin
        P = System([x^2 - a, y - 1]; variables = [x, y], parameters = [a])
        E = system_evaluator(P)
        evaluate!(u, E, xv, FSVec{ComplexF64}(ComplexF64[2]))
        @test u ≈ [xs[1]^2 - 2, xs[2] - 1]
        E′ = system_evaluator(E)
        evaluate!(u, E′, xv, FSVec{ComplexF64}(ComplexF64[3]))
        @test u ≈ [xs[1]^2 - 3, xs[2] - 1]
    end
end
