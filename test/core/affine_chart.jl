using Test, Random
using HomotopyContinuation
using DoubleDoubles: ComplexDF64
using HomotopyContinuation: AffineChartHomotopy, TaylorVector, evaluate!,
    evaluate_and_jacobian!, taylor!
using DynamicPolynomials: @polyvar, differentiate
using MultivariatePolynomials: coefficient

using FixedSizeArrays: FixedSizeArrayDefault
buffer(A::AbstractArray) = FixedSizeArrayDefault(A)

include("../helpers/cauchy_oracle.jl")

@testset "public affine-chart behavior" begin
    @testset "an affine-chart ParameterHomotopy tracks a known projective branch" begin
        @polyvar x[1:3] q
        F = System(
            [x[1]^2 - q * x[3]^2, x[2] - x[3]];
            variables = x, parameters = [q],
        )
        H = ParameterHomotopy(F, [1.0] => [4.0])
        chart = ComplexF64[1, 2, 1]
        A = AffineChartHomotopy(H, chart)

        start = ComplexF64[1, 1, 1]
        start ./= sum(chart .* start)
        result = solve(
            A, Continuation([start]); executor = SerialExecutor(), seed = UInt32(0x00aff1ce), show_progress = false,
        )
        @test nsolutions(result) == 1
        target = only(solutions(result))
        @test target[1] / target[3] ≈ 2 atol = 1.0e-8
        @test target[2] / target[3] ≈ 1 atol = 1.0e-8
        @test sum(chart .* target) ≈ 1 atol = 1.0e-10
        @test maximum(abs, evaluate(F, target, [4.0])) < 1.0e-8
    end

    @testset "affine-chart homotopy: evaluate!, Jacobian and taylor! against its parts" begin
        Random.seed!(0x000c4a28)
        @polyvar w[1:3] q
        polys = [w[1]^2 + w[2]^2 - q * w[3]^2, w[1] * w[2] - 2q * w[3]^2]
        F = System(polys; variables = w, parameters = [q])
        pstart = ComplexF64[0.5 + 0.1im]
        ptarget = ComplexF64[1.3 - 0.7im]
        chart = randn(ComplexF64, 3)
        H = AffineChartHomotopy(ParameterHomotopy(F, pstart => ptarget), chart)
        @test size(H) == (3, 3)

        value(x, t) = (out = buffer(zeros(ComplexF64, 3)); evaluate!(out, H, buffer(x), t); Vector(out))
        truth(x, t) = ComplexF64[
            [f(w => x, [q] => t .* pstart .+ (1 - t) .* ptarget) for f in polys]...,
            sum(chart .* x) - 1,
        ]
        xv = randn(ComplexF64, 3)
        xv ./= sum(chart .* xv)
        t = 0.41 - 0.13im
        @test value(xv, t) ≈ truth(xv, t) rtol = 1.0e-12
        @test value(xv, t)[3] ≈ 0 atol = 1.0e-14

        u = buffer(zeros(ComplexF64, 3))
        U = buffer(zeros(ComplexF64, 3, 3))
        evaluate_and_jacobian!(u, U, H, buffer(xv), t)
        @test u ≈ truth(xv, t) rtol = 1.0e-12
        @test U[1:2, :] ≈ [
            ComplexF64(differentiate(f, wj)(w => xv, [q] => t .* pstart .+ (1 - t) .* ptarget))
                for f in polys, wj in w
        ] rtol = 1.0e-12
        @test U[3, :] == chart

        t0 = complex(0.37)
        taylor!(u, Val(1), H, buffer(xv), t0)
        @test Vector(u) ≈ cauchy_coefficients(λ -> value(xv, t0 + λ), 1)[2] rtol = 1.0e-9
        X = randn(ComplexF64, 3, 3)
        for K in 2:3
            tx = TaylorVector{K + 1, ComplexF64}(3)
            for i in 1:3
                tx[i] = (X[1:K, i]..., zero(ComplexF64))
            end
            taylor!(u, Val(K), H, tx, t0)
            expected = cauchy_coefficients(K) do λ
                value([sum(X[k + 1, i] * λ^k for k in 0:(K - 1)) for i in 1:3], t0 + λ)
            end[K + 1]
            @test Vector(u) ≈ expected rtol = 1.0e-8
        end
    end
end
