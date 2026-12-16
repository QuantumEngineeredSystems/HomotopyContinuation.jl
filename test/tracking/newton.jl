using Test
using HomotopyContinuation
using HomotopyContinuation: NewtonCache, NewtonCode
using LinearAlgebra: cond

@testset "standalone Newton scenarios" begin
    @polyvar x y
    F = System([x^2 + y^2 - 1, x - y])
    root = 1 / sqrt(2)

    @testset "two basins converge to the two circle-diagonal roots" begin
        positive = newton(F, [root + 0.05, root - 0.05])
        negative = newton(F, [-root - 0.05, -root + 0.05])

        @test is_success(positive)
        @test is_success(negative)
        @test residual(positive) < 1.0e-12
        @test residual(negative) < 1.0e-12
        @test solution(positive) ≈ ComplexF64[root, root] atol = 1.0e-8
        @test solution(negative) ≈ ComplexF64[-root, -root] atol = 1.0e-8
    end

    @testset "extended precision reaches a tighter residual" begin
        ordinary = newton(F, [root + 0.05, root - 0.05])
        extended = newton(F, [root + 0.05, root - 0.05]; extended_precision = true)
        @test is_success(extended)
        @test residual(extended) < 1.0e-14
        @test residual(extended) <= residual(ordinary)
    end

    @testset "iteration and first-step guards report their public outcomes" begin
        limited = newton(F, [root + 0.05, root - 0.05]; max_iters = 1)
        @test !is_success(limited)
        @test return_code(limited) == NewtonCode.MAX_ITERS
        @test occursin("iters = 1", sprint(show, limited))

        rejected = newton(
            F, [root + 0.05, root - 0.05]; max_abs_norm_first_update = 1.0e-6,
        )
        @test !is_success(rejected)
        @test return_code(rejected) == NewtonCode.REJECTED
    end

    @testset "an update within the tolerance is success whether or not it contracts" begin
        # Newton halves the error at the double root of [x^2, y^2]: every step
        # contracts and the update falls below atol well before max_iters.
        double = newton(System([x^2, y^2]), [1.0e-3, 1.0e-3])
        @test return_code(double) == NewtonCode.SUCCESS
        @test accuracy(double) <= 1.0e-8

        exact = newton(System([x - 1, y - 2]), [1.0, 2.0]; atol = 0.0)
        @test return_code(exact) == NewtonCode.SUCCESS
        @test residual(exact) == 0
    end

    @testset "consistent overdetermined problem converges by least squares" begin
        G = System([x^2 + y^2 - 1, x - y, x * y - 0.5])
        result = newton(G, [root + 0.02, root - 0.02])
        @test is_success(result)
        @test residual(result) < 1.0e-10
        @test solution(result) ≈ ComplexF64[root, root] atol = 1.0e-8
    end

    @testset "underdetermined Newton lands on the solution variety" begin
        C = System([x^2 + y^2 - 1])
        result = newton(C, [1.1, 0.2])
        @test is_success(result)
        point = solution(result)
        @test abs(point[1]^2 + point[2]^2 - 1) < 1.0e-10

        extended = newton(C, [1.1, 0.2]; extended_precision = true)
        @test is_success(extended)
        @test residual(extended) < 1.0e-14
    end

    @testset "a non-finite update is rejected, not accepted" begin
        # The Jacobian of x² - 1 vanishes at 0, so the first update is not finite.
        @var z
        G = System([z^2 - 1])
        for min_contraction_iters in (1, typemax(Int))
            result = newton(G, [0.0]; min_contraction_iters)
            @test !is_success(result)
            @test return_code(result) == NewtonCode.REJECTED
            @test solution(result) == ComplexF64[0]
        end
    end

    @testset "an exact root is a success even where the Jacobian is singular" begin
        @var u v
        S_sing = System([u^2, v^2])
        cache = NewtonCache(S_sing)
        result = newton(cache, [0.0, 0.0])
        @test is_success(result)
        @test residual(result) == 0
        @test accuracy(result) == 0
        @test solution(result) == ComplexF64[0, 0]
        @test cond(cache) == Inf

        # A nonzero but singular Jacobian also reports Inf condition number, not NaN.
        S_rank1 = System([u + v - 1, u + v - 1])
        cache_r1 = NewtonCache(S_rank1)
        @test is_success(newton(cache_r1, [1.0, 0.0]))
        @test cond(cache_r1) == Inf

        # Large exact singular roots must not fail due to probe overflow.
        S_large_sing = System([(u - 1.0e160)^2]; variables = [u])
        @test is_success(newton(S_large_sing, [1.0e160]))

        # Underflowing coefficients evaluate to zero everywhere and must be rejected.
        @var a b w
        S_under = System([a * b * (w - 1)]; variables = [w], parameters = [a, b])
        res_under = newton(S_under, [2.0], [1.0e-200, 1.0e-200])
        @test !is_success(res_under)
        @test return_code(res_under) == NewtonCode.REJECTED
    end

    @testset "reusable public NewtonCache preserves independent solves" begin
        cache = NewtonCache(F)
        positive = newton(cache, [root + 0.05, root - 0.05])
        negative = newton(cache, [-root - 0.05, -root + 0.05])
        @test is_success(positive)
        @test is_success(negative)
        @test solution(positive) ≈ ComplexF64[root, root] atol = 1.0e-8
        @test solution(negative) ≈ ComplexF64[-root, -root] atol = 1.0e-8
    end

    @testset "underdetermined Newton handles non-finite and ill-conditioned Jacobians" begin
        @var u v w
        # Non-finite evaluation at u = 0 returns REJECTED instead of a LAPACK exception.
        S_inv = System([inv(u) - 1.0]; variables = [u, v])
        res_inv = newton(S_inv, [0.0, 1.0]; max_iters = 2)
        @test !is_success(res_inv)
        @test return_code(res_inv) == NewtonCode.REJECTED

        # Numerically rank-deficient wide Jacobian `J = [1 0 0; 1e17 1 0]` (parameter `p`
        # prevents compile-time equation scaling) pivots columns and falls back to SVD,
        # picking the minimum-norm step (`‖x₁‖ ≈ 1`) rather than `[2, -1e17, 0]`.
        @var p
        S_wide = System([u - 2.0, p * (u - 1.0) + v]; variables = [u, v, w], parameters = [p])
        res_wide = newton(S_wide, [0.0, 0.0, 0.0], [1.0e17]; max_iters = 1)
        @test all(isfinite, solution(res_wide))
        @test abs(solution(res_wide)[1] - 1.0) < 1.0e-6
        @test abs(solution(res_wide)[2]) < 1.0e-6
    end
end
