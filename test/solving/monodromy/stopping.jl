using Test, Random
using HomotopyContinuation
using HomotopyContinuation: extrinsic, trace_residual, trace_tol
using MonodromyHomotopy: find_start_pair
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

dense(vars, d::Int, rng) = sum(randn(rng, ComplexF64) * m for m in MP.monomials(vars, 0:d))

@testset "Monodromy stopping" begin
    @testset "a parameter run finds every solution of a dense family" begin
        @polyvar x y p[1:2]
        # Five fruitless generations of unit-scale loops left a solution out in 11
        # of these runs for d = 2 and in every run for d = 5.
        for (d, seeds) in ((2, 1:20), (5, 1:3))
            rng = MersenneTwister(2026 + d)
            F = System(
                [dense([x, y], d, rng) + p[1], dense([x, y], d, rng) + p[2]];
                variables = [x, y], parameters = p,
            )
            for seed in seeds
                r = solve(
                    F, Monodromy(); executor = SerialExecutor(), seed = UInt32(seed),
                    show_progress = false,
                )
                @test nsolutions(r) == d^2
                @test return_code(r) in
                    (MonodromyCode.HEURISTIC_STOP, MonodromyCode.MAX_LOOPS_NO_PROGRESS)
            end
        end
    end

    @testset "a pinned parameter stays on its sub-family" begin
        @polyvar x y p[1:2]
        # On p₁ = 1 the factor y² = 1 decouples, so loops there reach two of the four
        # solutions.
        F = System(
            [x^2 - p[2], (y^2 - 1) + (p[1] - 1) * (y - x)];
            variables = [x, y], parameters = p,
        )
        p0 = ComplexF64[1, 2 + 1im]
        x0 = [sqrt(p0[2]), 1.0 + 0im]
        pinned(rng, q) = [q[1]; randn(rng, ComplexF64)]
        for seed in 1:3
            r = solve(
                F, Monodromy([x0], p0; parameter_sampler = pinned);
                executor = SerialExecutor(), seed = UInt32(seed), show_progress = false,
            )
            @test nsolutions(r) == 2
            @test all(s -> abs(s[2]^2 - 1) < 1.0e-8, solutions(r))
        end
    end

    @testset "a single solution ends on the cap, not on a met estimate" begin
        @polyvar x p
        F = System([x^2 - (p - 1.0e5)]; variables = [x], parameters = [p])
        r = solve(
            F, Monodromy([[sqrt(complex(1.0 - 1.0e5))]], [1.0 + 0im]);
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test nsolutions(r) == 1
        @test return_code(r) == MonodromyCode.MAX_LOOPS_NO_PROGRESS
        @test statistics(r).fruitless_bound > 100
    end

    @polyvar z[1:3]
    Q = System([z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1]; variables = z)
    x = find_start_pair(Q; seed = UInt32(99)).x
    L = rand_subspace(3; codim = 2, through = x, seed = 99)
    A, b = extrinsic(L).A, extrinsic(L).b
    # Loops that stay close to the base swap the two points rarely.
    near_base(δ) = (rng, _) -> AffineSubspace(
        A .+ δ .* randn(rng, ComplexF64, size(A)), b .+ δ .* randn(rng, ComplexF64, length(b)),
    )

    @testset "a failing trace test keeps a subspace run going" begin
        # Twenty fruitless generations stopped four of these runs with one point.
        for seed in 1:10
            r = solve(
                Q, Monodromy([x], L; parameter_sampler = near_base(0.05));
                executor = SerialExecutor(), seed = UInt32(seed), show_progress = false,
            )
            @test nsolutions(r) == 2
            @test return_code(r) == MonodromyCode.SUCCESS
        end
    end

    @testset "a subspace run that cannot complete reports a failing trace" begin
        algorithm = Monodromy([x], L; parameter_sampler = (_, _) -> L, max_loops_no_progress = 10)
        for exec in (SerialExecutor(), ThreadedExecutor())
            r = solve(Q, algorithm; executor = exec, seed = UInt32(3), show_progress = false)
            @test nsolutions(r) == 1
            @test return_code(r) == MonodromyCode.INCOMPLETE
            @test statistics(r).trace_collected
            @test trace_residual(r) > trace_tol(r)
        end
    end
end
