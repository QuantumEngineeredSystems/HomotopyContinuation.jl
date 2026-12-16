using Test
using LinearAlgebra: norm, svdvals
using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry
using HomotopyContinuationCore: nvariables
using MonodromyHomotopy: trace_residual
using NumericalAlgebraicGeometry: DecompositionCode, WitnessSetCode, deflations
using DynamicPolynomials: @polyvar

@testset "Deflation" begin
    @testset "isolated singular roots" begin
        @polyvar x y

        # Already regular point needs zero deflation stages.
        F_reg = System([x^2 - 1]; variables = [x])
        d_reg = deflate(F_reg, [1.0 + 1.0e-4]; seed = 1)
        @test is_success(d_reg)
        @test deflations(d_reg) == 0
        @test dim(d_reg) == 0
        @test abs(solution(d_reg)[1] - 1.0) < 1.0e-12
        @test occursin("regular", sprint(show, d_reg))

        # Double root: 1 deflation stage recovers full machine precision.
        F_dbl = System([(x - 1)^2]; variables = [x])
        d_dbl = deflate(F_dbl, [1.0 + 1.0e-4im]; seed = 2)
        @test is_success(d_dbl)
        @test deflations(d_dbl) == 1
        @test abs(solution(d_dbl)[1] - 1.0) < 1.0e-12
        @test norm(evaluate(system(d_dbl), solution(d_dbl))) < 1.0e-12
        @test svdvals(jacobian(system(d_dbl), solution(d_dbl)))[end] > 1.0e-4

        # Triple root: 2 deflation stages.
        F_tri = System([(x - 1)^3]; variables = [x])
        d_tri = deflate(F_tri, [1.0 + 1.0e-3]; seed = 3)
        @test is_success(d_tri)
        @test deflations(d_tri) == 2
        @test abs(solution(d_tri)[1] - 1.0) < 1.0e-12

        # Fat point: ideal (x - 1, y - 2)^2 in C^2.
        F_fat = System([(x - 1)^2, (x - 1) * (y - 2), (y - 2)^2]; variables = [x, y])
        d_fat = deflate(F_fat, [1.0 + 1.0e-4, 2.0 - 1.0e-4]; seed = 4)
        @test is_success(d_fat)
        @test deflations(d_fat) == 1
        @test norm(solution(d_fat)[1:2] - ComplexF64[1.0, 2.0]) < 1.0e-12

        # Budget exhaustion returns is_success == false.
        d_cap = deflate(F_tri, [1.0 + 1.0e-3]; max_deflations = 1, seed = 5)
        @test !is_success(d_cap)
        @test deflations(d_cap) == 1
        @test occursin("singular", sprint(show, d_cap))

        # max_deflations = 0 performs no deflation stages.
        d_zero = deflate(F_dbl, [1.0]; max_deflations = 0, seed = 6)
        @test !is_success(d_zero)
        @test deflations(d_zero) == 0

        # Deterministic under a fixed seed.
        d_a = deflate(F_fat, [1.0 + 1.0e-4, 2.0 - 1.0e-4]; seed = 42)
        d_b = deflate(F_fat, [1.0 + 1.0e-4, 2.0 - 1.0e-4]; seed = 42)
        @test is_success(d_a)
        @test statistics(d_a).seed == UInt32(42)
        @test solution(d_a) == solution(d_b)
        @test deflations(d_a) == deflations(d_b)

        # Non-root critical point is rejected immediately without exhausting budget.
        d_nonroot = deflate(System([x^2 - 1]; variables = [x]), [0.0]; seed = 43)
        @test !is_success(d_nonroot)
        @test deflations(d_nonroot) == 1

        # Ojika1 system (multiplicity 3 at [1, 2]) from a 1e-2 perturbed starting point.
        F_ojika1 = System([x^2 + y - 3, x + 0.125 * y^2 - 1.5]; variables = [x, y])
        d_ojika1 = deflate(F_ojika1, [1.01, 1.99]; seed = 44)
        @test is_success(d_ojika1)
        @test deflations(d_ojika1) == 2
        @test norm(solution(d_ojika1)[1:2] - ComplexF64[1.0, 2.0]) < 1.0e-10
    end

    @testset "positive-dimensional singular components" begin
        @polyvar x y z

        # Double circle in C^2: dim 1, degree 2.
        F_circ = System([(x^2 + y^2 - 1)^2]; variables = [x, y])
        L_circ = AffineSubspace([1.0 0.3], [0.2])
        y0 = (0.12 + sqrt(0.12^2 + 4 * 1.09 * 0.96)) / (2 * 1.09)
        x0 = 0.2 - 0.3 * y0

        d_circ = deflate(F_circ, [x0 + 1.0e-5, y0 - 1.0e-5]; dim = 1, seed = 10)
        @test is_success(d_circ)
        @test deflations(d_circ) == 1
        @test dim(d_circ) == 1
        @test abs(solution(d_circ)[1]^2 + solution(d_circ)[2]^2 - 1) < 1.0e-12

        W_circ = deflate(
            F_circ, L_circ, [x0 + 1.0e-5, y0 - 1.0e-5];
            seed = 11, show_progress = false,
        )
        @test dim(W_circ) == 1
        @test degree(W_circ) == 2
        @test return_code(W_circ) == WitnessSetCode.SUCCESS
        @test trace_residual(trace_test(W_circ; seed = 12)) < 1.0e-8
        for p in solutions(W_circ)
            @test abs(p[1]^2 + p[2]^2 - 1) < 1.0e-10
            @test abs(p[1] + 0.3 * p[2] - 0.2) < 1.0e-10
        end

        # Slice move works on the deflated witness set.
        L_new = AffineSubspace(
            hcat([0.2 1.0], zeros(1, nvariables(system(W_circ)) - 2)),
            [0.1],
        )
        W_moved = move_slice(W_circ, L_new; seed = 13, show_progress = false)
        @test degree(W_moved) == 2
        for p in solutions(W_moved)
            @test abs(p[1]^2 + p[2]^2 - 1) < 1.0e-10
            @test abs(0.2 * p[1] + p[2] - 0.1) < 1.0e-10
        end

        # Double line in C^3: x^2 = 0, y - z = 0 (dim 1, degree 1).
        F_line = System([x^2, y - z]; variables = [x, y, z])
        L_line = AffineSubspace([0.0 1.0 1.0], [2.0])
        W_line = deflate(
            F_line, L_line, [1.0e-5, 1.0, 1.0];
            seed = 14, show_progress = false,
        )
        @test dim(W_line) == 1
        @test degree(W_line) == 1
        @test return_code(W_line) == WitnessSetCode.SUCCESS
        @test norm(solutions(W_line)[1][1:3] - ComplexF64[0.0, 1.0, 1.0]) < 1.0e-10

        # Non-reduced surface in C^3: (x^2 + y^2 + z^2 - 1)^2 = 0 (dim 2, degree 2).
        F_sph = System([(x^2 + y^2 + z^2 - 1)^2]; variables = [x, y, z])
        L_sph = AffineSubspace([1.0 0.0 0.0; 0.0 1.0 0.0], [0.0, 0.0])
        W_sph = deflate(
            F_sph, L_sph, [1.0e-5, -1.0e-5, 1.0 + 1.0e-5];
            seed = 15, show_progress = false,
        )
        @test dim(W_sph) == 2
        @test degree(W_sph) == 2
        @test return_code(W_sph) == WitnessSetCode.SUCCESS
        @test trace_residual(trace_test(W_sph; seed = 16)) < 1.0e-8

        # 0-dimensional witness set via codim-0 slice.
        L0 = AffineSubspace(zeros(ComplexF64, 0, 1), ComplexF64[])
        W0 = deflate(
            System([(x - 2)^2]; variables = [x]), L0, [2.0 + 1.0e-4];
            seed = 17, show_progress = false,
        )
        @test dim(W0) == 0
        @test degree(W0) == 1
        @test abs(solutions(W0)[1][1] - 2.0) < 1.0e-12

        # Double parabola in C^3 (r = 1 > 0 non-linear component: y - x^2 = 0, z^2 = 0).
        F_parab = System([y - x^2, z^2]; variables = [x, y, z])
        L_parab = AffineSubspace([1.0 0.5 0.2], [1.5])
        W_parab = deflate(
            F_parab, L_parab, [1.0 + 1.0e-4, 1.0 - 1.0e-4, 1.0e-4];
            seed = 19, show_progress = false,
        )
        @test dim(W_parab) == 1
        @test degree(W_parab) == 2
        @test return_code(W_parab) == WitnessSetCode.SUCCESS
        @test return_code(trace_test(W_parab; trace_tol = 1.0e-10, seed = 20)) ==
            TraceTestCode.COMPLETE
        N_parab = solve([W_parab], IrreducibleDecomposition(); seed = 21, show_progress = false)
        @test return_code(N_parab) == DecompositionCode.COMPLETE
        @test length(irreducible_components(N_parab)) == 1
        @test degree(only(irreducible_components(N_parab))) == 2

        # Budget exhaustion on a witness set reports lost paths.
        W_cap = deflate(
            F_circ, L_circ, [x0, y0];
            max_deflations = 0, seed = 18, show_progress = false,
        )
        @test return_code(W_cap) == WitnessSetCode.PATHS_LOST
        @test statistics(W_cap).lost_paths == 1
        @test isempty(solutions(W_cap))
    end

    @testset "input validation" begin
        @polyvar x y a
        F = System([(x - 1)^2, y]; variables = [x, y])
        Fp = System([(x - a)^2]; variables = [x], parameters = [a])

        @test_throws ArgumentError deflate(Fp, [1.0])
        @test_throws ArgumentError deflate(F, [1.0])
        @test_throws ArgumentError deflate(F, [NaN, 0.0])
        @test_throws ArgumentError deflate(F, [1.0, 0.0]; dim = -1)
        @test_throws ArgumentError deflate(F, [1.0, 0.0]; dim = 2)
        @test_throws ArgumentError deflate(F, [1.0, 0.0]; max_deflations = -1)
        @test_throws ArgumentError deflate(F, [1.0, 0.0]; rank_tol = 0.0)
        @test_throws ArgumentError deflate(F, [1.0, 0.0]; rank_tol = 1.0)
        @test_throws ArgumentError deflate(F, AffineSubspace([1.0 0.0 0.0], [0.0]), [1.0, 0.0])
        @test_throws ArgumentError deflate(F, AffineSubspace([1.0 0.0; 0.0 1.0], [1.0, 0.0]), [1.0, 0.0])
        @test_throws ArgumentError deflate(F, AffineSubspace([0.0 0.0], [0.0]), [1.0, 0.0])
        @test_throws ArgumentError deflate(
            System([x^2 + y^2]; variables = [x, y]),
            AffineSubspace([1.0 1.0], [0.0]),
            [0.0, 0.0],
        )
    end
end
