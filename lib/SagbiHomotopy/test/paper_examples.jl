using Test
using Random: MersenneTwister
using DynamicPolynomials: @polyvar
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuationCore
using HomotopyContinuationCore: npaths, nvariables
using SagbiHomotopy
using SagbiHomotopy: SagbiWeightCode, base_locus_solutions, basis, grassmannian_sagbi,
    homotopy_result, map_degree, monomial_map_degree, nblocks, weight

const TEST_SEED = UInt32(20260210)

function verify_solutions(S::SagbiSystem, sols::Vector{Vector{ComplexF64}}; tol = 1.0e-7)
    F = System(S)
    for x in sols
        @test maximum(abs, evaluate(F, x)) < tol
    end
    return nothing
end

@testset "Paper examples and solver contracts" begin
    @testset "Example 4.1 (P3)" begin
        @var x y z
        B = [x^2 + 1, y^2 + 1, x * y + z^2, Expression(1)]
        w = [-2, -2, -3]
        @test map_degree(B; variables = [x, y, z], seed = TEST_SEED) == 8
        @test monomial_map_degree(B, w; variables = [x, y, z]) == 8

        rng = MersenneTwister(TEST_SEED)
        A = rand(rng, -100:100, 3, 4)
        S = SagbiSystem(A, B; variables = [x, y, z])
        res = solve(
            S, Sagbi(; weight = w, check_degree = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test return_code(res) == SagbiCode.SUCCESS
        @test nsolutions(res) == 8
        verify_solutions(S, solutions(res))

        # Also test linear-equation constructor with @var auxiliary variables
        @var p[1:4]
        S_lin = SagbiSystem(A * p, B, p; variables = [x, y, z])
        res_lin = solve(
            S_lin, Sagbi(; weight = w);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test nsolutions(res_lin) == 8
    end

    @testset "Example 4.2 (semimixed)" begin
        @var x y z
        B = [[x, y, x^2 + y^2, Expression(1)], [y, z, x^2 + y^2, x^3 + z^3]]
        det = detect_sagbi_weight(B; variables = [x, y, z])
        @test return_code(det) == SagbiWeightCode.FOUND
        w = weight(det)
        @test map_degree(B; variables = [x, y, z], seed = TEST_SEED) == 1
        @test monomial_map_degree(B, w; variables = [x, y, z]) == 1

        rng = MersenneTwister(TEST_SEED)
        As = [rand(rng, -100:100, 2, 4), rand(rng, -100:100, 1, 4)]
        S = SagbiSystem(As, B; variables = [x, y, z])
        res = solve(
            S, Sagbi(; check_degree = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test return_code(res) == SagbiCode.SUCCESS
        @test nsolutions(res) == 6
        verify_solutions(S, solutions(res))
    end

    @testset "Example 4.3 (degree drop and base locus)" begin
        @var x y
        B = [x * (x^2 + y^2 - 2 * x), x * (5 - 4 * y), y * (x^2 + y^2 - 2 * x), y * (5 - 4 * y)]
        w = [-2, -1]
        @test map_degree(B; variables = [x, y], seed = TEST_SEED) == 2
        @test monomial_map_degree(B, w; variables = [x, y]) == 1

        rng = MersenneTwister(TEST_SEED)
        A = randn(rng, ComplexF64, 2, 4)
        S = SagbiSystem(A, B; variables = [x, y])

        res1 = solve(
            S, Sagbi(; weight = w, check_degree = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test return_code(res1) == SagbiCode.DEGREE_DROP
        @test nsolutions(res1) == 2
        @test isempty(base_locus_solutions(res1))

        res2 = solve(
            S, Sagbi(; weight = w, check_degree = true, include_base_locus = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test return_code(res2) == SagbiCode.DEGREE_DROP
        @test length(solutions(homotopy_result(res2))) == 2
        @test length(base_locus_solutions(res2)) == 2
        @test nsolutions(res2) == 4
        verify_solutions(S, solutions(res2))
    end

    @testset "Section 5.1 (Grassmannians Gr(2,5), Gr(2,6), Gr(3,6))" begin
        for (k, m, expected_deg) in ((2, 5, 5), (2, 6, 14), (3, 6, 42))
            vars, B, w = grassmannian_sagbi(k, m)
            d = k * (m - k)
            rng = MersenneTwister(TEST_SEED)
            A = randn(rng, ComplexF64, d, length(B))
            S = SagbiSystem(A, B; variables = vars)
            res = solve(
                S, Sagbi(; weight = w);
                executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
            )
            @test nsolutions(res) == expected_deg
            @test npaths(homotopy_result(res)) == expected_deg
            verify_solutions(S, solutions(res))
        end
    end

    @testset "the homotopy does not depend on the executor" begin
        vars, B, w = grassmannian_sagbi(2, 6)
        A = randn(MersenneTwister(TEST_SEED), ComplexF64, 8, length(B))
        S = SagbiSystem(A, B; variables = vars)
        gpu = GPUExecutor(KernelAbstractions.CPU(); fallback = SerialExecutor())
        sols(exec) = solutions(
            solve(S, Sagbi(; weight = w); executor = exec, seed = TEST_SEED, show_progress = false),
        )
        @test sols(gpu) == sols(SerialExecutor())
    end

    @testset "Example 4.4 (vary_linear_part on special linear slice of Gr(2,5))" begin
        vars, B, w = grassmannian_sagbi(2, 5)
        rng = MersenneTwister(TEST_SEED)
        A = zeros(ComplexF64, 6, 10)
        A[1:3, 1:5] .= rand(rng, -10:10, 3, 5)
        A[4:6, 6:10] .= rand(rng, -10:10, 3, 5)
        S = SagbiSystem(A, B; variables = vars)
        res = solve(
            S, Sagbi(; weight = w, vary_linear_part = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test npaths(homotopy_result(res)) == 5
        verify_solutions(S, solutions(res))
    end

    @testset "Section 5.2 (nonlinear oscillators N=1, M=2)" begin
        rng = MersenneTwister(TEST_SEED)
        N, M = 1, 2
        @var u[1:M, 1:N] v[1:M, 1:N]
        vars = vcat(vec(u), vec(v))
        L = M + 3 + N - 1

        B = Vector{Vector{Expression}}(undef, 2 * M * N)
        for k in 1:N, i in 1:M
            r1 = 2 * i - 1 + 2 * M * (k - 1)
            r2 = 2 * i + 2 * M * (k - 1)
            row1 = Expression[Expression(1), u[i, k], v[i, k]]
            row2 = Expression[Expression(1), u[i, k], v[i, k]]
            for j in 1:M
                push!(row1, u[i, k] * (u[j, k]^2 + v[j, k]^2))
                push!(row2, v[i, k] * (u[j, k]^2 + v[j, k]^2))
            end
            B[r1] = row1
            B[r2] = row2
        end

        As = [reshape(rand(rng, Float64, L), 1, L) for _ in 1:(2 * M * N)]
        S = SagbiSystem(As, B; variables = vars)
        w = vcat(fill(2, M), fill(1, M))

        res = solve(
            S, Sagbi(; weight = w);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test nsolutions(res) == 25
        @test npaths(homotopy_result(res)) == 25
        verify_solutions(S, solutions(res))

        # Verify automatic weight detection finds a valid SAGBI weight quickly
        det = detect_sagbi_weight(B; variables = vars)
        @test return_code(det) == SagbiWeightCode.FOUND
    end

    @testset "detect_horizontal_structure and @polyvar inputs" begin
        @polyvar x y
        F = System([3 * (x^2 + y^2) + 2 * x - 1, 5 * (x^2 + y^2) - 4 * y + 2]; variables = [x, y])
        S = detect_horizontal_structure(F)
        @test nvariables(S) == 2
        @test nblocks(S) == 1
        res = solve(
            S, Sagbi();
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test nsolutions(res) == 2
        verify_solutions(S, solutions(res))
    end

    @testset "Serial and threaded determinism" begin
        vars, B, w = grassmannian_sagbi(2, 5)
        rng = MersenneTwister(TEST_SEED)
        A = randn(rng, ComplexF64, 6, 10)
        S = SagbiSystem(A, B; variables = vars)
        r_ser = solve(S, Sagbi(; weight = w); executor = SerialExecutor(), seed = TEST_SEED, show_progress = false)
        r_threaded = solve(S, Sagbi(; weight = w); executor = ThreadedExecutor(), seed = TEST_SEED, show_progress = false)
        @test nsolutions(r_ser) == nsolutions(r_threaded) == 5

        vars6, B6, w6 = grassmannian_sagbi(2, 6)
        rng6 = MersenneTwister(TEST_SEED)
        A6 = randn(rng6, ComplexF64, 8, 15)
        S6 = SagbiSystem(A6, B6; variables = vars6)
        r6_ser = solve(
            S6, Sagbi(; weight = w6, vary_linear_part = true);
            executor = SerialExecutor(), seed = TEST_SEED, show_progress = false,
        )
        r6_threaded = solve(
            S6, Sagbi(; weight = w6, vary_linear_part = true);
            executor = ThreadedExecutor(), seed = TEST_SEED, show_progress = false,
        )
        @test nsolutions(r6_ser) == nsolutions(r6_threaded) == 14
        verify_solutions(S6, solutions(r6_threaded))
    end
end
