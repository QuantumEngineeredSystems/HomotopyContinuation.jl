using Test
using HomotopyContinuation
using HomotopyContinuation: is_excess_solution, npaths

include("../helpers/minors_polys.jl")

@testset "Overdetermined systems" begin
    # x² = 1, y² = 1, xy = 1 has exactly the two solutions (1,1) and (-1,-1).
    # Squaring the system up tracks four paths; the two extra endpoints must not
    # be returned as solutions of the original system.
    @testset "TotalDegree separates genuine and excess roots ($exec)" for exec in
        (SerialExecutor(), ThreadedExecutor())
        @polyvar x y
        F = System([x^2 - 1, y^2 - 1, x * y - 1])
        result = solve(F, TotalDegree(); executor = exec, seed = UInt32(0x42), show_progress = false)

        @test npaths(result) == 4
        @test nsolutions(result) == 2
        @test count(is_success, path_results(result)) == 2
        @test statistics(result).excess_solution + statistics(result).at_infinity + statistics(result).failed == 2

        for s in solutions(result)
            @test maximum(abs.(evaluate(F, s))) < 1.0e-8
        end
        rsols = sort(real_solutions(result); by = first)
        @test length(rsols) == 2
        @test rsols[1] ≈ [-1.0, -1.0] atol = 1.0e-8
        @test rsols[2] ≈ [1.0, 1.0] atol = 1.0e-8
    end

    @testset "an inconsistent system has no solution, however small its least-squares residual" begin
        # x = 1 + 1e-7 misses both roots of x² = 1; Gauss-Newton still converges to
        # the least-squares minimiser near x = 1.
        @polyvar x
        # Scaling one equation must not hide the residual of the other.
        for F in (System([x^2 - 1, x - 1 - 1.0e-7]), System([1.0e6 * (x^2 - 1), x - 1 - 1.0e-7]))
            for seed in UInt32.(1:5)
                result = solve(F, TotalDegree(); seed, show_progress = false)
                @test nsolutions(result) == 0
                @test statistics(result).success == 0
            end
        end
        G = System([x^2 - 1, x - 1])
        @test all(seed -> nsolutions(solve(G, TotalDegree(); seed, show_progress = false)) == 1, UInt32.(1:5))
        # A redundant equation whose gradient vanishes at a regular root must still be retained.
        H = System([x - 1 // 3, (3 * x - 1)^2])
        @test all(seed -> nsolutions(solve(H, TotalDegree(); seed, show_progress = false)) == 1, UInt32.(1:5))
    end

    @testset "Polyhedral separates genuine and excess roots ($exec)" for exec in
        (SerialExecutor(), ThreadedExecutor())
        @polyvar x y
        F = System([x^2 - 1, y^2 - 1, x * y - 1])
        result = solve(F, Polyhedral(); executor = exec, seed = UInt32(0x42), show_progress = false)

        @test nsolutions(result) == 2
        @test count(is_success, path_results(result)) == 2
        @test all(s -> maximum(abs.(evaluate(F, s))) < 1.0e-8, solutions(result))
    end

    @testset "randomization is reproducible at a fixed seed" begin
        @polyvar x y
        F = System([x^2 - 1, y^2 - 1, x * y - 1])
        r1 = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(7), show_progress = false)
        r2 = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(7), show_progress = false)

        @test sort(map(first, solutions(r1)); by = real) ≈
            sort(map(first, solutions(r2)); by = real)
        @test statistics(r1).excess_solution == statistics(r2).excess_solution
    end

    # x = y, x² + y² = 1, xy = 1/2 has exactly the roots ±(1/√2, 1/√2). The excess
    # endpoints solve the randomized square system to working precision yet leave
    # an O(1) residual in the original equations.
    @testset "excess endpoints are roots of the square-up only (seed $s)" for s in
        UInt32.(1:5)
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y, x * y - 1 // 2])
        result = solve(F, TotalDegree(); executor = SerialExecutor(), seed = s, show_progress = false)

        @test npaths(result) == 4
        @test nsolutions(result) == 2
        @test statistics(result).excess_solution == 2
        exact = [fill(-1 / sqrt(2), 2), fill(1 / sqrt(2), 2)]
        @test sort(real_solutions(result); by = first) ≈ exact atol = 1.0e-12
        for sol in solutions(result)
            @test maximum(abs.(evaluate(F, sol))) < 1.0e-12
        end

        excess = filter(is_excess_solution, path_results(result))
        for pr in excess
            @test residual(pr) < 1.0e-12
            @test maximum(abs.(evaluate(F, solution(pr)))) > 0.1
            @test minimum(e -> maximum(abs.(solution(pr) .- e)), exact) > 0.1
        end
        @test maximum(abs.(solution(excess[1]) .- solution(excess[2]))) > 0.1
    end

    @testset "singular solution of an overdetermined system is retained" begin
        @polyvar x y
        F = System([(x - 1)^2, y - 1, (x - 1) * y])
        result = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(3), show_progress = false)

        @test nsolutions(result; singularity = Singularity.ANY) >= 1
        @test any(results(result; singularity = Singularity.ANY)) do r
            s = solution(r)
            abs(s[1] - 1) < 1.0e-4 && abs(s[2] - 1) < 1.0e-4 &&
                maximum(abs.(evaluate(F, s))) < 1.0e-6
        end
    end

    # 10 degree-six equations in three variables. Squaring up gives 6³ = 216
    # paths: 80 genuine roots and 136 excess roots of the randomized square system.
    @testset "3 by 5 minors classify all 216 paths" begin
        F = System(minors_polys())
        @test size(F) == (10, 3)
        result = solve(
            F,
            TotalDegree(); executor = ThreadedExecutor(), seed = UInt32(0x1234), show_progress = false,
        )

        @test npaths(result) == 216
        @test count(is_success, path_results(result)) == 80
        @test nsolutions(result) == 80
        @test statistics(result).excess_solution == 136
        @test statistics(result).failed == 0
    end

    @testset "underdetermined affine and projective input is rejected" begin
        @polyvar x y z
        affine = System([2.3 * x^2 + 1.2 * y^2 + 3x - 2y + 3])
        @test_throws ArgumentError solve(
            affine, TotalDegree(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test_throws ArgumentError solve(
            affine, Polyhedral(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )

        projective = System([2.3 * x^2 + 1.2 * y^2 + 3x * z])
        @test_throws "affine chart" solve(
            projective, TotalDegree(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test_throws "affine chart" solve(
            projective, Polyhedral(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
    end

    @testset "underdetermined parameter continuation is rejected" begin
        @polyvar x y z a b
        F = System([x^2 - a]; variables = [x, y], parameters = [a, b])
        @test_throws ArgumentError solve(
            F, Continuation([[1.0, 1.0]], [1, 0] => [2, 4]); executor = SerialExecutor(), show_progress = false,
        )

        F_projective = System(
            [x * y + (b - a) * z^2];
            variables = [x, y, z], parameters = [a, b],
        )
        @test_throws ArgumentError solve(
            F_projective, Continuation([[1.0, 1.0, 1.0]], [1, 0] => [2, 4]); executor = SerialExecutor(), show_progress = false,
        )
    end

    @testset "square systems are unaffected" begin
        @polyvar x y
        F = System([x^2 - 1, y^2 - 4])
        result = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        @test nsolutions(result) == 4
        @test statistics(result).excess_solution == 0
        @test statistics(result).failed == 0
    end
end
