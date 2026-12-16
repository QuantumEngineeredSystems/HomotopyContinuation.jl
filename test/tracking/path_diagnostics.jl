using Test
using HomotopyContinuation
using HomotopyContinuation: accepted_steps, is_excess_solution, is_failed,
    last_path_point, npaths, path_number, rejected_steps, start_solution, valuation,
    winding_number
using LinearAlgebra: cond

@testset "path diagnostics on a two-solution problem" begin
    @polyvar x y
    F = System([x^2 + y^2 - 1, x + y - 1])
    result = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
    paths = path_results(result)

    @test statistics(result).failed == 0
    @test npaths(result) == length(paths)
    @test nsolutions(result) == 2
    @test statistics(result).seed == UInt32(0x1234)

    @testset "successful endpoints satisfy the mathematical system" begin
        for path in paths
            @test is_success(path)
            @test !is_failed(path)
            @test !is_at_infinity(path)
            @test !is_excess_solution(path)
            @test residual(path) < 1.0e-6
            @test maximum(abs.(evaluate(F, solution(path)))) < 1.0e-6
            @test multiplicity(path) == 1
        end
    end

    @testset "diagnostics are internally consistent" begin
        for path in paths
            @test accepted_steps(path) >= 0
            @test rejected_steps(path) >= 0
            @test accuracy(path) >= 0
            @test isfinite(accuracy(path))
            @test isfinite(cond(path))

            point, t = last_path_point(path)
            @test length(point) == length(solution(path))
            @test isfinite(real(t))
            @test isfinite(imag(t))

            @test 1 <= path_number(path) <= npaths(result)
            @test length(start_solution(path)) == length(solution(path))
            v = valuation(path)
            @test isempty(v) || length(v) == length(solution(path))
        end
        @test sort(path_number.(paths)) == collect(1:length(paths))
    end

    @testset "realness and result partitions agree" begin
        for path in paths
            @test is_real(path) == is_real(path; real_tol = 1.0e-6)
        end
        @test isempty(filter(is_failed, path_results(result)))
        @test isempty(filter(is_at_infinity, path_results(result)))
        @test length(results(result; singularity = Singularity.NONSINGULAR)) == 2
        @test isempty(results(result; singularity = Singularity.SINGULAR))
    end

    @testset "statistics count the paths by outcome" begin
        stats = statistics(result)
        @test keys(stats) == (:success, :at_infinity, :excess_solution, :failed, :coincident_paths, :seed)
        @test stats.success == count(is_success, paths)
        @test stats.at_infinity == count(is_at_infinity, paths)
        @test stats.excess_solution == count(is_excess_solution, paths)
        @test stats.failed == count(is_failed, paths)
        @test stats.success + stats.at_infinity + stats.excess_solution + stats.failed ==
            npaths(result)
    end

    @testset "text display exposes useful diagnostics" begin
        rendered = sprint(show, MIME"text/plain"(), first(paths))
        @test occursin("PathResult", rendered)
        @test occursin("steps", rendered)
        @test occursin("residual", rendered)
    end
end

@testset "valuation estimates the Puiseux exponents of the endpoint" begin
    @testset "(x - 10)^5: finite nonzero limit on a cycle of winding number 5" begin
        @polyvar x
        result = solve(
            System([(x - 10)^5]),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        paths = path_results(result)
        @test length(paths) == 5
        for path in paths
            @test winding_number(path) == 5
            @test only(valuation(path)) ≈ 0 atol = 1.0e-2
        end
    end

    @testset "two finite and two diverging paths" begin
        # Two roots are finite; the other two paths go to infinity like 1/t.
        @polyvar x y
        result = solve(
            System(
                [
                    2.3x^2 + 1.2y^2 + 3x - 2y + 3,
                    2.3x^2 + 1.2y^2 + 5x + 2y - 5,
                ],
            ),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x1f1f), show_progress = false,
        )
        paths = path_results(result)
        finite = filter(is_success, paths)
        diverging = filter(is_at_infinity, paths)
        @test length(finite) == length(diverging) == 2
        for path in diverging
            @test valuation(path) ≈ [-1, -1] atol = 1.0e-3
        end
        for path in finite
            @test all(v -> abs(v) < 0.2, valuation(path))
        end
    end

    @testset "fractional valuations on a branch of winding number 6" begin
        # Three paths reach the three roots; the other six diverge along a
        # branch x ~ t^(-1/6), y ~ t^(-2/6).
        a = [0.257, -0.139, -1.73, -0.199, 1.79, -1.32]
        @polyvar x y
        f1 = (a[1] * x^2 + a[2] * y) * (a[3] * x + a[4] * y) + 1
        f2 = (a[1] * x^2 + a[2] * y) * (a[5] * x + a[6] * y) + 1
        result = solve(
            System([f1, f2]),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x1002), show_progress = false,
        )
        paths = path_results(result)
        @test length(paths) == 9
        @test count(is_success, paths) == 3
        diverging = filter(is_at_infinity, paths)
        @test length(diverging) == 6
        for path in diverging
            @test valuation(path) ≈ [-1 / 6, -2 / 6] atol = 1.0e-2
        end
    end
end
