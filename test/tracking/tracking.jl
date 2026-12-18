using Test
import LinearAlgebra
using HomotopyContinuation
using HomotopyContinuation: accepted_steps, is_failed, rejected_steps, start_solution, track!
using DynamicPolynomials: @polyvar

@testset "Path tracking through public solve" begin
    @testset "max_step_size changes path resolution without changing the root" begin
        @polyvar x y
        F = System([x - 2, y - 3])
        seed = UInt32(0x1234)

        baseline = solve(
            F,
            TotalDegree(); executor = SerialExecutor(), seed = seed, show_progress = false,
        )
        constrained = solve(
            F,
            TotalDegree(; tracker_options = TrackerOptions(; max_step_size = 0.01)); executor = SerialExecutor(), seed = seed, show_progress = false,
        )

        @test statistics(baseline).failed == statistics(constrained).failed == 0
        @test nsolutions(baseline) == nsolutions(constrained) == 1
        @test only(solutions(baseline)) ≈ only(solutions(constrained)) atol = 1.0e-10

        baseline_path = only(path_results(baseline))
        constrained_path = only(path_results(constrained))
        @test is_success(baseline_path)
        @test is_success(constrained_path)
        @test accepted_steps(constrained_path) > accepted_steps(baseline_path)
        @test rejected_steps(constrained_path) >= 0
    end

    @testset "a start point with a singular Jacobian fails without a solution" begin
        @polyvar x y
        G = System([x^2 - 1, y^2 - 1])
        F = System([x^2 - 4, y^2 - 9])
        # G's Jacobian diag(2x, 2y) vanishes at the origin, which is also not a
        # root of G. (1, 1) is a regular root and continues to (2, 3).
        result = solve(
            F, Continuation([ComplexF64[0, 0], ComplexF64[1, 1]], G); executor = SerialExecutor(), seed = UInt32(0x51), show_progress = false,
        )
        invalid, valid = path_results(result)

        @test is_failed(invalid)
        @test !is_success(invalid)
        @test return_code(invalid) ==
            PathCode.TERMINATED_INVALID_START_SINGULAR_JACOBIAN
        @test return_code(valid) == PathCode.SUCCESS
        @test start_solution(invalid) == ComplexF64[0, 0]
        @test is_success(valid)
        @test solution(valid) ≈ ComplexF64[2, 3] atol = 1.0e-10
        @test statistics(result).failed == 1
        @test nsolutions(result) == 1
        @test only(solutions(result)) ≈ ComplexF64[2, 3] atol = 1.0e-10
    end

    @testset "a non-finite start is invalid without a singular-Jacobian verdict" begin
        @polyvar x y
        G = System([x^2 - 1, y^2 - 1])
        F = System([x^2 - 4, y^2 - 9])
        result = solve(
            F, Continuation([ComplexF64[NaN, 1], ComplexF64[1, 0]], G); executor = SerialExecutor(), seed = UInt32(0x53), show_progress = false,
        )
        nonfinite, singular_start = path_results(result)
        @test is_failed(nonfinite)
        @test return_code(nonfinite) == PathCode.TERMINATED_INVALID_START
        # G's Jacobian diag(2, 0) at (1, 0) has corank 1 and G(1, 0) ≠ 0.
        @test return_code(singular_start) ==
            PathCode.TERMINATED_INVALID_START_SINGULAR_JACOBIAN
        @test nsolutions(result) == 0
    end

    @testset "a path linear in t is tracked exactly in a few steps" begin
        # y(t) = t + 9(1 - t): every Taylor coefficient beyond the first vanishes.
        @polyvar y q
        F = System([y - q]; variables = [y], parameters = [q])
        result = solve(
            F, Continuation([[1.0 + 0.0im]], [1.0 + 0im] => [9.0 + 0im]); executor = SerialExecutor(), seed = UInt32(0x54), show_progress = false,
        )
        path = only(path_results(result))
        @test is_success(path)
        @test solution(path)[1] ≈ 9 atol = 1.0e-12
        @test accepted_steps(path) + rejected_steps(path) < 10
    end

    @testset "a path needing steps below min_step_size stops on the step size" begin
        # The root z = √p passes within 1e-6 of the branch point p = 0, where the
        # tracker must take steps far shorter than 1e-3.
        @var z p
        F = System([z^2 - p]; variables = [z], parameters = [p])
        result = solve(
            F, Continuation([ComplexF64[1]], ComplexF64[1] => ComplexF64[-1 + 1.0e-6im]; tracker_options = TrackerOptions(; min_step_size = 1.0e-3)); executor = SerialExecutor(), seed = UInt32(0x55), show_progress = false,
        )
        path = only(path_results(result))
        @test is_failed(path)
        @test return_code(path) == PathCode.TERMINATED_STEP_SIZE
        @test accepted_steps(path) + rejected_steps(path) < 100
    end
end

@testset "Tracker, EndgameTracker, track and track!" begin
    @var x t
    H = Homotopy([x^2 - (1 + 3t)], t)

    tracker = Tracker(H; options = TrackerOptions(; max_steps = 500))
    @test track!(tracker, [2.0], 1.0 => 0.5) == HomotopyContinuation.TrackerCode.SUCCESS
    r = track(tracker, [2.0], 1.0 => 0.5)
    @test is_success(r)
    @test solution(r) ≈ [sqrt(2.5)] atol = 1.0e-10
    @test start_solution(r) == [2.0]

    eg = EndgameTracker(H; options = EndgameOptions(; endgame_start = 0.05))
    @test track!(eg, [2.0]) == HomotopyContinuation.EndgameCode.SUCCESS
    r = track(eg, ComplexF64[-2])
    @test is_success(r)
    @test solution(r) ≈ [-1.0] atol = 1.0e-10

    # A double root at t = 0 needs the endgame.
    G = Homotopy([x^2 - t], t)
    r = track(EndgameTracker(Tracker(G)), [1.0])
    @test is_success(r)
    @test is_singular(r)
    @test abs(only(solution(r))) < 1.0e-6

    @var a
    @test_throws ArgumentError Tracker(Homotopy([x^2 - a * t], t; parameters = [a]))

    # Multi-threaded solves restore the caller's BLAS thread count, even concurrently or on error.
    nt = min(2, Threads.nthreads())
    orig_blas = LinearAlgebra.BLAS.get_num_threads()
    try
        LinearAlgebra.BLAS.set_num_threads(2)
        expected_blas = LinearAlgebra.BLAS.get_num_threads()
        F_mt = System([x^3 - 1])
        t1 = Threads.@spawn solve(F_mt; executor = ThreadedExecutor(; ntasks = nt), show_progress = false, seed = 1)
        t2 = Threads.@spawn solve(F_mt; executor = ThreadedExecutor(; ntasks = nt), show_progress = false, seed = 2)
        @test length(solutions(fetch(t1))) == 3
        @test length(solutions(fetch(t2))) == 3
        @test LinearAlgebra.BLAS.get_num_threads() == expected_blas
        expected_err = nt > 1 ? TaskFailedException : ErrorException
        @test_throws expected_err solve(
            F_mt,
            TotalDegree(; early_stop_callback = _ -> error("test abort"));
            executor = ThreadedExecutor(; ntasks = nt),
            show_progress = false,
            seed = 3,
        )
        @test LinearAlgebra.BLAS.get_num_threads() == expected_blas
    finally
        LinearAlgebra.BLAS.set_num_threads(orig_blas)
    end
end
