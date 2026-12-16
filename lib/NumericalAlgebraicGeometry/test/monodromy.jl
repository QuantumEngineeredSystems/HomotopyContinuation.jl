using Test, Random
using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry
using MonodromyHomotopy: trace_residual
using NumericalAlgebraicGeometry: WitnessSetCode
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

@testset "Witness sets by monodromy" begin
    @testset "subspace monodromy and trace test" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        W = solve(
            Q, Witness(; solver = Monodromy(), dim = 2);
            executor = SerialExecutor(), seed = 99, show_progress = false,
        )
        @test W isa WitnessSet
        @test degree(W) == 2
        @test dim(W) == 2
        @test return_code(W) == WitnessSetCode.SUCCESS
        @test trace_residual(trace_test(W; seed = 0x7ace)) < 1.0e-8
        for x in solutions(W)
            @test abs(x[1]^2 + 2x[2]^2 + 3x[3]^2 + x[1] * x[2] - 1) < 1.0e-8
        end
        @test degree(
            solve(
                Q, Witness(; solver = Monodromy(), codim = 1);
                executor = SerialExecutor(), seed = 99, show_progress = false,
            )
        ) == 2

        @test_throws ArgumentError solve(
            Q, Witness(; solver = Monodromy(), dim = 1);
            executor = SerialExecutor(), seed = 99, show_progress = false,
        )
        @test_throws ArgumentError Witness(; solver = Monodromy())
        @test_throws ArgumentError Witness()
        @test_throws ArgumentError Witness(; solver = Monodromy(), subspace = rand_subspace(3; codim = 1))
    end

    @testset "a trace that summed no path does not stop the run" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        # Two steps cannot reach the halfway subspace, so every loop fails before
        # it contributes to the trace.
        algorithm = Witness(;
            solver = Monodromy(; max_loops_no_progress = 2, tracker_options = TrackerOptions(; max_steps = 2)), dim = 2
        )
        for exec in (SerialExecutor(), ThreadedExecutor())
            W = @test_logs (:warn, r"MAX_LOOPS_NO_PROGRESS") solve(Q, algorithm; executor = exec, seed = UInt32(99), show_progress = false)
            @test degree(W) == 1
            @test return_code(W) == WitnessSetCode.MONODROMY_STOPPED
        end
    end

    @testset "a passing trace outranks the heuristic stop" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        W = solve(
            Q,
            Witness(;
                solver = Monodromy(), dim = 2
            ); executor = SerialExecutor(), seed = UInt32(99), show_progress = false,
        )
        # The start set is complete, so the first generation finds nothing new and
        # passes the trace; the heuristic fires at the same check.
        algorithm = Monodromy(solutions(W), subspace(W); max_loops_no_progress = 1)
        for exec in (SerialExecutor(), ThreadedExecutor())
            r = solve(Q, algorithm; executor = exec, seed = UInt32(5), show_progress = false)
            @test return_code(r) == MonodromyCode.SUCCESS
            @test nsolutions(r) == 2
        end
    end

    @testset "a seeded subspace run is the same on SerialExecutor and ThreadedExecutor" begin
        @polyvar z[1:3]
        Q = System([z[1]^3 + 2z[2]^2 * z[3] + 3z[3]^3 + z[1] * z[2] - 1]; variables = z)
        W = solve(
            Q,
            Witness(;
                solver = Monodromy(), dim = 2
            ); executor = SerialExecutor(), seed = UInt32(99), show_progress = false,
        )
        L = subspace(W)
        start = solutions(W)[1:1]
        sub = Monodromy(start, L)
        serial_sub = solve(Q, sub; executor = SerialExecutor(), seed = UInt32(8), show_progress = false)
        threaded_sub = solve(Q, sub; executor = ThreadedExecutor(), seed = UInt32(8), show_progress = false)
        @test return_code(threaded_sub) == return_code(serial_sub)
        @test solutions(threaded_sub) == solutions(serial_sub)
        @test trace_residual(threaded_sub) === trace_residual(serial_sub)
    end

    @testset "an incomplete witness set is never reported complete" begin
        @polyvar z[1:3]
        Q = System([z[1]^4 + 2z[2]^4 + 3z[3]^4 + z[1] * z[2] - 1]; variables = z)
        W = solve(Q, Witness(; dim = 2); seed = UInt32(5), show_progress = false)
        L = subspace(W)
        P = solutions(W)
        @test degree(W) == length(P) == 4

        # The trace of the complete set is rounding noise; a strict subset's is not.
        @test trace_residual(trace_test(W; seed = UInt32(1))) < 1.0e-10
        for k in 1:3
            @test trace_residual(trace_test(WitnessSet(Q, L, P[1:k]); seed = UInt32(1))) > 1.0e-6
        end

        incomplete_runs = 0
        for seed in 1:10, loops in (1, 2)
            r = solve(
                Q, Monodromy([P[1]], L; max_loops_no_progress = loops); executor = SerialExecutor(), seed = UInt32(seed), show_progress = false,
            )
            @test nsolutions(r) <= 4
            @test (return_code(r) == MonodromyCode.SUCCESS) == (nsolutions(r) == 4)
            if nsolutions(r) < 4
                incomplete_runs += 1
                @test return_code(r) == MonodromyCode.INCOMPLETE
                @test trace_residual(r) > 1.0e-6
            end
        end
        # The budget is tight enough that some runs stop short of the fiber.
        @test incomplete_runs >= 1
    end

    @testset "trace discriminates a complete slice" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        # Each loop swaps the two points with probability about one half; five
        # fruitless loops stopped a seed in eight while the trace proved a point missing.
        for seed in UInt32[1, 2, 6, 14, 24, 25, 53, 61, 76, 78, 79, 84, 88]
            W = solve(
                Q, Witness(; solver = Monodromy(), dim = 2);
                executor = SerialExecutor(), seed, show_progress = false,
            )
            @test degree(W) == 2
        end
        W = solve(
            Q, Witness(; solver = Monodromy(), dim = 2);
            executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test trace_residual(trace_test(W; seed = 0x7ace)) < 1.0e-6
    end
end

function rand_poly(vars, d::Int; homogeneous::Bool = false)
    mons = MP.monomials(vars, homogeneous ? (d:d) : 0:d)
    return sum(randn(ComplexF64) * m for m in mons)
end

@testset "linear subspaces (dim/codim, trace test)" begin
    Random.seed!(0x00011e01)
    @polyvar x[1:4]
    f1 = rand_poly(x, 6)
    F = System([f1]; variables = x)
    by_monodromy(dimension::NamedTuple; kwargs...) =
        Witness(; solver = Monodromy(; kwargs...), dimension...)
    W = solve(F, by_monodromy((; dim = 3)); executor = SerialExecutor(), seed = 0x00011e02, show_progress = false)
    @test degree(W) == 6
    @test trace_residual(trace_test(W; seed = 0x7ace)) < 1.0e-6

    # Without a passing trace test the loops stop on the heuristic, which warns.
    W = solve(F, by_monodromy((; dim = 3); stop_on_trace_test = false); executor = SerialExecutor(), seed = 0x00011e03, show_progress = false)
    @test degree(W) == 6
    W = solve(
        F, by_monodromy((; dim = 3); trace_tol = 1.0e-50); executor = SerialExecutor(), seed = 0x00011e04, show_progress = false,
    )
    @test degree(W) == 6
    @test_logs (:warn, r"may be incomplete") solve(
        F, by_monodromy((; dim = 3); stop_on_trace_test = false); executor = SerialExecutor(), seed = 0x00011e03, show_progress = false,
    )

    # homogeneous hypersurface in P^3
    f1h = rand_poly(x, 6; homogeneous = true)
    Fh = System([f1h]; variables = x)
    W = solve(Fh, by_monodromy((; dim = 2)); executor = SerialExecutor(), seed = 0x00011e05, show_progress = false)
    @test degree(W) == 6
    @test trace_residual(trace_test(W; seed = 0x7ace)) < 1.0e-6

    # curve of degree 6*3*4 = 72 in C^4
    Fc = System([f1, rand_poly(x, 3), rand_poly(x, 4)]; variables = x)
    W = solve(Fc, by_monodromy((; codim = 3)); executor = SerialExecutor(), seed = 0x00011e06, show_progress = false)
    @test degree(W) == 72
    @test trace_residual(trace_test(W; seed = 0x7ace)) < 1.0e-6
end
