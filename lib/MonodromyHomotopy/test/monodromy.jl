using Test
using HomotopyContinuationCore
using MonodromyHomotopy
using MonodromyHomotopy: find_start_pair
using DynamicPolynomials: @polyvar
using LinearAlgebra: LinearAlgebra as LA
using Random: Random

include("../../../test/helpers/solution_sets.jl")

@testset "Monodromy" begin
    @testset "find_start_pair" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        pair = find_start_pair(F; seed = 0xf00d)
        @test abs(pair.x[1]^2 + pair.x[2]^2 - pair.p[1]) < 1.0e-10
        @test abs(pair.x[1] + pair.x[2] - pair.p[2]) < 1.0e-10

        @polyvar q[1:2]
        G = System(
            [y[1]^2 * q[1]^2 + y[2] * q[2]^3 - 1, y[1] + y[2] - q[1]];
            variables = y,
            parameters = q,
        )
        pair2 = find_start_pair(G; seed = 0xf00d)
        @test abs(pair2.x[1]^2 * pair2.p[1]^2 + pair2.x[2] * pair2.p[2]^3 - 1) < 1.0e-8
        @test abs(pair2.x[1] + pair2.x[2] - pair2.p[1]) < 1.0e-8

        @polyvar u
        pair3 = find_start_pair(System([u^2 - 4]; variables = [u]); seed = 0xf00d)
        @test isempty(pair3.p)
        @test abs(pair3.x[1]^2 - 4) < 1.0e-8
    end

    @testset "known two-sheeted family and permutations" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )

        result = solve(
            F,
            Monodromy(; record_permutations = true); executor = SerialExecutor(), seed = UInt32(4242), show_progress = false,
        )
        @test nsolutions(result) == 2
        @test return_code(result) in (MonodromyCode.SUCCESS, MonodromyCode.HEURISTIC_STOP)
        for x in solutions(result)
            p0 = base_point(result)
            @test abs(x[1]^2 + x[2]^2 - p0[1]) < 1.0e-8
            @test abs(x[1] + x[2] - p0[2]) < 1.0e-8
        end

        @test !statistics(result).trace_collected
        @test_throws ArgumentError trace_residual(result)

        perm = monodromy_permutations(result)
        @test size(perm, 1) == 2
        @test all(j -> sort(perm[:, j]) == [1, 2], axes(perm, 2))
        @test any(j -> perm[:, j] == [2, 1], axes(perm, 2))

        counted = solve(
            F,
            Monodromy(; target_solutions_count = 2); executor = SerialExecutor(), seed = UInt32(7), show_progress = false,
        )
        @test nsolutions(counted) == 2
        @test return_code(counted) == MonodromyCode.SUCCESS
        @test return_code(counted) == MonodromyCode.SUCCESS
    end

    @testset "public start-solution routes" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        p0 = ComplexF64[3, 1]
        base = solve(
            System([y[1]^2 + y[2]^2 - 3, y[1] + y[2] - 1]; variables = y),
            TotalDegree(); seed = UInt32(5), show_progress = false,
        )
        @test nsolutions(base) == 2

        from_result = solve(
            F,
            Monodromy(base, p0; target_solutions_count = 2); executor = SerialExecutor(), seed = UInt32(5), show_progress = false,
        )
        @test nsolutions(from_result) == 2

        from_one = solve(
            F,
            Monodromy([solutions(base)[1]], p0; target_solutions_count = 2, max_loops_no_progress = 50); executor = SerialExecutor(), seed = UInt32(5), show_progress = false,
        )
        @test nsolutions(from_one) == 2
    end

    @testset "group actions change orbit counting, not the solved fiber" begin
        @polyvar u q
        F = System([u^2 - q]; variables = [u], parameters = [q])

        quotient = solve(
            F,
            Monodromy([[2.0 + 0im]], [4.0 + 0im]; group_actions = s -> [-s[1]]); executor = SerialExecutor(), seed = UInt32(100), show_progress = false,
        )
        ordinary = solve(
            F,
            Monodromy([[2.0 + 0im]], [4.0 + 0im]); executor = SerialExecutor(), seed = UInt32(100), show_progress = false,
        )

        @test nsolutions(quotient) == 1
        @test nsolutions(ordinary) == 2
        @test all(x -> abs(x[1]^2 - 4) < 1.0e-8, solutions(ordinary))
    end

    @testset "invalid monodromy input" begin
        @polyvar z[1:3]
        Q = System(
            [z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1];
            variables = z,
        )
        @test_throws ArgumentError Monodromy(; rtol = NaN)
        @test_throws ArgumentError Monodromy(; trace_tol = Inf)
        @test_throws ArgumentError Monodromy(; rtol = "invalid")
        @test_throws ArgumentError solve(Q, Monodromy(); executor = SerialExecutor(), show_progress = false)
    end

    @testset "a seeded run is the same on SerialExecutor and ThreadedExecutor" begin
        @polyvar x[1:3] a[1:3, 1:3] b[1:3]
        q = [
            x[1]^2 + 2x[2] * x[3] - 3x[3]^2 + x[1] * x[2],
            2x[2]^2 - x[1] * x[3] + x[3]^2 + 3x[1]^2,
            x[3]^2 + x[1] * x[2] - 2x[2]^2 + x[1]^2 * x[3],
        ]
        F = System(
            [q[i] + sum(a[i, j] * x[j] for j in 1:3) + b[i] for i in 1:3];
            variables = x, parameters = [vec(a); b],
        )
        algorithm = Monodromy(; record_permutations = true)
        serial = solve(F, algorithm; executor = SerialExecutor(), seed = UInt32(4242), show_progress = false)
        @test nsolutions(serial) > 2
        for exec in (ThreadedExecutor(), ThreadedExecutor(; ntasks = 1))
            r = solve(F, algorithm; executor = exec, seed = UInt32(4242), show_progress = false)
            @test return_code(r) == return_code(serial)
            @test solutions(r) == solutions(serial)
            @test monodromy_permutations(r) == monodromy_permutations(serial)
        end
    end

    # An interrupt reaches a run only where it waits for its tasks, which a run on
    # one thread never does.
    Threads.nthreads() > 1 && @testset "an interrupt stops a threaded run promptly" begin
        @var u[1:3]
        parts = [dense_poly(u, 3; coeff_name = Symbol(:k, i)) for i in 1:3]
        F = System(
            [first(part) for part in parts];
            variables = u, parameters = reduce(vcat, [last(part) for part in parts]),
        )
        solve(
            F, Monodromy(; target_solutions_count = 4); executor = ThreadedExecutor(), seed = UInt32(3), show_progress = false,
        )
        # Without the interrupt this runs until the timeout.
        endless = Monodromy(; target_solutions_count = 10^6, monodromy_options = MonodromyOptions(; timeout = 60.0))
        t₀ = time()
        task = @async solve(F, endless; executor = ThreadedExecutor(), seed = UInt32(3), show_progress = false)
        sleep(1.0)
        @test !istaskdone(task)
        istaskdone(task) || schedule(task, InterruptException(); error = true)
        r = fetch(task)
        @test return_code(r) == MonodromyCode.INTERRUPTED
        @test time() - t₀ < 20
    end

    @testset "SerialExecutor and ThreadedExecutor recover the same four-sheeted fiber" begin
        @polyvar y[1:2] q[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - q[1]^2, y[1] * y[2] - q[2]^3];
            variables = y,
            parameters = q,
        )
        algorithm = Monodromy(; target_solutions_count = 4, max_loops_no_progress = 50)
        serial = solve(F, algorithm; executor = SerialExecutor(), seed = UInt32(123), show_progress = false)
        threaded = solve(F, algorithm; executor = ThreadedExecutor(), seed = UInt32(123), show_progress = false)

        @test nsolutions(serial) == nsolutions(threaded) == 4
        for x in solutions(serial)
            @test any(y -> maximum(abs.(x .- y)) < 1.0e-8, solutions(threaded))
        end
    end

    @testset "solution completeness" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        result = solve(
            F,
            Monodromy(; target_solutions_count = 2); executor = SerialExecutor(), seed = UInt32(21), show_progress = false,
        )
        @test return_code(trace_test(result; show_progress = false)) == TraceTestCode.COMPLETE

        s = solutions(result)
        q0 = Vector(base_point(result))
        verdict(sols; kwargs...) = trace_test(
            F, sols, q0; executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
            kwargs...,
        )
        @test return_code(verdict(s)) == TraceTestCode.COMPLETE
        @test incomplete_tol(verdict(s)) == Inf
        # The parameter form proves no point missing, since a complete fiber of a
        # reducible incidence variety can leave a nonlinear trace.
        @test return_code(verdict([s[1]])) == TraceTestCode.INCONCLUSIVE
        # A repeated point is one witness, not two.
        @test return_code(verdict([s[1], s[1]])) == TraceTestCode.INCONCLUSIVE
        # A non-solution cannot be continued, so the trace is short a summand.
        lost = verdict([s[1], s[1] .+ 0.3])
        @test return_code(lost) == TraceTestCode.INCONCLUSIVE
        @test isnan(trace_residual(lost))
        # Paths that cannot reach the auxiliary fiber leave no witnesses to test.
        starved = verdict(s; tracker_options = TrackerOptions(; max_steps = 1))
        @test return_code(starved) == TraceTestCode.INCONCLUSIVE
        @test isnan(trace_residual(starved))
    end

    @testset "the parameter trace test holds the trace to 1e-14 by default" begin
        @polyvar x y a b c
        F = System(
            [x^2 + y^2 - 1, a * x + b * y + c]; variables = [x, y], parameters = [a, b, c],
        )
        p = ComplexF64[1, 2, 3]
        # Both roots, each moved off the fiber by 1e-10: a trace residual far
        # above 1e-14 and far below the 1e-6 that stops a monodromy run.
        roots = [
            ComplexF64[-0.6 - 0.8im, -1.2 + 0.4im] .+ 1.0e-10,
            ComplexF64[-0.6 + 0.8im, -1.2 - 0.4im] .+ 1.0e-10,
        ]
        opts = (; seed = UInt32(1), show_progress = false)
        t = trace_test(F, roots, p; opts...)
        @test return_code(t) == TraceTestCode.INCONCLUSIVE
        @test trace_tol(t) == 1.0e-14
        @test 1.0e-14 < trace_residual(t) < 1.0e-6
        @test return_code(trace_test(F, roots, p; trace_tol = 1.0e-6, opts...)) ==
            TraceTestCode.COMPLETE
        @test_throws ArgumentError trace_test(F, roots, p; trace_tol = 0)
        @test_throws ArgumentError trace_test(F, roots, p; trace_tol = Inf)
        @test_throws ArgumentError trace_test(F, roots, p; trace_tol = 1.0e-6, incomplete_tol = 1.0e-8)
        @test_throws ArgumentError trace_test(F, roots, p; incomplete_tol = NaN)
    end

    # On the incidence variety of `x^2 - p^2`, the two lines `x = ±p` are separate
    # components: the point `p` alone is complete on the components through it, and
    # the complete fiber `{p, -p}` has a nonlinear trace.
    @testset "the parameter trace test never says INCOMPLETE" begin
        @polyvar x q
        F = System([x^2 - q^2]; variables = [x], parameters = [q])
        p = ComplexF64[0.7 + 0.2im]
        opts = (; executor = SerialExecutor(), seed = UInt32(3), show_progress = false)
        @test return_code(trace_test(F, [p], p; opts...)) == TraceTestCode.COMPLETE
        both = trace_test(F, [p, -p], p; opts...)
        @test return_code(both) == TraceTestCode.INCONCLUSIVE
        @test trace_residual(both) > 1.0e-6
        @test incomplete_tol(both) == Inf
    end

    @testset "the trace test of a monodromy result needs a System" begin
        @polyvar x q u
        C = System([u^2 - 1]; variables = [u]) ∘
            System([x^2 + q]; variables = [x], parameters = [q])
        R = solve(
            C, Monodromy(; max_loops_no_progress = 2); seed = UInt32(1), show_progress = false,
        )
        @test_throws ArgumentError trace_test(R)
    end

    @testset "start admission: singular non-roots are rejected, near-roots refined" begin
        @polyvar x p
        F = System([x^2 - p]; variables = [x], parameters = [p])
        run(starts) = solve(
            F, Monodromy(starts, ComplexF64[1]; target_solutions_count = 2, max_loops_no_progress = 5); executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )

        # x = 0 is not a root of x² - 1 and has a singular derivative.
        rejected = @test_logs (:warn,) run([ComplexF64[0]])
        @test nsolutions(rejected) == 0
        @test return_code(rejected) != MonodromyCode.SUCCESS
        @test return_code(rejected) == MonodromyCode.INVALID_STARTVALUE

        for starts in ([ComplexF64[1.01]], [ComplexF64[0], ComplexF64[1.01]])
            refined = run(starts)
            @test nsolutions(refined) == 2
            @test return_code(refined) == MonodromyCode.SUCCESS
            @test all(s -> abs(s[1]^2 - 1) < 1.0e-10, solutions(refined))
            @test same_solution_set(solutions(refined), [ComplexF64[1], ComplexF64[-1]])
        end
    end

    @testset "loop reuse policies and heuristic stopping" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )
        for reuse in (ReuseLoops.ALL, ReuseLoops.RANDOM, ReuseLoops.NONE)
            result = solve(
                F,
                Monodromy(; target_solutions_count = 2, monodromy_options = MonodromyOptions(; reuse_loops = reuse)); executor = SerialExecutor(), seed = UInt32(303), show_progress = false,
            )
            @test nsolutions(result) == 2
        end

        stopped = solve(
            F,
            Monodromy(; max_loops_no_progress = 2); executor = SerialExecutor(), seed = UInt32(300), show_progress = false,
        )
        @test 1 <= nsolutions(stopped) <= 2
        @test return_code(stopped) == MonodromyCode.MAX_LOOPS_NO_PROGRESS
        @test statistics(stopped).fruitless_bound > 2
    end

    @testset "duplicate-check public modes" begin
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y,
            parameters = p,
        )

        heuristic = solve(
            F,
            Monodromy(; target_solutions_count = 2); executor = SerialExecutor(), seed = UInt32(404), show_progress = false,
        )
        @test nsolutions(heuristic) == 2
        @test !statistics(heuristic).certified_check
        @test statistics(heuristic).discarded_uncertified == 0
        @test system(heuristic) === F
        @test trace_tol(heuristic) == 1.0e-6

        @test_throws TypeError Monodromy(; duplicate_check = :certified)
        # Without HomotopyContinuationCertification loaded.
        @test_throws ArgumentError Monodromy(;
            duplicate_check = MonodromyHomotopy.CertifiedDuplicates(),
        )
    end
    # The trace sums one path per solution along the newest loop. A stop inside a
    # generation leaves it short, and a short sum is not a trace test.
    @testset "a run stopped inside a generation claims no trace test" begin
        @polyvar x y z
        Q = System([x^4 + y^4 + z^4 + x * y - 1]; variables = [x, y, z])
        q0 = ComplexF64[1, 0, 0]
        L = rand_subspace(3; dim = 1, through = q0, seed = 0x51ab)
        opts = (; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        full = solve(Q, Monodromy([q0], L); opts...)
        @test nsolutions(full) == 4
        @test statistics(full).trace_collected && trace_residual(full) < 1.0e-10
        stopped = solve(
            Q, Monodromy([q0], L; target_solutions_count = 4); opts...,
        )
        @test nsolutions(stopped) == 4
        @test !statistics(stopped).trace_collected

        # The collected trace is read at the run's threshold, whatever the keywords.
        stored = trace_test(full; trace_tol = 1.0e-300, incomplete_tol = 1.0e-299)
        @test return_code(stored) == TraceTestCode.COMPLETE
        @test trace_tol(stored) == trace_tol(full)
        @test incomplete_tol(stored) == Inf
        @test trace_residual(stored) == trace_residual(full)
        @test statistics(stored).seed == statistics(full).seed
        # Without one, the witness-set test runs on the run's slice.
        fresh = trace_test(stopped; opts...)
        @test return_code(fresh) == TraceTestCode.COMPLETE
        @test trace_tol(fresh) == 1.0e-14
    end

    @testset "the in-run trace test does not depend on the scale of the coordinates" begin
        # A normaliser that overflowed, vanished, or is negative bounds nothing.
        @test isnan(trace_residual(ComplexF64[1 2 3], Inf))
        @test isnan(trace_residual(ComplexF64[1 2 3], 0.0))
        @test isnan(trace_residual(ComplexF64[1 2 3], -1.0))
        @test_throws ArgumentError trace_residual(ComplexF64[1 2], 1.0)
        @polyvar x y a
        F_nop = System([x^2 - 1]; variables = [x])
        F_p = System([x^2 - a]; variables = [x], parameters = [a])
        @test_throws ArgumentError trace_test(F_nop, [[1.0]], [1.0])
        @test_throws ArgumentError trace_test(F_p, [[1.0]], [1.0, 2.0])
        @test_throws ArgumentError trace_test(F_p, [[1.0, 2.0]], [1.0])
        @test_throws ArgumentError solve(F_p, Monodromy([[1.0]], [1.0, 2.0]); show_progress = false)
        @test_throws ArgumentError solve(F_p, Monodromy([[1.0, 2.0]], [1.0]); show_progress = false)
        @test_throws ArgumentError solve(
            F_p, Monodromy([[1.0]], rand_subspace(1; dim = 0, seed = 1)); show_progress = false,
        )
        # Antipodal fiber points in 2D and projective parameter monodromy trace_test.
        F_anti = System([x^2 - a, y - x]; variables = [x, y], parameters = [a])
        @test return_code(
            trace_test(
                F_anti, [[1.0, 1.0], [-1.0, -1.0]], [1.0];
                executor = SerialExecutor(), seed = UInt32(5), show_progress = false,
            ),
        ) == TraceTestCode.COMPLETE
        F_proj = System([a * x^2 - y^2]; variables = [x, y], parameters = [a])
        M_proj = solve(
            F_proj, Monodromy(; max_loops_no_progress = 3);
            executor = SerialExecutor(), seed = UInt32(6), show_progress = false,
        )
        @test nsolutions(M_proj) == 2
        @test return_code(
            trace_test(M_proj; executor = SerialExecutor(), seed = UInt32(7), show_progress = false),
        ) == TraceTestCode.COMPLETE
        M_empty = solve(
            F_p, Monodromy([[10.0]], [1.0]);
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test return_code(M_empty) == MonodromyCode.INVALID_STARTVALUE
        @test_throws ArgumentError trace_test(M_empty)
        for r in (1.0, 1.0e5)
            F = System([x^2 + y^2 - r^2]; variables = [x, y])
            q0 = ComplexF64[r, 0]
            L = rand_subspace(Random.MersenneTwister(7), 2; dim = 1, through = q0)
            M = solve(
                F, Monodromy([q0], L);
                executor = SerialExecutor(), seed = UInt32(4), show_progress = false,
            )
            @test return_code(M) != MonodromyCode.SUCCESS || nsolutions(M) == 2
        end
    end

    @testset "slice traces pass on each component and on no single point" begin
        @polyvar x y
        f = (x^2 + y^2 - 1) * (x^2 + y^2 - 1.21)
        F = System([f]; variables = [x, y])
        L = AffineSubspace(ComplexF64[1.1 1], ComplexF64[1.1])
        P = solutions(solve(System([f, 1.1x + y - 1.1]; variables = [x, y]); seed = UInt32(1), show_progress = false))
        @test length(P) == 4
        run = HomotopyContinuationCore.RunSettings(; seed = UInt32(1), show_progress = false)
        T = MonodromyHomotopy.slice_traces(F, L, P, HomotopyContinuationCore.AffineChart(), Random.MersenneTwister(1), run)
        residual(S) = trace_residual(sum(T.traces[S]), sum(T.norms[S]))
        circle = [i for i in eachindex(P) if abs(P[i][1]^2 + P[i][2]^2 - 1) < 1.0e-8]
        @test length(circle) == 2
        @test residual(circle) < 1.0e-12
        @test residual(setdiff(eachindex(P), circle)) < 1.0e-12
        @test all(i -> residual([i]) > 1.0e-6, eachindex(P))
        @test all(isfinite, T.errors)
        @test_throws ArgumentError MonodromyHomotopy.slice_traces(
            F, L, P, HomotopyContinuationCore.AffineChart(), Random.MersenneTwister(1), run; step_scale = 0.0,
        )
    end

    @testset "pencil points lie on parallel translates in the order of the points" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
        P = [ComplexF64[2, -1], ComplexF64[-1, 2]]
        run = HomotopyContinuationCore.RunSettings(; seed = UInt32(1), show_progress = false)
        pencil(steps; direction = ComplexF64[1im]) = MonodromyHomotopy.pencil_points(
            F, L, P, HomotopyContinuationCore.AffineChart(), direction, steps, Random.MersenneTwister(1), run,
        )
        T = pencil([0.0, 1.0, -1.0, 2.0])
        @test [t.step for t in T] == [0.0, 1.0, -1.0, 2.0]
        @test T[1].points == P
        # Every point of a translate has the same offset `x + y - 1`, linear in the step.
        offset(t) = [p[1] + p[2] - 1 for p in t.points]
        @test all(t -> abs(offset(t)[1] - offset(t)[2]) < 1.0e-12, T)
        @test abs(offset(T[2])[1]) > 0.1
        @test isapprox(offset(T[3])[1], -offset(T[2])[1]; atol = 1.0e-12)
        @test isapprox(offset(T[4])[1], 2 * offset(T[2])[1]; atol = 1.0e-12)
        @test all(t -> all(p -> abs(p[1]^2 + p[2]^2 - 5) < 1.0e-10, t.points), T)
        # Points that stay apart keep their order: each moves continuously from its start.
        @test all(i -> LA.norm(T[2].points[i] - P[i]) < LA.norm(T[2].points[i] - P[3 - i]), 1:2)
        # The sum of a complete fiber moves affinely along the pencil.
        sums = [sum(t.points) for t in T]
        @test LA.norm(sums[3] - 2 * sums[1] + sums[2]) < 1.0e-10
        @test all(t -> all(e -> 0 <= e < 1.0e-8, t.errors), T)
        @test_throws ArgumentError pencil([Inf])
        @test_throws ArgumentError pencil([1.0]; direction = ComplexF64[1, 1])
    end

end
