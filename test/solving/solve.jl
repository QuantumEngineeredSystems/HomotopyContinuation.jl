using Test
using HomotopyContinuation
using HomotopyContinuation: FixedParameterSystem, accepted_steps, fix_parameters, npaths,
    path_number, rejected_steps, total_degree_start_solutions
using DynamicPolynomials: @polyvar
using CommonSolve: CommonSolve

include("../helpers/solution_sets.jl")

@testset "Solve" begin
    @testset "TotalDegree: basic solver semantics" begin
        @polyvar x y

        linear = solve(System([x - 2, y - 3]), TotalDegree(); show_progress = false)
        @test nsolutions(linear) == 1
        @test solutions(linear)[1] ≈ [2.0, 3.0] atol = 1.0e-8

        complete = solve(System([x^2 - 1, y^2 - 4]), TotalDegree(); show_progress = false)
        @test nsolutions(complete) == 4
        @test length(real_solutions(complete)) == 4
        for sol in real_solutions(complete)
            @test abs(sol[1]^2 - 1) < 1.0e-6
            @test abs(sol[2]^2 - 4) < 1.0e-6
        end

        complex_only =
            solve(System([x^2 + 1, y - 1]), TotalDegree(); show_progress = false)
        @test nsolutions(complex_only; only_real = true) == 0
        @test nsolutions(complex_only) == 2
    end

    @testset "every solution query excludes singular solutions by default" begin
        @polyvar x
        r = solve(System([(x - 10)^2 * (x - 1)]); seed = UInt32(1), show_progress = false)
        @test solution.(results(r)) ≈ [[1.0]]
        @test solutions(r) ≈ [[1.0]]
        @test nsolutions(r) == 1
        @test real_solutions(r) ≈ [[1.0]]
        @test nsolutions(r; singularity = Singularity.ANY) == 2
        @test length(results(r; singularity = Singularity.SINGULAR)) == 1
        @test real_solutions(r; singularity = Singularity.SINGULAR)[1] ≈ [10.0] atol = 1.0e-6
    end

    @testset "TotalDegree: nonlinear residuals and reproducibility" begin
        @polyvar x y
        F = System([x^2 + y - 1, x * y - 0.5])

        result = solve(F, TotalDegree(); seed = UInt32(42), show_progress = false)
        # y = 1 - x² reduces the system to x³ - x + 1/2 = 0: three finite
        # roots, and the fourth total-degree path diverges.
        @test nsolutions(result) == 3
        @test statistics(result).at_infinity == 1
        @test count(r -> return_code(r) == PathCode.SUCCESS, path_results(result)) == 3
        @test count(r -> return_code(r) == PathCode.AT_INFINITY, path_results(result)) == 1
        for sol in solutions(result)
            @test abs(sol[1]^2 + sol[2] - 1) < 1.0e-6
            @test abs(sol[1] * sol[2] - 0.5) < 1.0e-6
        end

        repeated = solve(F, TotalDegree(); seed = UInt32(42), show_progress = false)
        @test nsolutions(repeated) == 3
        @test same_solution_set(solutions(result), solutions(repeated); atol = 1.0e-10)
    end

    @testset "TotalDegree: Katsura-3" begin
        @polyvar x0 x1 x2 x3
        F = System(
            [
                x0 + 2x1 + 2x2 + 2x3 - 1,
                x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - x0,
                2x0 * x1 + 2x1 * x2 + 2x2 * x3 - x1,
                x1^2 + 2x0 * x2 + 2x1 * x3 - x2,
            ],
        )
        result = solve(F, TotalDegree(); show_progress = false)
        # Katsura-3 has 2³ = 8 isolated nonsingular roots, the Bezout number.
        @test nsolutions(result) == 8
        @test nsolutions(result) == 8
        for sol in solutions(result)
            residual = maximum(
                abs.(
                    [
                        sol[1] + 2sol[2] + 2sol[3] + 2sol[4] - 1,
                        sol[1]^2 + 2sol[2]^2 + 2sol[3]^2 + 2sol[4]^2 - sol[1],
                        2sol[1] * sol[2] + 2sol[2] * sol[3] + 2sol[3] * sol[4] - sol[2],
                        sol[2]^2 + 2sol[1] * sol[3] + 2sol[2] * sol[4] - sol[3],
                    ],
                ),
            )
            @test residual < 1.0e-6
        end
    end

    @testset "CommonSolve interface" begin
        @polyvar x y a

        td_cache = CommonSolve.init(System([x^2 - 1, y - 2]), TotalDegree())
        @test nsolutions(CommonSolve.solve!(td_cache)) == 2

        poly_cache = CommonSolve.init(System([x^2 - 1, y^2 - 4]), Polyhedral())
        @test nsolutions(CommonSolve.solve!(poly_cache)) == 4

        F = System([x^2 - a, y - 1]; parameters = [a])
        starts = solutions(solve(System([x^2 - 1, y - 1]), TotalDegree(); show_progress = false))
        parameter_cache = CommonSolve.init(F, Continuation(starts, [1.0] => [4.0]))
        @test nsolutions(CommonSolve.solve!(parameter_cache)) == 2
    end

    @testset "Result display" begin
        @polyvar x y
        result = solve(System([x - 1, y - 2]), TotalDegree(); show_progress = false)
        buf = IOBuffer()
        show(buf, result)
        text = String(take!(buf))
        @test contains(text, "tracked paths")
        @test contains(text, "solutions")
    end

    @testset "Tracker options are honored through the public solver" begin
        @polyvar x y
        result = solve(
            System([x^2 - 1, y^2 - 1]),
            TotalDegree(; tracker_options = TrackerOptions(; max_steps = 100)); show_progress = false,
        )
        @test nsolutions(result) == 4
    end

    @testset "Polyhedral: sparse and dense path geometry" begin
        @polyvar x y
        sparse = System([x^2 + y - 1, x * y - 2])
        result = solve(sparse, Polyhedral(); show_progress = false)
        # y = 1 - x² reduces the system to x³ - x + 2 = 0.
        @test mixed_volume(sparse) == 3
        @test nsolutions(result) == 3
        for sol in solutions(result)
            @test abs(sol[1]^2 + sol[2] - 1) < 1.0e-6
            @test abs(sol[1] * sol[2] - 2) < 1.0e-6
        end

        td = solve(sparse, TotalDegree(); show_progress = false)
        @test nsolutions(td) == 3
        @test same_solution_set(solutions(td), solutions(result))

        dense = System(
            [
                x^2 + x * y + y^2 + x + y + 1,
                x^2 + 2 * x * y - y^2 + x - y + 2,
            ],
        )
        @test mixed_volume(dense) == 4
        @test npaths(dense, TotalDegree()) == 4
    end

    @testset "Polyhedral: torus support" begin
        @polyvar x₁ x₂ s
        F = System(
            [
                x₁^3 * s^15 + x₁ * x₂ * s + x₂^3 + s^12,
                x₁^2 * s^9 + x₁ * x₂^2 + x₂ * s^3,
                x₁^2 * x₂ * s^5 + x₁ * s^8 + x₂^2,
            ],
        )
        all_alg = Polyhedral()
        torus_alg =
            Polyhedral(; only_torus = true)

        @test npaths(F, all_alg; seed = UInt32(1)) == 92
        @test npaths(F, torus_alg; seed = UInt32(1)) == 54
        @test mixed_volume(F) == 54

        all_result = solve(F, all_alg; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        torus_result = solve(F, torus_alg; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        @test nsolutions(torus_result) <= nsolutions(all_result)
        @test all(sol -> all(!iszero, sol), solutions(torus_result))
        for sol in solutions(torus_result)
            @test any(
                candidate -> maximum(abs.(sol .- candidate)) < 1.0e-8,
                solutions(all_result),
            )
        end
    end

    @testset "Polyhedral and TotalDegree agree on complete root sets" begin
        @polyvar x y
        for F in (
                System([x^2 - 1, y^2 - 4]),
                System([x^2 + y^2 - 1, x * y - 0.25]),
            )
            td = solve(F, TotalDegree(); seed = UInt32(1), show_progress = false)
            ph = solve(F, Polyhedral(); seed = UInt32(1), show_progress = false)
            @test nsolutions(td) == nsolutions(ph) == 4
            @test same_solution_set(solutions(td), solutions(ph))
        end
    end

    projective_normalize(sols) = [s ./ s[argmax(abs.(s))] for s in sols]
    same_point_set(a, b) =
        same_solution_set(projective_normalize(a), projective_normalize(b); atol = 1.0e-7)

    @testset "projective solve: chart-independent roots" begin
        @polyvar x y z
        F = System(
            [
                2.3 * x^2 + 1.2 * y^2 + 3x * z - 2y * z + 3 * z^2,
                2.3 * x^2 + 1.2 * y^2 + 5x * z + 2y * z - 5 * z^2,
            ],
        )
        run(alg, seed, exec = SerialExecutor()) = solve(F, alg; executor = exec, seed)

        reference = run(TotalDegree(), 0x1234)
        for result in (reference, run(Polyhedral(), 0x1234))
            @test npaths(result) == 4
            @test count(is_success, path_results(result)) == 4
            @test nsolutions(result) == 4
            for v in projective_normalize(solutions(result))
                @test abs(
                    2.3v[1]^2 + 1.2v[2]^2 + 3v[1] * v[3] - 2v[2] * v[3] +
                        3v[3]^2,
                ) < 1.0e-8
                @test abs(
                    2.3v[1]^2 + 1.2v[2]^2 + 5v[1] * v[3] + 2v[2] * v[3] -
                        5v[3]^2,
                ) < 1.0e-8
            end
        end

        @test count(
            s -> abs(s[3]) < 1.0e-8 * maximum(abs.(s)),
            solutions(reference),
        ) == 2

        for (alg, seed, exec) in (
                (TotalDegree(), 99, SerialExecutor()),
                (Polyhedral(), 99, SerialExecutor()),
                (TotalDegree(), 0x1234, ThreadedExecutor()),
            )
            @test same_point_set(solutions(run(alg, seed, exec)), solutions(reference))
        end
    end

    @testset "projective solve: overdetermined after charting" begin
        @polyvar x y z
        F = System(
            [
                (x^2 + y^2 + x * y - 3 * z^2) * (x + 3z),
                (x^2 + y^2 + x * y - 3 * z^2) * (y - x + 2z),
                2x + 5y - 3z,
            ],
        )
        for alg in (TotalDegree(), Polyhedral())
            result = solve(
                F, alg; executor = SerialExecutor(), seed = 0x1234, show_progress = false,
            )
            @test npaths(result) == 9
            @test count(is_success, path_results(result)) == 2
            @test nsolutions(result) == 2
            @test statistics(result).excess_solution == 3
        end

        G = System(
            [
                (x^2 + y^2 + x * y - 3 * z^2) * (x + 3z),
                2x + 5y - 3z,
                (x^2 + y^2 + x * y - 3 * z^2) * (y^2 - x * z + 2 * z^2),
            ],
        )
        result = solve(
            G,
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false,
        )
        @test npaths(result) == 12
        @test count(is_success, path_results(result)) == 2
    end

    @testset "projective solve: composition and fixed parameters" begin
        @polyvar u v w a
        run(F) = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(5), show_progress = false)
        L = System([2u - v + w, u + 3w, v - w]; variables = [u, v, w])

        composition =
            System([u * v - w^2, u^2 + v * w]; variables = [u, v, w]) ∘ L
        composition_result = run(composition)
        @test npaths(composition_result) == 4
        @test nsolutions(composition_result) == 4
        @test same_point_set(
            solutions(composition_result),
            solutions(run(System(composition))),
        )

        parametric = System(
            [u * v - a * w^2, u^2 + v * w];
            variables = [u, v, w],
            parameters = [a],
        ) ∘ L
        fixed = fix_parameters(parametric, [2.0])
        @test fixed isa FixedParameterSystem
        fixed_result = run(fixed)
        @test nsolutions(fixed_result) == 4
        @test same_point_set(
            solutions(fixed_result),
            solutions(run(fix_parameters(System(parametric), [2.0]))),
        )
    end

    @testset "parameter continuation" begin
        @polyvar x y a b
        F = System([x^2 + a * y - 1, x * y - b]; parameters = [a, b])
        starts = solutions(
            solve(
                System([x^2 + y - 1, x * y - 0.5]),
                TotalDegree(); show_progress = false,
            ),
        )
        result = solve(
            F, Continuation(starts, [1.0, 0.5] => [2.0, 1.0]); show_progress = false,
        )
        # Both fibers reduce to a cubic in x: x³ - x + 1/2 and x³ - x + 2.
        @test length(starts) == 3
        @test nsolutions(result) == 3
        for sol in solutions(result)
            @test abs(sol[1]^2 + 2.0 * sol[2] - 1) < 1.0e-6
            @test abs(sol[1] * sol[2] - 1.0) < 1.0e-6
        end
    end

    @testset "parameter continuation preserves all four real branches" begin
        @polyvar x y a
        F = System([x^2 - a, y^2 - a]; parameters = [a])
        starts = solutions(
            solve(System([x^2 - 1, y^2 - 1]), TotalDegree(); show_progress = false),
        )
        result = solve(
            F, Continuation(starts, [1.0] => [4.0]); show_progress = false,
        )
        @test nsolutions(result) == 4
        @test length(real_solutions(result)) == 4
        for sol in real_solutions(result)
            @test abs(sol[1]^2 - 4) < 1.0e-6
            @test abs(sol[2]^2 - 4) < 1.0e-6
        end
    end

    @testset "start-system routes reject parametric systems without values" begin
        @polyvar x y a
        F = System([x^2 + y^2 - a, x * y - 1]; variables = [x, y], parameters = [a])
        for alg in (TotalDegree(), Polyhedral())
            @test_throws ArgumentError solve(
                F, alg; executor = SerialExecutor(), show_progress = false,
            )
            @test_throws ArgumentError CommonSolve.init(
                F, alg; executor = SerialExecutor(), show_progress = false,
            )
        end
        @test_throws ArgumentError solve(
            slice(F, rand_subspace(2; codim = 1)),
            TotalDegree(); executor = SerialExecutor(), show_progress = false,
        )

        nonparametric = System([x^2 + y^2 - 5, x * y - 1]; variables = [x, y])
        @test nsolutions(
            solve(nonparametric, TotalDegree(); executor = SerialExecutor(), show_progress = false),
        ) == 4
    end

    @testset "executor validation and parity" begin
        @test_throws ArgumentError ThreadedExecutor(; ntasks = Threads.nthreads() + 1)
        @test_throws ArgumentError ThreadedExecutor(; ntasks = 0)
        @test_throws ArgumentError ThreadedExecutor(; ntasks = -1)

        @polyvar x y
        F = System([x^2 + y - 1, x * y - 0.5])
        for alg in (TotalDegree(), Polyhedral())
            serial = solve(
                F, alg; executor = SerialExecutor(), seed = 99, show_progress = false,
            )
            threaded = solve(
                F, alg; executor = ThreadedExecutor(), seed = 99, show_progress = false,
            )

            @test nsolutions(serial) == nsolutions(threaded) == 3
            @test nsolutions(serial; only_real = true) == nsolutions(threaded; only_real = true)
            @test npaths(serial) == npaths(threaded)
            @test nsolutions(serial; singularity = Singularity.SINGULAR) == nsolutions(threaded; singularity = Singularity.SINGULAR)
            @test nsolutions(serial) == nsolutions(threaded) == 3
            # Three finite roots; every further path (one for TotalDegree,
            # none for Polyhedral) diverges.
            @test statistics(serial).at_infinity == statistics(threaded).at_infinity == npaths(serial) - 3
            @test count(is_success, path_results(serial)) ==
                count(is_success, path_results(threaded))
            @test same_solution_set(solutions(serial), solutions(threaded); atol = 1.0e-6)
        end
    end

    @testset "parameter continuation: SerialExecutor and ThreadedExecutor parity" begin
        @polyvar x y a
        F = System([x^2 - a, y^2 - a]; parameters = [a])
        starts = solutions(
            solve(System([x^2 - 1, y^2 - 1]), TotalDegree(); show_progress = false),
        )

        serial = solve(
            F, Continuation(starts, [1.0] => [4.0]); executor = SerialExecutor(), show_progress = false,
        )
        threaded = solve(
            F, Continuation(starts, [1.0] => [4.0]); executor = ThreadedExecutor(), show_progress = false,
        )
        @test nsolutions(serial) == nsolutions(threaded) == 4
        @test same_solution_set(solutions(serial), solutions(threaded))
    end

    @testset "SerialExecutor and ThreadedExecutor preserve cluster structure" begin
        @polyvar x0 x1 x2 x3
        F = System(
            [
                x0 + 2x1 + 2x2 + 2x3 - 1,
                x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - x0,
                2x0 * x1 + 2x1 * x2 + 2x2 * x3 - x1,
                x1^2 + 2x0 * x2 + 2x1 * x3 - x2,
            ],
        )
        serial = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(7), show_progress = false)
        threaded =
            solve(F, TotalDegree(); executor = ThreadedExecutor(), seed = UInt32(7), show_progress = false)

        @test nsolutions(serial) == nsolutions(threaded)
        @test npaths(serial) == npaths(threaded)
        @test sort(length.(clusters(serial))) == sort(length.(clusters(threaded)))
    end

    @testset "npaths agrees with executed path count" begin
        @polyvar x y z
        @test npaths(System([x^2 + y^2 - 4, x * y - 1])) == 4
        @test npaths(
            System([2y + 3 * y^2 - x * y^3, x + 4 * x^2 - 2 * x^3 * y]),
        ) == 16

        for F in (
                System([x^2 + y^2 - 4, x * y - 1]),
                System([x^2 + y^2 - z^2, x * y - z^2]),
                System([(x^2 - 4) * (x * y - 2), x * y - 2, x^2 - 4]),
                System([x^2 - y, x + y - 1]) ∘ System([x + y, x - y]),
            )
            alg = TotalDegree()
            @test npaths(F, alg; seed = UInt32(11)) == npaths(solve(F, alg; executor = SerialExecutor(), seed = UInt32(11), show_progress = false))
        end
        # 2^32 * 2^32 wraps to 0 in `Int`.
        @test_throws r"overflows" total_degree_start_solutions([2^32, 2^32])
    end

    @testset "early_stop_callback preserves executed-path accounting" begin
        @polyvar x y
        F = System([x^3 + y^2 - 3, x * y^2 - 2])

        for exec in (SerialExecutor(), ThreadedExecutor(; ntasks = 1))
            full = solve(F, TotalDegree(); executor = exec, seed = UInt32(5), show_progress = false)
            @test npaths(full) == 9

            hits = Threads.Atomic{Int}(0)
            stopped = solve(
                F,
                TotalDegree(;
                    early_stop_callback = function (pr)
                        Threads.atomic_add!(hits, 1)
                        return true
                    end
                ); executor = exec, seed = UInt32(5), show_progress = false,
            )
            @test hits[] >= 1
            @test 0 < npaths(stopped) < 9
            @test statistics(stopped).failed == 0
            @test length(path_results(stopped)) == npaths(stopped)

            never = solve(
                F,
                TotalDegree(; early_stop_callback = _ -> false); executor = exec, seed = UInt32(5), show_progress = false,
            )
            @test npaths(never) == 9
            @test nsolutions(never) == nsolutions(full)
        end

        if Threads.nthreads() > 1
            stopped = solve(
                F,
                TotalDegree(; early_stop_callback = _ -> true); executor = ThreadedExecutor(; ntasks = min(4, Threads.nthreads())), seed = UInt32(5), show_progress = false,
            )
            prs = path_results(stopped)
            @test issorted(path_number.(prs))
            @test allunique(path_number.(prs))
            for (k, pr) in enumerate(prs)
                is_success(pr) || continue
                @test multiplicity(stopped, path_number(pr)) == multiplicity(pr)
                @test k in reduce(vcat, clusters(stopped))
            end
        end
    end

    @testset "early stop returns the same prefix on every executor" begin
        @polyvar x y
        F = System([x^3 + y^2 - 3, x * y^2 - 2])

        for stop in (_ -> true, pr -> real(solution(pr)[1]) < 0)
            alg = TotalDegree(; early_stop_callback = stop)
            serial = path_results(solve(F, alg; executor = SerialExecutor(), seed = UInt32(5), show_progress = false))
            @test path_number.(serial) == 1:length(serial)
            @test is_success(last(serial)) && stop(last(serial))
            @test count(pr -> is_success(pr) && stop(pr), serial) == 1

            for exec in (ThreadedExecutor(; ntasks = 1), ThreadedExecutor())
                prs = path_results(solve(F, alg; executor = exec, seed = UInt32(5), show_progress = false))
                @test path_number.(prs) == path_number.(serial)
                @test isequal(solution.(prs), solution.(serial))
            end
        end

        # A callback that throws on a path above the stop position is never
        # reached by the inline loop, so no executor may surface it.
        first_stop = Ref(0)
        for pr in path_results(solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(5), show_progress = false))
            is_success(pr) && first_stop[] == 0 && (first_stop[] = path_number(pr))
        end
        throwing = pr -> path_number(pr) == first_stop[] ||
            (path_number(pr) > first_stop[] && error("called above the stop"))
        alg = TotalDegree(; early_stop_callback = throwing)
        for exec in (SerialExecutor(), ThreadedExecutor(; ntasks = 1), ThreadedExecutor()), _ in 1:20
            @test length(path_results(solve(F, alg; executor = exec, seed = UInt32(5), show_progress = false))) == first_stop[]
        end
        # One below the stop position is surfaced by all of them.
        failing = pr -> error("called at $(path_number(pr))")
        alg = TotalDegree(; early_stop_callback = failing)
        for exec in (SerialExecutor(), ThreadedExecutor(; ntasks = 1), ThreadedExecutor())
            @test_throws Exception solve(F, alg; executor = exec, seed = UInt32(5), show_progress = false)
        end
    end

    @testset "every route takes every kind of system input" begin
        @polyvar x y a
        id = System([x, y])
        alg = TotalDegree()

        F = System([x^2 + y^2 - 5, x * y - 2])
        for input in (
                F, F ∘ id,
                FixedParameterSystem(System([x^2 + y^2 - a, x * y - 2]; parameters = [a]), [5.0]),
            )
            @test npaths(input, Polyhedral()) == npaths(F, Polyhedral())
            @test nsolutions(solve(input, Polyhedral(); executor = SerialExecutor(), show_progress = false)) == 4
        end

        circle = System([x^2 + y^2 - 5])
        L = AffineSubspace(ComplexF64[1 -1], ComplexF64[0])
        P = FixedParameterSystem(System([x^2 + y^2 - a]; parameters = [a]), [5.0])
        for input in (circle, circle ∘ id, P)
            @test nsolutions(solve(slice(input, L), alg; executor = SerialExecutor(), seed = UInt32(3), show_progress = false)) == 2
            @test length(CommonSolve.init(slice(input, L), alg; seed = UInt32(3), show_progress = false)) == 2
        end
        @test_throws ArgumentError solve(
            P, Continuation([ComplexF64[1, 2]], [5.0] => [4.0]); executor = SerialExecutor(), show_progress = false,
        )
    end

    @testset "TotalDegree scales start equations to target coefficient magnitudes" begin
        @polyvar x0 x1 x2 x3
        eqs = [
            x0 + 2 * x1 + 2 * x2 + 2 * x3 - 1,
            x0^2 + 2 * x1^2 + 2 * x2^2 + 2 * x3^2 - x0,
            2 * x0 * x1 + 2 * x1 * x2 + 2 * x2 * x3 - x1,
            x1^2 + 2 * x0 * x2 + 2 * x1 * x3 - x2,
        ]
        vars = [x0, x1, x2, x3]
        r0 = solve(
            System(eqs; variables = vars), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false,
        )
        ru = solve(
            System(1.0e4 .* eqs; variables = vars), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false,
        )
        rm = solve(
            System([1.0e5, 1.0e-4, 1.0e3, 1.0e-2] .* eqs; variables = vars), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false,
        )
        @test nsolutions(r0) == nsolutions(ru) == nsolutions(rm) == 8
        total_steps(p) = accepted_steps(p) + rejected_steps(p)
        base_steps = sum(total_steps, path_results(r0))
        @test abs(sum(total_steps, path_results(ru)) - base_steps) <= 4
        @test abs(sum(total_steps, path_results(rm)) - base_steps) <= 4
    end
end
