using Test
using HomotopyContinuation
using HomotopyContinuation: accepted_steps, extrinsic, is_failed, last_path_point, npaths,
    rejected_steps, valuation, winding_number
using DynamicPolynomials: @polyvar
using LinearAlgebra: cond, norm
using Random: MersenneTwister

include("../helpers/test_systems.jl")

@testset "Endgame behavior" begin
    @testset "multiple roots expose multiplicity and winding" begin
        @polyvar x

        quadratic = solve(
            System([(x - 10)^2]),
            TotalDegree(); seed = UInt32(0xabcd), show_progress = false,
        )
        @test nsolutions(quadratic; singularity = Singularity.ANY) == 1
        @test nsolutions(quadratic; singularity = Singularity.SINGULAR) == 1
        @test multiplicity(only(results(quadratic; singularity = Singularity.SINGULAR))) == 2
        @test any(path -> winding_number(path) == 2, path_results(quadratic))

        sextic = solve(
            System([(x - 10)^6]),
            TotalDegree(); seed = UInt32(0x6006), show_progress = false,
        )
        @test count(path -> winding_number(path) == 6, path_results(sextic)) >= 4
    end

    @testset "the winding number of a triple root is 3" begin
        @polyvar x
        result = solve(
            System([(x - 10)^3 * (x - 1)]),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )
        paths = path_results(result)
        @test all(is_success, paths)
        triple = filter(path -> abs(solution(path)[1] - 10) < 1.0e-4, paths)
        simple = filter(path -> abs(solution(path)[1] - 1) < 1.0e-8, paths)
        @test length(triple) == 3
        @test length(simple) == 1
        @test all(path -> winding_number(path) == 3, triple)
        @test multiplicity(only(results(result; singularity = Singularity.SINGULAR))) == 3
        @test is_success(only(simple)) && !is_singular(only(simple))
    end

    @testset "a coordinate that stays constant does not block a double root" begin
        @polyvar x y
        # y - 1 is also the total-degree start equation, so y is exactly 1 on
        # every path and its derivatives vanish identically.
        for c in (2, 3, -1.5), seed in UInt32.(1:3)
            for F in (System([(x - c)^2, y - 1]), System([(x - c)^2 + (y - 1), y - 1]))
                result = solve(F, TotalDegree(); executor = SerialExecutor(), seed = seed, show_progress = false)
                @test count(is_success, path_results(result)) == 2
                @test all(p -> winding_number(p) == 2, path_results(result))
                @test nsolutions(result; singularity = Singularity.SINGULAR) == 1
                @test solution(only(results(result; singularity = Singularity.SINGULAR))) ≈ [c, 1] atol = 1.0e-6
            end
        end
    end

    @testset "double roots are not mistaken for spurious endpoints" begin
        @polyvar u
        # At a double root both H and its Jacobian are pure rounding noise, so a
        # residual measured against the Jacobian row size is noise over noise.
        for c in (1.5, 3, -1.5, 10, 2 + 1im), seed in UInt32.(1:10)
            result = solve(System([(u - c)^2]), TotalDegree(); seed = seed, show_progress = false)
            @test count(is_success, path_results(result)) == 2
            @test statistics(result).at_infinity == 0
            @test nsolutions(result; singularity = Singularity.SINGULAR) == 1
        end
    end

    @testset "an invalid singular start never enters the endgame" begin
        @polyvar x y
        G = System([x^2 - 1, y^2 - 1])
        F = System([x^2 - 4, y^2 - 9])
        # At (2, 0) the row 2y of G's Jacobian vanishes and G does not vanish.
        result = solve(
            F, Continuation([ComplexF64[2, 0]], G); executor = SerialExecutor(), seed = UInt32(0x52), show_progress = false,
        )
        path = only(path_results(result))

        @test is_failed(path)
        @test !is_success(path)
        @test return_code(path) == PathCode.TERMINATED_INVALID_START_SINGULAR_JACOBIAN
        @test !is_singular(path) && !is_at_infinity(path)
        @test accepted_steps(path) + rejected_steps(path) == 0
        @test last_path_point(path) == (ComplexF64[2, 0], 1.0)
        @test statistics(result).failed == 1
        @test nsolutions(result) == 0
        @test nsolutions(result; singularity = Singularity.SINGULAR) == 0
        @test statistics(result).at_infinity == 0
    end

    @testset "paths at infinity are distinguished from finite solutions" begin
        @polyvar x y
        result = solve(
            System(
                [
                    2.3x^2 + 1.2y^2 + 3x - 2y + 3,
                    2.3x^2 + 1.2y^2 + 5x + 2y - 5,
                ],
            ),
            TotalDegree(); seed = UInt32(0x1f1f), show_progress = false,
        )
        @test count(is_success, path_results(result)) == 2
        @test statistics(result).at_infinity == 2
        @test statistics(result).failed == 0
    end

    @testset "max_coord_growth bounds the growth demanded of a diverging coordinate" begin
        # z = p⁻³ has valuation -3, so the at-infinity test asks for growth
        # 256³ ≈ 1.7e7 capped at max_coord_growth.
        @var z p
        F = System([z * p^3 - 1]; variables = [z], parameters = [p])
        diverge(max_coord_growth) = only(
            path_results(
                solve(
                    F, Continuation([ComplexF64[1]], ComplexF64[1] => ComplexF64[0]; endgame_options = EndgameOptions(; max_coord_growth)); executor = SerialExecutor(), seed = UInt32(0x56), show_progress = false,
                ),
            ),
        )
        capped = diverge(100.0)
        uncapped = diverge(1.0e8)
        @test is_at_infinity(capped)
        @test is_at_infinity(uncapped)
        @test valuation(uncapped)[1] ≈ -3 atol = 1.0e-3
        @test accepted_steps(uncapped) + rejected_steps(uncapped) >
            accepted_steps(capped) + rejected_steps(capped)
        @test abs(only(solution(uncapped))) > 100 * abs(only(solution(capped)))
    end

    @testset "max_coord_growth below the floor of 20 still lowers the demand" begin
        # z = p^(-1/4) grows by 256^(1/4) = 4 while p shrinks by 256, under the
        # floor of 20, so max_coord_growth alone sets the demand once it is below 20.
        # min_cond_growth = 0 leaves the coordinate growth as the binding test.
        @var z p
        F = System([z^4 * p - 1]; variables = [z], parameters = [p])
        diverge(max_coord_growth) = only(
            path_results(
                solve(
                    F, Continuation(
                        [ComplexF64[1]], ComplexF64[1] => ComplexF64[0]; endgame_options = EndgameOptions(;
                            max_coord_growth, min_cond_growth = 0.0,
                        )
                    ); executor = SerialExecutor(), seed = UInt32(0x56), show_progress = false,
                ),
            ),
        )
        paths = diverge.([2.0, 5.0, 10.0, 20.0])
        @test all(is_at_infinity, paths)
        norms = [abs(only(solution(path))) for path in paths]
        @test issorted(norms) && allunique(norms)
        total_steps(p) = accepted_steps(p) + rejected_steps(p)
        @test issorted(total_steps.(paths))
    end

    @testset "winding-number family remains trackable" begin
        for d in 2:2:6
            @testset "d=$d" begin
                @polyvar x y
                a = [0.257, -0.139, -1.73, -0.199, 1.79, -1.32]
                f1 = (a[1] * x^d + a[2] * y) * (a[3] * x + a[4] * y) + 1
                f2 = (a[1] * x^d + a[2] * y) * (a[5] * x + a[6] * y) + 1
                result = solve(
                    System([f1, f2]),
                    TotalDegree(); seed = UInt32(0x1000 + d), show_progress = false,
                )
                @test count(is_success, path_results(result)) == d + 1
            end
        end
    end

    @testset "Hyperbolic 6,6 singular roots" begin
        @polyvar x z
        y = 1
        F = System(
            [
                0.75x^4 + 1.5x^2 * y^2 - 2.5x^2 * z^2 + 0.75y^4 -
                    2.5y^2 * z^2 + 0.75z^4,
                10x^2 * z + 10y^2 * z - 6z^3,
            ],
        )
        result = solve(F, TotalDegree(); seed = UInt32(1), show_progress = false)

        @test count(is_success, path_results(result)) == 12
        @test count(path -> winding_number(path) == 3, path_results(result)) == 12
        @test nsolutions(result; singularity = Singularity.ANY) == 2
        @test nsolutions(result; singularity = Singularity.SINGULAR) == 2
        @test all(path -> multiplicity(path) == 6, results(result; singularity = Singularity.SINGULAR))
    end

    @testset "singular and nonsingular roots are partitioned correctly" begin
        @polyvar x y
        z = 1
        F = System(
            [
                x^2 + 2y^2 + 2im * y * z,
                (18 + 3im) * x * y + 7im * y^2 - (3 - 18im) * x * z -
                    14y * z - 7im * z^2,
            ],
        )
        result = solve(
            F,
            TotalDegree(); seed = UInt32(12345), show_progress = false,
        )
        @test nsolutions(result; singularity = Singularity.ANY) == 2
        @test nsolutions(result; singularity = Singularity.SINGULAR) == 1
        @test nsolutions(result) == 1
    end

    # The plane meets the surface `p = 0` in a curve, so the endpoints there are not
    # isolated, yet rounding leaves their condition numbers below `1/eps`.
    @testset "endpoints on a positive-dimensional solution set are singular" begin
        @polyvar x y z
        p = (x * y - x^2) + 1 - z
        q = x^4 + x^2 - y - 1
        F = System(
            [p * q * (x - 3) * (x - 5), p * q * (y - 3) * (y - 5), p * (z - 3) * (z - 5)],
        )
        for seed in UInt32(0x5eed) .+ UInt32.(0:7)
            L = rand_subspace(MersenneTwister(seed), 3; codim = 1)
            result = solve(slice(F, L), TotalDegree(); seed = seed, show_progress = false)
            @test nsolutions(result) == 8
        end
    end

    # Both paths stay smooth to the double root, so the endpoints lie within rounding of
    # it and their double-precision condition numbers sit near `1/eps`. In the second
    # case the regular equation in `y` hides the degenerate residual in `x`.
    @testset "a double root reached by two smooth paths is singular" begin
        @var x y p
        F = System([(x - 1)^2 - p^2, (y - 1) - (x - 1) / 2]; variables = [x, y], parameters = [p])
        for (c, seed) in ((0.7 + 0.3im, 1), (0.4906654828297057 + 0.8367326214332934im, 219))
            result = solve(
                F, Continuation([[1 + c, 1 + c / 2], [1 - c, 1 - c / 2]], [c] => [0.0]); seed = UInt32(seed), show_progress = false,
            )
            @test nsolutions(result; singularity = Singularity.SINGULAR) == 1
            @test nsolutions(result) == 0
        end
    end

    # The trust region of a path into a double root stays near `t`, so the step never
    # jumps to `t = 0` and the path must enter the singular endgame without a jump.
    @testset "both paths into a transversal double root reach it" begin
        @var x y p
        F = System([(x - 1)^2 - p^2, (y - 1) - (x - 1) / 2]; variables = [x, y], parameters = [p])
        rng = MersenneTwister(7)
        for seed in 1:20
            c = randn(rng, ComplexF64)
            result = solve(
                F, Continuation([[1 + c, 1 + c / 2], [1 - c, 1 - c / 2]], [c] => [0.0]); seed = UInt32(seed), show_progress = false,
            )
            @test all(is_success, path_results(result))
            @test nsolutions(result; singularity = Singularity.SINGULAR) == 1
        end
    end

    # On `v = 1` the root `u = 1e-9` sits next to the double root `u = 0`, so its path
    # enters the singular endgame early, and Newton from its prediction fails.
    @testset "a regular root next to a double root is reached by its own path" begin
        @var u v
        f = (v - 1 - u^2) * (u - 1.0e-9)
        endgame_options = EndgameOptions(; singular_cond = 1.0e40)
        L₀ = AffineSubspace(ComplexF64[0 1], ComplexF64[1])
        for seed in 1:5
            L₁ = rand_subspace(2; codim = 1, seed)
            E = extrinsic(L₁)
            ℓ = E.A[1, 1] * u + E.A[1, 2] * v - E.b[1]
            starts = solutions(solve(System([f, ℓ]; variables = [u, v]); seed = UInt32(seed), show_progress = false))
            @test length(starts) == 3
            result = solve(
                System([f]; variables = [u, v]), Continuation(starts, L₁ => L₀; endgame_options); seed = UInt32(seed), show_progress = false,
            )
            @test all(path -> !is_success(path) || isfinite(accuracy(path)), path_results(result))
            @test solution(only(results(result))) ≈ [1.0e-9, 1] atol = 1.0e-12
        end
    end

    @testset "the singular endgame does not zero a small nonzero coordinate" begin
        @var x y
        for seed in UInt32.(1:6)
            for δ in (5.0e-4, 3.0e-5, 1.0e-5, 1.0e-6)
                paths = path_results(
                    solve(System([x - 1.0e5, y^2 * (y - δ)^2]); seed, show_progress = false),
                )
                @test all(is_success, paths)
                @test count(p -> abs(solution(p)[2] - δ) <= 0.01δ, paths) == 2
                @test count(p -> abs(solution(p)[2]) <= 0.01δ, paths) == 2
            end
            δ = 5.0e-4
            paths = path_results(
                solve(System([x - 1.0e5, (y^2 - δ^2)^2]); seed, show_progress = false),
            )
            @test all(p -> is_success(p) && abs(abs(solution(p)[2]) - δ) <= 0.01δ, paths)
            # Below the resolution of the endgame, y may be reported as zero, but then
            # with an accuracy that admits ±δ.
            for δ in (1.0e-5, 1.0e-8)
                paths = path_results(
                    solve(System([x - 1, (y^2 - δ^2)^2]); seed, show_progress = false),
                )
                @test all(paths) do p
                    distance = minimum(r -> maximum(abs, solution(p) - [1, r]), (δ, -δ))
                    is_success(p) && distance <= 10 * accuracy(p)
                end
            end
        end
    end

    # Roots `2e-5` apart look like a double root to the singular endgame until close to
    # `t = 0`, so it predicts endpoints for them with winding number one.
    @testset "a regular root of a close pair is found by Newton from its prediction" begin
        @var x
        result = solve(
            System([((x - 1)^2 - 1.0e-10) * (x + 2) * (x - 3im)]),
            TotalDegree(); seed = UInt32(2), show_progress = false,
        )
        @test nsolutions(result) == 4
        @test nsolutions(result) == 4 && isapprox(
            sort(real.(first.(solutions(result))))[3:4], [1 - 1.0e-5, 1 + 1.0e-5];
            rtol = 1.0e-12,
        )
    end

    # Roots `2^-49` apart are conditioned near 5e14, below `1/eps`, and their
    # double-precision residual is already near the double-double level. The gap is a
    # power of two, so every constant of the system and its Jacobian is a double: at a
    # gap of 2e-15 the half-ulp rounding of the Jacobian's constant decides the
    # classification, and either rounding is as accurate.
    @testset "two regular roots close together stay regular" begin
        @var x
        result = solve(
            System([(x - 1) * (x - 1 - 2.0^-49)]),
            TotalDegree(); seed = UInt32(1), show_progress = false,
        )
        @test nsolutions(result) == 2
    end

    # The whole Jacobian vanishes at the quadruple root, so every coordinate approaches
    # it alike and the condition number stays bounded along the smooth paths.
    @testset "a root where the whole Jacobian vanishes is singular" begin
        @var x y p
        c = 0.7 + 0.3im
        for s in (1.0e-6, 1.0e-8)
            F = System(
                [(x - 1)^2 - p^2, (y - 1)^2 - s^2 * p^2]; variables = [x, y], parameters = [p],
            )
            starts = [[1 + σ * c, 1 + τ * s * c] for σ in (1, -1) for τ in (1, -1)]
            result = solve(
                F, Continuation(starts, [c] => [0.0]); seed = UInt32(1), show_progress = false,
            )
            @test all(is_singular, path_results(result))
            @test nsolutions(result) == 0
        end
    end

    @testset "at_infinity_check governs at-infinity labelling of a large endpoint residual" begin
        @var x
        F = System([x^2 - 2])
        run_with(at_infinity_check) = path_results(
            solve(
                F,
                TotalDegree(;
                    tracker_options = TrackerOptions(; extended_precision = false), endgame_options = EndgameOptions(;
                        max_residual = 1.0e-17, at_infinity_check,
                    )
                ); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
            ),
        )

        labelled = run_with(true)
        @test all(is_at_infinity, labelled)

        unlabelled = run_with(false)
        @test all(is_failed, unlabelled)
        @test !any(is_at_infinity, unlabelled)
        @test all(p -> return_code(p) == PathCode.TERMINATED_ACCURACY, unlabelled)
    end

    @testset "only_nonsingular is respected on rejected steps" begin
        @polyvar z
        result = solve(
            System([(z - 2)^3]),
            TotalDegree(; endgame_options = EndgameOptions(; only_nonsingular = true)); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test all(path -> winding_number(path) == 0, path_results(result))
    end

    @testset "singular endgame preserves inner accuracy-limit failure codes" begin
        @polyvar x
        # Tight singular_max_accuracy forces give-up on paths that cannot resolve the
        # 6-fold root to 1e-9; paths whose inner tracker hit the accuracy limit must keep
        # TERMINATED_ACCURACY instead of being reported as TERMINATED_MAX_STEPS. The step
        # budgets are far above what any path needs, so only the accuracy limit can end
        # a failing path.
        result = solve(
            System([(x - 10)^6]),
            TotalDegree(;
                tracker_options = TrackerOptions(; max_steps = 100_000),
                endgame_options = EndgameOptions(;
                    singular_max_accuracy = 1.0e-9,
                    max_endgame_steps = 100_000, max_endgame_extended_steps = 100_000,
                ),
            ); executor = SerialExecutor(), seed = UInt32(0x6006), show_progress = false,
        )
        failed_paths = filter(is_failed, path_results(result))
        @test !isempty(failed_paths)
        @test all(
            p -> return_code(p) == PathCode.TERMINATED_ACCURACY,
            failed_paths,
        )
        @test all(
            p -> abs(only(solution(p)) - 10.0) < 1.0e-8 && is_singular(p),
            filter(is_success, path_results(result)),
        )
    end

    @testset "a zero or underflowing endpoint Jacobian is singular with infinite condition" begin
        @var x y t
        H_sq = Homotopy(
            [(x - 1)^2 + (t + 1.0e-200) * (x - 1), (y - 1)^2 + (t + 1.0e-200) * (y - 1)],
            t,
        )
        H_tall = Homotopy(
            [
                (x - 1)^2 + (t + 1.0e-200) * (x - 1),
                (y - 1)^2 + (t + 1.0e-200) * (y - 1),
                (x - 1) * (y - 1),
            ],
            t,
        )
        for H in (H_sq, H_tall)
            path = track(
                EndgameTracker(H; options = EndgameOptions(; only_nonsingular = true)),
                [1.0, 1.0],
            )
            @test is_success(path)
            @test is_singular(path)
            @test !isnan(cond(path))
            @test isinf(cond(path))
        end
    end

    @testset "a converged singular estimate survives a tracker give-up" begin
        @polyvar x y z
        # The root (1, 2, 0) has multiplicity 9. Some of its paths stop on the tracker's
        # accuracy limit after a converged singular estimate.
        F = System([(x - 1)^3 + (y - 2) * z, (y - 2)^2 - z^3 + (x - 1) * z, z^2 + (x - 1) * (y - 2)])
        at_root(p) = norm(solution(p) - [1, 2, 0], Inf) < 1.0e-6
        for seed in UInt32.(1:3)
            paths = path_results(solve(F, TotalDegree(); seed = seed, show_progress = false))
            @test count(p -> is_success(p) && is_singular(p) && at_root(p), paths) == 9
        end
    end

    @testset "a cluster of regular roots is not a singular endpoint" begin
        @var x y
        # Four regular roots, two of them about √ε apart around the double root (0, -√2)
        # of the system at ε = 0.
        cluster(ε) = System([x^2 - ε * (1 + y), y^2 - 2 + x * y])
        cases = [
            (cluster(1.0e-8), TrackerOptions(; min_step_size = 1.0e-9)),
            (cluster(1.0e-10), TrackerOptions()),
        ]
        singular_at_cluster = 0
        for (F, options) in cases, seed in UInt32.(1:20)
            result = solve(
                F, TotalDegree(; tracker_options = options); seed = seed, show_progress = false,
            )
            paths = path_results(result)
            singular_at_cluster +=
                count(p -> is_success(p) && is_singular(p) && abs(solution(p)[1]) < 1.0e-3, paths)
            regular = [p for p in paths if is_success(p) && !is_singular(p)]
            @test all(p -> residual(p) < 1.0e-10, regular)
            @test all(
                norm(solution(p) - solution(q), Inf) > 1.0e-8 for
                    (k, p) in enumerate(regular) for q in regular[(k + 1):end]
            )
        end
        @test singular_at_cluster == 0
    end

    @testset "a path into a cluster of regular roots ends at its own root or fails" begin
        @var x y
        for m in 2:4, ε in (1.0e-12, 1.0e-13), seed in UInt32.(1:20)
            F = System([(x - 5)^m - ε, y - x])
            paths = path_results(solve(F, TotalDegree(); seed = seed, show_progress = false))
            @test !any(p -> is_success(p) && is_singular(p), paths)
            regular = [solution(p) for p in paths if is_success(p)]
            @test all(
                norm(a - b, Inf) > 1.0e-9 for
                    (i, a) in enumerate(regular) for b in regular[(i + 1):end]
            )
            @test length(regular) + count(is_failed, paths) == m
        end
    end

    @testset "the endpoint probe does not depend on the scale of an equation" begin
        @var x y
        # Two regular roots 0.02 apart, in an equation whose terms are 1e8.
        F = System([(x - 1.0e4)^2 - 1.0e-4, y - x])
        for seed in UInt32.(1:5)
            paths = path_results(solve(F, TotalDegree(); seed = seed, show_progress = false))
            @test count(p -> is_success(p) && !is_singular(p), paths) == 2
        end
    end

    @testset "a diverging path does not land on another path's root at t = 0" begin
        @var x y t
        systems = [
            (System([x * y - 1, y - 1.0e-3]), 1),
            (System([x * y - 1, y - 1.0e-4]), 1),
            (System([(x - 1.0e4) * y - 1, y - 2]), 1),
            (System([(x - 1.0e6) * y - 1, y - 2]), 1),
            (System([x * y - 1, y^2 - 1.0e-6]), 2),
            (System([(3 * x - 6.0) * y - 3, 3 * y - 7]), 1),
        ]
        for (F, nroots) in systems, seed in UInt32.(1:5)
            paths = path_results(solve(F, TotalDegree(); seed = seed, show_progress = false))
            @test count(is_success, paths) == nroots
            @test count(is_at_infinity, paths) == length(paths) - nroots
        end

        # Non-dyadic finite root [17/7, 7/3]: the endpoint probe must converge at
        # rounding precision rather than returning inconclusive and letting the
        # diverging branch jump onto the finite root.
        H_div = Homotopy(
            [t * (x^2 - 1) + (1 - t) * ((3 * x - 6.0) * y - 3), t * (y - 1) + (1 - t) * (3 * y - 7)],
            t; variables = [x, y],
        )
        x_mid = solution(track(Tracker(H_div), [-1.0, 1.0], 1.0 => 0.85))
        eg_div = EndgameTracker(
            H_div;
            tracker_options = TrackerOptions(; a = 0.8, β_ω = 0.2, β_τ = 10.0, strict_β_τ = 10.0),
        )
        @test is_at_infinity(track(eg_div, x_mid, 0.85 => 0.0))
    end

    @testset "final-jump gate respects complex start times and nonzero targets" begin
        @var x y t
        H = Homotopy(
            [t * (x^2 - 1) + (1 - t) * ((x - 1.0e4) * y - 1), t * (y - 1) + (1 - t) * (y - 2)],
            t; variables = [x, y],
        )
        eg = EndgameTracker(H)
        # Nonzero target: reaches the root of H(·, 0.5) without the t = 0 gate redirecting to 0.
        r_mid = track(eg, [1.0, 1.0], 1.0 => 0.5)
        @test is_success(r_mid)
        @test maximum(abs, evaluate(H, solution(r_mid), 0.5)) < 1.0e-12
        # Negative real ray to t = 0: does not enter positive-t log valuation endgame.
        H_neg = Homotopy([x - (2.0 + t), y - (1.0 - t)], t; variables = [x, y])
        r_neg = track(EndgameTracker(H_neg), [1.0, 2.0], -1.0 => 0.0)
        @test is_success(r_neg)
        @test solution(r_neg) ≈ ComplexF64[2.0, 1.0] atol = 1.0e-12
        # Complex start time to t = 0: stays on the complex ray on any restart.
        t1 = 1.0 + 0.5im
        y1 = 2.0 - t1
        # Solve t1*(x^2 - 1) + (1 - t1)*((x - 1e4)*y1 - 1) = 0 for x.
        b = (1.0 - t1) * y1
        c = -t1 - (1.0 - t1) * (1.0e4 * y1 + 1.0)
        d = sqrt(b^2 - 4 * t1 * c)
        x1_a = (-b + d) / (2 * t1)
        x1_b = (-b - d) / (2 * t1)
        res = [track(eg, [x1, y1], t1 => 0.0) for x1 in (x1_a, x1_b)]
        @test count(is_success, res) == 1
        for r in res
            is_success(r) && @test maximum(abs, evaluate(H, solution(r), 0.0)) < 1.0e-12
        end
    end

    @testset "large finite roots are not classified as at infinity" begin
        @var x y
        for c in (1.0e6, 1.0e8, 1.0e10), seed in UInt32.(1:3)
            r = solve(System([x * y - 1, y - 1 / c]), TotalDegree(); seed = seed, show_progress = false)
            paths = path_results(r)
            @test nsolutions(r; singularity = Singularity.ANY) == 1
            @test count(is_success, paths) == 1
            @test isapprox(
                only(solutions(r; singularity = Singularity.ANY)), [c, 1 / c]; rtol = 1.0e-6,
            )
        end
        for c in (1.0e6, 1.0e8, 1.0e10), seed in UInt32.(1:3)
            r = solve(System([x^2 - c^2, y - 1]), TotalDegree(); seed = seed, show_progress = false)
            @test nsolutions(r; singularity = Singularity.ANY) == 2
            @test count(is_success, path_results(r)) == 2
        end
        for ε in (1.0e-4, 1.0e-5), seed in UInt32.(1:3)
            r = solve(System([x * y - 1, y^2 - ε^2]), TotalDegree(); seed = seed, show_progress = false)
            @test nsolutions(r; singularity = Singularity.ANY) == 2
            @test count(is_success, path_results(r)) == 2
        end
        for ρ in (1.0e-4, 1.0e-5), seed in UInt32.(1:3)
            r = solve(System([(y^2 + ρ^2) * x^2 - 1, y]), TotalDegree(); seed = seed, show_progress = false)
            @test nsolutions(r; singularity = Singularity.ANY) == 2
            @test count(is_success, path_results(r)) == 2
        end
    end

    @testset "cyclic 7 has 924 solutions" begin
        polys, vars, _ = cyclic_system(7)
        F = System(polys; variables = vars)

        td = solve(F, TotalDegree(); seed = UInt32(1), show_progress = false)
        @test npaths(td) == 5040
        @test nsolutions(td) == 924

        @test mixed_volume(F) == 924
        ph = solve(F, Polyhedral(); seed = UInt32(1), show_progress = false)
        @test npaths(ph) == 924
        @test nsolutions(ph) == 924
    end
end
