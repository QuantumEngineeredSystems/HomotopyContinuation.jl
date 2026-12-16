using Test, Random
using LinearAlgebra: norm
using HomotopyContinuationCore
using HomotopyContinuationCore: fix_parameters, is_linear, nparameters
using PolyhedralHomotopy: Polyhedral
using MonodromyHomotopy
using MonodromyHomotopy: incomplete_tol, trace_residual, trace_tol
using NumericalAlgebraicGeometry
using NumericalAlgebraicGeometry: EquationSorting, WitnessSetCode, inconclusive_points
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

function witness_rand_poly(T, vars, d; homogeneous = false)
    monos = homogeneous ? MP.monomials(vars, d) : MP.monomials(vars, 0:d)
    return sum(randn(T) * m for m in monos)
end
witness_rand_poly(vars, d; homogeneous = false) =
    witness_rand_poly(Float64, vars, d; homogeneous)

@testset "Witness Sets" begin
    @testset "affine witness sets and slice moves" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        W = solve(F, Witness(; dim = 1); show_progress = false)

        @test dim(W) == 1
        @test codim(W) == 1
        @test degree(W) == 2
        @test solutions(W) isa Vector{Vector{ComplexF64}}
        @test trace_residual(trace_test(W)) < 1.0e-8
        @test_throws ArgumentError trace_test(
            WitnessSet(F, subspace(W), Vector{Vector{ComplexF64}}()),
        )
        @test_throws ArgumentError membership(W, randn(2); atol = -1.0)
        @test_throws ArgumentError membership(W, randn(2); atol = Inf)
        @test_throws ArgumentError membership(W, randn(2); rtol = NaN)
        @test_throws ArgumentError membership(W, [1.0, 2.0, 3.0])
        @test_throws ArgumentError membership(W, [NaN, 1.0])

        L = AffineSubspace([1 1], [-1])
        W_L = move_slice(W, L)
        @test degree(W_L) == 2
        @test sort(real.(solutions(W_L))) ≈ [[-2, 1], [1, -2]]
        @test subspace(W_L) == convert(typeof(subspace(W_L)), L)
        @test all(pt -> norm(L(pt)) < 1.0e-10, solutions(W_L))

        seeded1 = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
        seeded2 = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
        @test subspace(seeded1) == subspace(seeded2)
        @test solutions(seeded1) == solutions(seeded2)
    end

    @testset "the trace residual does not depend on the scale of the coordinates" begin
        @polyvar x y
        for r in (1.0, 1.0e5)
            F = System([x^2 + y^2 - r^2]; variables = [x, y])
            opts = (; seed = UInt32(2), show_progress = false)
            W = solve(F, Witness(; dim = 1); opts...)
            half = WitnessSet(F, subspace(W), solutions(W)[1:1])
            @test trace_residual(trace_test(W; opts...)) < 1.0e-12
            @test trace_residual(trace_test(half; opts...)) > 1.0e-2
        end
        # The component `y = 0` of `V(y (x + 1))`, whose only witness point is the origin.
        line = WitnessSet(
            System([y * (x + 1)]; variables = [x, y]), AffineSubspace([1 0], [0]),
            [ComplexF64[0, 0]],
        )
        @test trace_residual(trace_test(line; seed = UInt32(2), show_progress = false)) < 1.0e-12
    end

    @testset "the witness-set trace test gives a verdict" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1]; variables = [x, y])
        opts = (; seed = UInt32(2), show_progress = false)
        W = solve(F, Witness(; dim = 1); opts...)
        half = WitnessSet(F, subspace(W), solutions(W)[1:1])
        t = trace_test(W; opts...)
        @test return_code(t) == TraceTestCode.COMPLETE
        @test (trace_tol(t), incomplete_tol(t)) == (1.0e-14, 1.0e-6)
        @test statistics(t).seed == UInt32(2)
        r = trace_residual(trace_test(half; opts...))
        @test return_code(trace_test(half; opts...)) == TraceTestCode.INCOMPLETE
        @test return_code(trace_test(half; incomplete_tol = 2r, opts...)) ==
            TraceTestCode.INCONCLUSIVE
        @test_throws ArgumentError trace_test(W; trace_tol = 1.0e-6, incomplete_tol = 1.0e-8)

        # All points, each 1e-4 off the curve: a residual of their error, not of a
        # missing point.
        shifted = trace_test(WitnessSet(F, subspace(W), [s .+ 1.0e-4 for s in solutions(W)]); opts...)
        @test trace_residual(shifted) > 1.0e-6
        @test return_code(shifted) == TraceTestCode.INCONCLUSIVE
        @test incomplete_tol(shifted) > trace_residual(shifted)
        # A missing point still shows through a small error in the others.
        noisy_half = WitnessSet(F, subspace(W), [solutions(W)[1] .+ 1.0e-10])
        @test return_code(trace_test(noisy_half; opts...)) == TraceTestCode.INCOMPLETE
    end

    @testset "a parametric system has no witness set" begin
        @polyvar x y p
        L = AffineSubspace([1 1], [-1])
        Fpar = System([x^2 + y^2 - p]; variables = [x, y], parameters = [p])
        @test_throws ArgumentError WitnessSet(Fpar, L, Vector{Vector{ComplexF64}}())
    end

    @testset "projective witness sets and homogeneous slices" begin
        @polyvar x y z
        F = System([x^2 + y^2 - 5z^2]; variables = [x, y, z])
        W = solve(F, Witness(; dim = 1); show_progress = false)

        @test dim(W) == 1
        @test codim(W) == 1
        @test degree(W) == 2
        @test trace_residual(trace_test(W)) < 1.0e-8

        for L in (
                AffineSubspace([1 1 1]),
                rand_subspace(3; codim = 1, linear = true),
                rand_subspace([x, y, z]; codim = 1, linear = true),
            )
            moved = move_slice(W, L)
            @test degree(moved) == 2
            @test all(pt -> norm(L(pt)) < 1.0e-8 * max(1, norm(pt)), solutions(moved))
        end

        @test_throws ArgumentError move_slice(W, rand_subspace(3; codim = 1))
        @test_throws ArgumentError solve(F, Witness(; subspace = rand_subspace(3; codim = 1)))
        @test_throws ArgumentError Witness(; dim = 1, subspace = rand_subspace(3; codim = 1, linear = true))
    end

    @testset "projective membership is scale invariant" begin
        @polyvar x y z
        W = solve(
            System([x^2 + y^2 - 5z^2]; variables = [x, y, z]),
            Witness(; dim = 1); show_progress = false,
        )

        pt = ComplexF64[3, 4, sqrt(5)]
        scaled = pt .* (2.0 + 1.0im)
        off = randn(ComplexF64, 3)
        witness = solutions(W)[1]

        MEMBER, NOT_MEMBER = MembershipCode.MEMBER, MembershipCode.NOT_MEMBER
        @test return_code(membership(W, pt; executor = SerialExecutor(), show_progress = false)) == MEMBER
        @test return_code(membership(W, scaled; executor = SerialExecutor(), show_progress = false)) == MEMBER
        @test return_code(membership(W, off; executor = SerialExecutor(), show_progress = false)) == NOT_MEMBER
        @test return_code.(membership(W, [scaled, off, witness]; executor = SerialExecutor(), show_progress = false)) ==
            [MEMBER, NOT_MEMBER, MEMBER]
        @test return_code.(membership(W, [scaled, off, witness]; executor = ThreadedExecutor(), show_progress = false)) ==
            [MEMBER, NOT_MEMBER, MEMBER]
    end

    @testset "zero-dimensional witness sets" begin
        @polyvar s t
        projective = solve(
            System([s^2 - t^2]; variables = [s, t]),
            Witness(; dim = 0); show_progress = false,
        )
        @test degree(projective) == 2
        @test dim(projective) == 0
        @test trace_residual(trace_test(projective)) < 1.0e-8

        @polyvar a b
        F = System([a^2 - 1, b^2 - 4]; variables = [a, b])
        affine = solve(F, Witness(; dim = 0); show_progress = false)
        @test degree(affine) == 4
        @test dim(affine) == 0
        @test return_code.(
            membership(
                affine, [ComplexF64[1, 2], ComplexF64[1, 3]];
                executor = SerialExecutor(), show_progress = false,
            ),
        ) == [MembershipCode.MEMBER, MembershipCode.NOT_MEMBER]
        @test degree(solve(F, Witness(; dim = 0); show_progress = false)) == 4
    end

    @testset "fixed parameters" begin
        @polyvar u v p q
        F = System([u^2 + v^2 - p * q]; variables = [u, v], parameters = [p, q])
        fixed = fix_parameters(F, [2.0, 2.5])
        W = solve(fixed, Witness(; dim = 1); show_progress = false)

        @test degree(W) == 2
        @test dim(W) == 1
        @test nparameters(system(W)) == 0
        @test trace_residual(trace_test(W)) < 1.0e-8
        @test degree(move_slice(W, AffineSubspace([1 1], [-1]))) == 2
        @test degree(
            solve(
                fixed, Witness(; subspace = rand_subspace(2; codim = 1));
                show_progress = false,
            ),
        ) == 2

        @test_throws ArgumentError solve(F, Witness(; dim = 1))
        @test_throws ArgumentError solve(fix_parameters(F, [1.0]), Witness(; dim = 1))
        G = System([u^2 + v^2 - 5]; variables = [u, v])
        @test_throws ArgumentError solve(fix_parameters(G, [1.0]), Witness(; dim = 1))
        @test_throws ArgumentError solve(F, Regeneration())
    end

    @testset "dimension and codimension selection" begin
        Random.seed!(0x77)
        @polyvar x[1:6]

        homogeneous = System(
            [
                witness_rand_poly(x, 2; homogeneous = true),
                witness_rand_poly(x, 2; homogeneous = true),
                witness_rand_poly(x, 2; homogeneous = true),
                witness_rand_poly(x, 2; homogeneous = true),
            ]
        )
        @test degree(solve(homogeneous, Witness(; dim = 1); seed = 0x77, show_progress = false)) == 16
        @test degree(solve(homogeneous, Witness(; codim = 4); seed = 0x77, show_progress = false)) == 16

        affine = System(
            [
                witness_rand_poly(x, 2),
                witness_rand_poly(x, 2),
                witness_rand_poly(x, 2),
                witness_rand_poly(x, 2),
            ]
        )
        @test degree(solve(affine, Witness(; dim = 2); seed = 0x77, show_progress = false)) == 16
        @test degree(solve(affine, Witness(; codim = 4); seed = 0x77, show_progress = false)) == 16

        @test_throws ArgumentError Witness(; dim = 1, codim = 1)
        @test_throws ArgumentError Witness(; dim = -1)
        @test_throws ArgumentError Witness(; codim = -1)
        @test_throws ArgumentError Witness(; dim = big(typemax(Int)) + 1)
    end

    @testset "a dimension of the whole ambient space is an ArgumentError" begin
        @polyvar x y z
        # Homogeneous, so the ambient space is the projective plane.
        cone = System([x^2, x * y]; variables = [x, y, z])
        @test_throws ArgumentError solve(cone, Witness(; dim = 2))
        @test_throws ArgumentError solve(cone, Witness(; codim = 0))
        @test_throws ArgumentError solve(cone, Witness(; solver = Monodromy(), dim = 2))
        affine = System([x^2 - 1, x * y]; variables = [x, y, z])
        @test_throws ArgumentError solve(affine, Witness(; dim = 3))
        @test_throws ArgumentError solve(affine, Witness(; codim = 0))
    end

    @testset "tracker options reach the intersection" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        one_step = TrackerOptions(; max_steps = 1)
        for S in (TotalDegree, Polyhedral)
            @test degree(solve(F, Witness(; solver = S(), dim = 1); show_progress = false)) == 2
            W = solve(F, Witness(; solver = S(; tracker_options = one_step), dim = 1); show_progress = false)
            @test degree(W) == 0
        end
    end

    @polyvar x y z
    p = (x * y - x^2) + 1 - z
    q = x^4 + x^2 - y - 1
    reducible = [
        p * q * (x - 3) * (x - 5),
        p * q * (y - 3) * (y - 5),
        p * (z - 3) * (z - 5),
    ]

    @testset "a slice keeps no point of a higher-dimensional component" begin
        for seed in UInt32(0x5eed) .+ UInt32.(0:7)
            W = solve(System(reducible), Witness(; codim = 2); seed = seed, show_progress = false)
            @test degree(W) == 8
        end
    end

    @testset "membership" begin
        seed = UInt32(0x5eed)
        W = solve(
            System(reducible),
            Witness(; codim = 2); seed = seed, show_progress = false,
        )
        off = randn(3)
        on = solutions(W)[1]

        MEMBER, NOT_MEMBER = MembershipCode.MEMBER, MembershipCode.NOT_MEMBER
        @test return_code(membership(W, off; seed = seed, show_progress = false)) == NOT_MEMBER
        @test return_code(membership(W, on; seed = seed, show_progress = false)) == MEMBER
        @test return_code.(membership(W, [off, on]; seed = seed, show_progress = false)) == [NOT_MEMBER, MEMBER]
        @test return_code.(membership(W, [off, on]; seed = seed, show_progress = true)) ==
            [NOT_MEMBER, MEMBER]
        @test statistics(membership(W, on; seed = seed, show_progress = false)).seed == seed
    end

    # A query whose moves fail cannot rule the point out: a point on the variety
    # must not come back as a non-member.
    @testset "a failed membership query is inconclusive" begin
        seed = UInt32(0x5eed)
        W = solve(
            System(reducible),
            Witness(; codim = 2); seed = seed, show_progress = false,
        )
        on = solutions(move_slice(W, rand_subspace(3; codim = 1); seed = seed))[1]
        starved = TrackerOptions(; max_steps = 1)
        @test return_code(membership(W, on; tracker_options = starved, seed = seed, show_progress = false)) ==
            MembershipCode.INCONCLUSIVE
        @test return_code(membership(W, randn(3); tracker_options = starved, seed = seed, show_progress = false)) ==
            MembershipCode.NOT_MEMBER
        @test return_code(membership(W, on; seed = seed, show_progress = false)) == MembershipCode.MEMBER
    end

    # A set that lost paths may lack the witness point whose move would reach the
    # query, so only a point off the system is ruled out.
    @testset "a set that lost paths rules out only points off the system" begin
        @polyvar x y
        F = System([(x - 1)^2 * (x^2 + y^2 - 5)]; variables = [x, y])
        W = solve(F, Witness(; dim = 1); seed = UInt32(3), show_progress = false)
        @test return_code(W) == WitnessSetCode.PATHS_LOST
        code(p) = return_code(membership(W, p; seed = UInt32(1), show_progress = false))
        @test code([1.0, 0.3]) == MembershipCode.INCONCLUSIVE
        @test code([2.0, 1.0]) == MembershipCode.MEMBER
        @test code([3.0, 3.0]) == MembershipCode.NOT_MEMBER
    end

    # A hypersurface query that cannot be decided must not take a start path away
    # from the next codimension, nor leave a point off V(F) on a witness set. The
    # hypersurface witness set below has no valid witness points, so every point
    # that passes the residual reject gets an inconclusive query; one of them lies
    # 1e-6 off the twisted cubic, which is found only if that point is regenerated.
    @testset "an inconclusive hypersurface query still regenerates its point" begin
        @polyvar x y z
        sphere = x^2 + y^2 + z^2 - 1
        f1 = sphere * (x * z - y^2)
        f2 = sphere * (y - z^2)
        rng = Random.MersenneTwister(1)
        near_cubic = ComplexF64[0.7^3, 0.7^2, 0.7] .+ 1.0e-6 .* randn(rng, ComplexF64, 3)
        L = rand_subspace(rng, 3; dim = 1, through = near_cubic)
        W = solve(
            System([f1]; variables = [x, y, z]),
            Witness(; subspace = L); seed = UInt32(3), show_progress = false,
        )
        H = WitnessSet(
            System([f2]; variables = [x, y, z]), rand_subspace(rng, 3; dim = 1),
            [randn(rng, ComplexF64, 3) for _ in 1:4],
        )
        out = intersect(W, H; seed = UInt32(3))
        curves = filter(V -> dim(V) == 1, out)
        @test sum(degree, curves; init = 0) == 4
        @test sum(W -> statistics(W).inconclusive_queries, out) == 3
        @test all(V -> isempty(inconclusive_points(V)), out)
    end

    # On a non-reduced component every witness point is singular, so its paths end
    # singular and the component has no witness set to show.
    @testset "singular endpoints count as lost paths" begin
        @polyvar x y
        opts = (; seed = UInt32(1), show_progress = false)
        double_line = System([x^2]; variables = [x, y])
        W = solve(double_line, Witness(; dim = 0); opts...)
        @test degree(W) == 0
        @test statistics(W).lost_paths == 2
        @test return_code(W) == WitnessSetCode.PATHS_LOST
        mixed = solve(System([x^2 * y]; variables = [x, y]), Witness(; dim = 0); opts...)
        @test degree(mixed) == 1
        @test return_code(mixed) == WitnessSetCode.PATHS_LOST
        @test any(V -> return_code(V) == WitnessSetCode.PATHS_LOST, solve(double_line, Regeneration(); opts...))
        circle = solve(System([x^2 + y^2 - 1]; variables = [x, y]), Witness(; dim = 1); opts...)
        @test return_code(circle) == WitnessSetCode.SUCCESS

        # The double plane `x = z = 0` of a later equation, and of an intersection.
        @polyvar z
        later = System([z, x^2 * (y - 1)]; variables = [x, y, z])
        for sorting in (EquationSorting.BY_DEGREE, EquationSorting.UNSORTED)
            sets = solve(later, Regeneration(; equation_sorting = sorting); opts...)
            @test any(V -> return_code(V) == WitnessSetCode.PATHS_LOST, sets)
        end
        plane = solve(System([z]; variables = [x, y, z]), Witness(; dim = 1); opts...)
        cut = intersect(plane, System([x^2]; variables = [x, y, z]); opts...)
        @test any(V -> return_code(V) == WitnessSetCode.PATHS_LOST, cut)
    end

    @testset "a regeneration path that fails is counted, not dropped" begin
        @polyvar x y z
        W = solve(
            System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z]),
            Witness(; dim = 2); seed = UInt32(1), show_progress = false,
        )
        plane = System([x + y + z - 1]; variables = [x, y, z])
        starved = TrackerOptions(; max_steps = 2)
        out = intersect(W, plane; tracker_options = starved, seed = UInt32(1))
        # The plane's own witness point is lost too, and with it any certainty about
        # either dimension of the intersection.
        @test all(V -> return_code(V) == WitnessSetCode.PATHS_LOST, out)
        curve = only(filter(V -> dim(V) == 1, out))
        @test degree(curve) == 0
        @test statistics(curve).lost_paths == 3
        @test occursin("3 lost path(s)", sprint(show, curve))
        full = intersect(W, plane; seed = UInt32(1))
        @test degree(only(full)) == 2
        @test return_code(only(full)) == WitnessSetCode.SUCCESS
    end

    # From one of the sphere's two witness points the cut starts with two of the
    # curve's four, so only the fill-up's trace test can say when it is complete.
    @testset "a fill-up succeeds only when its trace test passes" begin
        @polyvar x y z
        sphere = System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z])
        W = solve(sphere, Witness(; dim = 2); seed = UInt32(3), show_progress = false)
        half = WitnessSet(sphere, subspace(W), solutions(W)[1:1])
        cut = System([z - x^2 - 0.3y]; variables = [x, y, z])
        cuts = [only(intersect(half, cut; seed = s, show_progress = false)) for s in UInt32.(1:4)]
        @test all(C -> degree(C) == 4 || return_code(C) == WitnessSetCode.MONODROMY_STOPPED, cuts)
        @test any(C -> degree(C) == 4 && return_code(C) == WitnessSetCode.SUCCESS, cuts)

        # A target count of one ends the run at its start point, before any trace.
        circle = System([x^2 + y^2 - 1]; variables = [x, y])
        W = @test_logs (:warn, r"without its trace test") solve(
            circle, Witness(; solver = Monodromy(; target_solutions_count = 1), dim = 1);
            seed = UInt32(1), show_progress = false,
        )
        @test return_code(W) == WitnessSetCode.MONODROMY_STOPPED
    end

    # A move whose paths fail must say so: the moved set warns, and the trace
    # test has no residual instead of reporting one.
    @testset "a witness point that does not arrive is reported" begin
        seed = UInt32(0x5eed)
        sliced = solve(
            System(reducible),
            Witness(; codim = 2); seed = seed, show_progress = false,
        )
        # The slice's singular endpoints on the surface `p = 0` are lost paths of
        # `sliced`; rebuilt from its points, `W` counts only what its moves lose.
        @test return_code(sliced) == WitnessSetCode.PATHS_LOST
        W = WitnessSet(system(sliced), subspace(sliced), solutions(sliced))
        tracker_options = TrackerOptions(; max_steps = 1)
        t = trace_test(W; tracker_options, seed = seed, show_progress = false)
        @test return_code(t) == TraceTestCode.INCONCLUSIVE
        @test isnan(trace_residual(t))
        moved = @test_logs (:warn, r"did not arrive") move_slice(
            W, rand_subspace(3; codim = 1); tracker_options, seed = seed, show_progress = false,
        )
        @test degree(moved) < degree(W)
        @test statistics(moved).lost_paths == degree(W) - degree(moved)
        @test return_code(moved) == WitnessSetCode.PATHS_LOST
        @test return_code(W) == WitnessSetCode.SUCCESS
        @test return_code(trace_test(W; seed = seed)) == TraceTestCode.COMPLETE
        @test_throws ArgumentError move_slice(W, rand_subspace(3; codim = 2); seed = seed)
    end

    @testset "two paths ending on one point lose a witness point" begin
        seed = UInt32(0x5eed)
        W = solve(
            System(reducible),
            Witness(; codim = 2); seed = seed, show_progress = false,
        )
        S = solutions(W)
        doubled = WitnessSet(system(W), subspace(W), [S; [S[1]]])
        moved = @test_logs (:warn, r"1 of \d+ witness point") move_slice(
            doubled, rand_subspace(3; codim = 1); seed = seed, show_progress = false,
        )
        @test degree(moved) == degree(W)
        @test return_code(trace_test(doubled; seed = seed, show_progress = false)) == TraceTestCode.INCONCLUSIVE
    end

    @testset "an inconclusive point that does not arrive is reported" begin
        seed = UInt32(0x5eed)
        W = solve(
            System(reducible),
            Witness(; codim = 2); seed = seed, show_progress = false,
        )
        off = randn(MersenneTwister(7), ComplexF64, 3)
        V = WitnessSet(
            system(W), subspace(W), solutions(W); inconclusive = [off],
        )
        moved = @test_logs (:warn, r"1 of 1 inconclusive point") move_slice(
            V, rand_subspace(3; codim = 1); seed = seed, show_progress = false,
        )
        @test degree(moved) == degree(W)
        @test isempty(inconclusive_points(moved))
    end

    @testset "a regular point next to a singular one arrives" begin
        @var u v
        F = System([(v - 1 - u^2) * (u - 1.0e-9)]; variables = [u, v])
        endgame_options = EndgameOptions(; singular_cond = 1.0e40)
        W = solve(F, Witness(; solver = TotalDegree(; endgame_options), dim = 1); seed = UInt32(2), show_progress = false)
        @test degree(W) == 3
        tangent = AffineSubspace(ComplexF64[0 1], ComplexF64[1])
        moved = @test_logs (:warn, r"2 of 3") move_slice(
            W, tangent; endgame_options, seed = UInt32(2), show_progress = false,
        )
        @test degree(moved) == 1
        @test solutions(moved)[1] ≈ [1.0e-9, 1] atol = 1.0e-12
    end

    # Regeneration removes the points where the slice meets the surface `p = 0`, which
    # a `Witness` slice keeps whenever rounding leaves them below `singular_cond`.
    @testset "executors agree on membership and witness moves" begin
        seed = UInt32(0x5eed)
        W = only(
            filter(
                V -> dim(V) == 1,
                solve(System(reducible), Regeneration(); seed = seed, show_progress = false),
            ),
        )
        P = [solutions(W); [randn(3) for _ in 1:3]]
        expected = membership(W, P; executor = SerialExecutor(), seed = seed, show_progress = false)
        @test count(m -> return_code(m) == MembershipCode.MEMBER, expected) == degree(W)
        L = rand_subspace(3; codim = 1)
        moved = solutions(move_slice(W, L; executor = SerialExecutor(), seed = seed, show_progress = false))
        trace = trace_test(W; executor = SerialExecutor(), seed = seed)
        for exec in (ThreadedExecutor(), ThreadedExecutor(; ntasks = min(2, Threads.nthreads())))
            @test membership(W, P; executor = exec, seed = seed, show_progress = false) == expected
            @test solutions(move_slice(W, L; executor = exec, seed = seed, show_progress = false)) ==
                moved
            @test isequal(trace_test(W; executor = exec, seed = seed), trace)
        end
    end

    @testset "affine intersections" begin
        seed = UInt32(0x5eed)
        hypersurfaces = [
            solve(System([f]), Witness(; dim = 2); seed = seed, show_progress = false) for f in reducible
        ]
        pairwise = intersect(hypersurfaces[1], hypersurfaces[2]; seed = seed, show_progress = false)
        components = vcat(
            [
                intersect(W, hypersurfaces[3]; seed = seed, show_progress = false)
                    for W in pairwise
            ]...
        )
        @test sort(degree.(components)) == [2, 8, 8]

        threaded_pairwise = intersect(
            hypersurfaces[1],
            hypersurfaces[2]; executor = ThreadedExecutor(), seed = seed, show_progress = false,
        )
        threaded_components = vcat(
            [
                intersect(W, hypersurfaces[3]; executor = ThreadedExecutor(), seed = seed, show_progress = false)
                    for W in threaded_pairwise
            ]...
        )
        @test sort(degree.(threaded_components)) == [2, 8, 8]
    end

    @testset "projective intersections" begin
        seed = UInt32(0x5eed)
        @polyvar w[1:4]
        a = w[1]^2 + w[2]^2 + w[3]^2 + w[4]^2
        b = w[1]^3 + w[2]^3 + 2w[3]^3 + 3w[4]^3
        c = w[1]^4 + 2w[2]^4 + 4w[3]^4 - w[4]^4

        H = [
            solve(System([g]; variables = w), Witness(; dim = 2); seed = seed, show_progress = false)
                for g in (a * c, b * c)
        ]
        components = intersect(H[1], H[2]; seed = seed, show_progress = false)
        @test sort(degree.(components)) == [4, 6]
        @test sort(dim.(components)) == [1, 2]
        @test all(W -> is_linear(subspace(W)), components)

        direct = intersect(H[1], System([b * c]; variables = w); seed = seed, show_progress = false)
        @test sort(degree.(direct)) == [4, 6]

        affine = solve(
            System([a * c - 1]; variables = w),
            Witness(; dim = 3); seed = seed, show_progress = false,
        )
        @test_throws ArgumentError intersect(
            H[1],
            affine; seed = seed, show_progress = false,
        )
    end

    @testset "public sliced solves and witness-set moves" begin
        @polyvar a1 a2
        circle = System([a1^2 + a2^2 - 5]; variables = [a1, a2])
        L1 = rand_subspace(2; codim = 1, seed = 0x5eed)
        L2 = rand_subspace(2; codim = 1, seed = 0x5eee)

        W1 = solve(circle, Witness(; subspace = L1); seed = 0x5eed, show_progress = false)
        @test degree(W1) == 2
        W2 = move_slice(W1, L2; seed = 0x5eed, show_progress = false)
        @test degree(W2) == 2
        @test all(pt -> norm(L2(pt)) < 1.0e-10, solutions(W2))

        @polyvar a3
        sphere = a1^2 + a2^2 + a3^2 - 1
        parabola = a2 - a1^2
        L = rand_subspace(3; codim = 1, seed = 0x5eef)
        four_points = solve(
            System([sphere, parabola]), Witness(; subspace = L); seed = 0x5eed, show_progress = false,
        )
        @test degree(four_points) == 4
        for pt in solutions(four_points)
            @test abs(sphere([a1, a2, a3] => pt)) < 1.0e-8
            @test abs(parabola([a1, a2, a3] => pt)) < 1.0e-8
            @test norm(L(pt)) < 1.0e-8
        end
    end

    @testset "seeded routes are reproducible and do not advance ambient RNG" begin
        @polyvar x y z
        Faff = System([x^2 + y^2 - 5]; variables = [x, y])
        Fhom = System([x^2 + y^2 - z^2]; variables = [x, y, z])
        Laff = rand_subspace(2; codim = 1)
        Lhom = rand_subspace(3; codim = 1, linear = true)

        points_agree(a, b) =
            length(a) == length(b) && all(u ≈ v for (u, v) in zip(a, b))
        function from_two_states(f)
            Random.seed!(1)
            a = f()
            Random.seed!(2)
            b = f()
            return a, b
        end
        function advances_ambient(f)
            Random.seed!(7)
            expected = rand()
            Random.seed!(7)
            f()
            return expected != rand()
        end

        seed = UInt32(0xBEEF)
        routes = (
            () -> solve(Faff, Witness(; dim = 1); seed = seed, show_progress = false),
            () -> solve(Faff, Witness(; subspace = Laff); seed = seed, show_progress = false),
            () -> solve(Fhom, Witness(; dim = 1); seed = seed, show_progress = false),
            () -> solve(Fhom, Witness(; subspace = Lhom); seed = seed, show_progress = false),
        )
        for route in routes
            a, b = from_two_states(route)
            @test points_agree(solutions(a), solutions(b))
            @test !advances_ambient(route)
        end

        W = solve(Faff, Witness(; dim = 1); seed = UInt32(0x55), show_progress = false)
        L2 = rand_subspace(2; codim = 1)
        move = () -> move_slice(W, L2; seed = seed)
        a, b = from_two_states(move)
        @test points_agree(solutions(a), solutions(b))
        @test !advances_ambient(move)

        trace_route = () -> trace_test(W; seed = seed)
        t1, t2 = from_two_states(trace_route)
        @test trace_residual(t1) ≈ trace_residual(t2)
        @test !advances_ambient(trace_route)

        on = solutions(W)[1]
        membership_route = () -> membership(W, on; seed = seed, show_progress = false)
        m1, m2 = from_two_states(membership_route)
        @test m1 == m2
        @test return_code(m1) == MembershipCode.MEMBER
        @test !advances_ambient(membership_route)
    end
end

@testset "Witness-set ambient coordinates" begin
    @polyvar x y z
    F = System([x]; variables = [x, y])
    H = System([z]; variables = [x, z])
    R = System([x]; variables = [y, x])
    L = AffineSubspace(zeros(ComplexF64, 0, 2), ComplexF64[])
    empty_points = Vector{Vector{ComplexF64}}()

    W = WitnessSet(F, L, copy(empty_points))
    WH = WitnessSet(H, L, copy(empty_points))
    WR = WitnessSet(R, L, copy(empty_points))

    @test_throws ArgumentError intersect(
        W,
        WH; executor = SerialExecutor(), show_progress = false,
    )
    @test_throws ArgumentError intersect(
        W,
        WR; executor = SerialExecutor(), show_progress = false,
    )
end

@testset "public witness route" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    W = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
    @test dim(W) == 1
    @test degree(W) == 2
    @test length(solutions(W)) == 2
    @test trace_residual(trace_test(W)) < 1.0e-7
end

@testset "intersect caps verdict when an input witness set is incomplete (#291)" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    H = System([x - y^2]; variables = [x, y])
    W_full = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
    @test degree(W_full) == 2

    # Only 1 of 2 witness points, marked incomplete by monodromy_stopped.
    W_mono = WitnessSet(F, subspace(W_full), solutions(W_full)[1:1]; monodromy_stopped = true)
    @test return_code(W_mono) == WitnessSetCode.MONODROMY_STOPPED
    res_mono = intersect(W_mono, H; executor = SerialExecutor(), seed = UInt32(2), show_progress = false)
    @test !isempty(res_mono)
    @test all(W -> return_code(W) == WitnessSetCode.MONODROMY_STOPPED, res_mono)

    # Incomplete by inconclusive_queries or inconclusive points.
    W_incq = WitnessSet(F, subspace(W_full), solutions(W_full)[1:1]; inconclusive_queries = 1)
    res_incq = intersect(W_incq, H; executor = SerialExecutor(), seed = UInt32(2), show_progress = false)
    @test all(W -> return_code(W) == WitnessSetCode.INCONCLUSIVE_QUERIES, res_incq)

    W_incp = WitnessSet(F, subspace(W_full), solutions(W_full)[1:1]; inconclusive = solutions(W_full)[2:2])
    res_incp = intersect(W_incp, H; executor = SerialExecutor(), seed = UInt32(2), show_progress = false)
    @test all(W -> return_code(W) == WitnessSetCode.INCONCLUSIVE_QUERIES, res_incp)

    # Incomplete hypersurface witness set also caps the verdict.
    H_full = solve(H, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(3), show_progress = false)
    H_mono = WitnessSet(H, subspace(H_full), solutions(H_full)[1:1]; monodromy_stopped = true)
    res_h = intersect(W_full, H_mono; executor = SerialExecutor(), seed = UInt32(4), show_progress = false)
    @test all(W -> return_code(W) == WitnessSetCode.MONODROMY_STOPPED, res_h)
end
