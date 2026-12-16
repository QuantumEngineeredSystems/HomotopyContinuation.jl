using Test, Random
using HomotopyContinuationCore, NumericalAlgebraicGeometry
using HomotopyContinuationCore: is_linear
using NumericalAlgebraicGeometry: DecompositionCode, EquationSorting,
    NumericalIrreducibleDecomposition, unresolved_witness_sets
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

function rand_poly(T, vars, d; homogeneous = false)
    monos = homogeneous ? MP.monomials(vars, d) : MP.monomials(vars, 0:d)
    return sum(randn(T) * m for m in monos)
end
rand_poly(vars, d; homogeneous = false) = rand_poly(Float64, vars, d; homogeneous = homogeneous)


@testset "Numerical Irreducible Decomposition" begin
    @testset "Union of 1 2-dim, 2 1-dim and 8 points" begin
        @polyvar x y z
        p = (x * y - x^2) + 1 - z
        q = x^4 + x^2 - y - 1
        F = System(
            [
                p * q * (x - 3) * (x - 5),
                p * q * (y - 3) * (y - 5),
                p * (z - 3) * (z - 5),
            ],
        )

        W = solve(F, Regeneration(); seed = 0x8a1f2c3d)
        @test sort(degree.(W); rev = true) == [8, 8, 2]

        dec = solve(W, IrreducibleDecomposition(); seed = 0x8a1f2c3d)
        @test dec isa NumericalIrreducibleDecomposition
        @test isempty(unresolved_witness_sets(dec))
        @test length(irreducible_components(dec)) ==
            length(irreducible_components(solve(F, IrreducibleDecomposition(); seed = 0x8a1f2c3d)))

        # sorting
        W = solve(
            F,
            Regeneration(; equation_sorting = EquationSorting.UNSORTED); seed = 0x8a1f2c3d, show_progress = false,
        )
        @test sort(degree.(W); rev = true) == [8, 8, 2]

        # limited codimension
        W = solve(
            F,
            Regeneration(; max_codim = 2); seed = 0x8a1f2c3d, show_progress = false,
        )
        @test sort(degree.(W); rev = true) == [8, 2]

        # no threading
        N = solve(F, IrreducibleDecomposition(); executor = SerialExecutor())
        @test isa(N, NumericalIrreducibleDecomposition)

        # seed
        s = 0x42c9d504
        N = solve(F, IrreducibleDecomposition(); seed = s)
        @test statistics(N).seed == s
        @test statistics(N).stopped_fillups == 0
        @test all([irreducible_components(N); witness_set.(Ref(N), decomposed_dims(N))]) do W
            statistics(W).from_run && statistics(W).seed == s
        end

        # Without an explicit seed a random one is drawn and recorded, so the
        # result always carries a seed that reproduces it.
        N = solve(F, IrreducibleDecomposition())
        @test statistics(N).seed isa UInt32

        # seed roundtrip / stability
        N = solve(F, IrreducibleDecomposition(); seed = 0xc770fa47)
        @test degree.(irreducible_components(N; dims = [2])) == [2]
        @test sort(degree.(irreducible_components(N; dims = [1]))) == [4, 4]

        N = solve(F, IrreducibleDecomposition())
        @test isa(N, NumericalIrreducibleDecomposition)

        N = solve(F, IrreducibleDecomposition())
        @test isa(N, NumericalIrreducibleDecomposition)

        # options
        N_fails = solve(
            solve(F, Regeneration(; endgame_options = EndgameOptions(; max_endgame_steps = 0))),
            IrreducibleDecomposition(),
        )
        @test isempty(irreducible_components(N_fails))
        @test isempty(unresolved_witness_sets(N_fails))

        N2 = solve(
            F,
            IrreducibleDecomposition(; tracker_options = TrackerOptions(; extended_precision = false)),
        )
        @test isa(N2, NumericalIrreducibleDecomposition)

        # Seeded: unseeded, the monodromy decomposition occasionally finds only one
        # of the two 1-dimensional components counted below.
        N3 = solve(
            F,
            IrreducibleDecomposition(; trace_tol = 1.0e-5); seed = UInt32(0x1234),
        )
        @test isa(N3, NumericalIrreducibleDecomposition)

        # number of components
        C = irreducible_components(N3)
        @test length(C) == 11
        @test issorted(dim.(C); rev = true)
        @test length(irreducible_components(N3; dims = [1, 2])) == 3
        @test length(irreducible_components(N3; dims = [1])) == 2
        @test isempty(irreducible_components(N3; dims = Int[]))
        @test decomposed_dims(N3) == [2, 1, 0]
        W1 = witness_set(N3, 1)
        @test dim(W1) == 1
        @test degree(W1) == sum(degree, irreducible_components(N3; dims = [1]))
        @test irreducibility(W1) == Irreducibility.UNKNOWN
        @test irreducibility(witness_set(N3, 2)) == Irreducibility.IRREDUCIBLE
        @test_throws ArgumentError witness_set(N3, 3)

        # max_codim = 1
        N4 = solve(solve(F, Regeneration(; max_codim = 1)), IrreducibleDecomposition())
        @test isa(N4, NumericalIrreducibleDecomposition)
    end

    @testset "rational systems" begin
        @var x y z
        g = System([x^2 + y^2 - z, x / (y - 1) + y + z - 1]; variables = [x, y, z])
        N = solve(g, IrreducibleDecomposition())
        W = only(irreducible_components(N))
        @test degree(W) == 4
        @test return_code(membership(W, randn(3))) == MembershipCode.NOT_MEMBER
        @test return_code(membership(W, solutions(W)[1])) == MembershipCode.MEMBER
        U = intersect(W, System([x + (y + z - 1) * (y - 1)]; variables = [x, y, z]))
        @test degree(only(U)) == 4
        V = intersect(W, System([x * y^3 - z^4 + x^3 - 8]; variables = [x, y, z]))
        @test degree(only(V)) == 16

        # A numerator and a denominator sharing a structural factor: the zero of
        # the numerator at `r = 1` is a pole of the equation, not a point of its
        # variety, so it must not enter the witness superset.
        @var r s
        H = System([(r^2 - 1) / (r - 1) + s, r * s - 2]; variables = [r, s])
        R = solve(H, Regeneration(); show_progress = false)
        @test degree.(R) == [2]
        @test all(pt -> abs(pt[1] * pt[2] - 2) < 1.0e-8, solutions(first(R)))
        @test all(pt -> abs(pt[1] + 1 + pt[2]) < 1.0e-8, solutions(first(R)))

        # A zero sitting close to a pole is still a zero: `(r - ε)/r` vanishes at
        # `r = ε`, a full `ε` away from the denominator variety.
        for ε in (1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8)
            Hε = System([(r - ε) / r]; variables = [r, s])
            @test degree.(solve(Hε, Regeneration(); show_progress = false)) == [1]
        end
        # A shared zero leaves nothing behind: only `r = -1` survives here.
        @test degree.(
            solve(
                System([(r^2 - 1) / (r - 1)]; variables = [r, s]),
                Regeneration(); show_progress = false,
            )
        ) == [1]

        # Which numerator zeros are poles is a property of the variety, so
        # rescaling an equation or its denominator may not change the answer.
        for k in (1.0e-4, 1.0e4, 1.0e8)
            Hk = System(
                [k * ((r^2 - 1) / (r - 1) + s), r * s - 2]; variables = [r, s]
            )
            @test degree.(solve(Hk, Regeneration(); show_progress = false)) == [2]
            Hd = System(
                [(r^2 - 1) / (k * (r - 1)) + s, r * s - 2]; variables = [r, s]
            )
            @test degree.(solve(Hd, Regeneration(); show_progress = false)) == [2]
        end

        # A hypersurface in variables the witness set does not have is rejected.
        @polyvar a b
        Wp = solve(System([a^2 + b^2 - 1]), Witness(; dim = 1); show_progress = false)
        @test_throws ArgumentError intersect(Wp, System([x + y]; variables = [x, y]))
    end

    @testset "equation scaling" begin
        # Multiplying an equation by a constant leaves its variety, and so the witness
        # superset, alone in either front-end.
        @polyvar u v
        @var p q
        for k in (1.0e-8, 1.0e-4, 1.0, 1.0e4, 1.0e12)
            @test degree.(
                solve(
                    System([k * (u + 1 + v), u * v - 2]),
                    Regeneration(); show_progress = false,
                )
            ) == [2]
            @test degree.(
                solve(
                    System([k * (p + 1 + q), p * q - 2]; variables = [p, q]),
                    Regeneration(); show_progress = false,
                )
            ) == [2]
        end
    end

    @testset "a large circle is one component" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1.0e10]; variables = [x, y])
        N = solve(F, IrreducibleDecomposition(); seed = UInt32(3), show_progress = false)
        @test degree.(irreducible_components(N; dims = [1])) == [2]
    end

    @testset "a path jump does not join two components" begin
        @polyvar x y
        F = System([(x^2 + y^2 - 1) * (x^2 + y^2 - 1.02)]; variables = [x, y])
        tracker_options = TrackerOptions(; a = 0.9, β_τ = 3.0)
        for s in UInt32.(1:10)
            N = solve(
                F, IrreducibleDecomposition(; tracker_options);
                seed = s, show_progress = false,
            )
            @test all(V -> degree(V) == 2, irreducible_components(N; dims = [1]))
        end
    end

    @testset "a path jump does not join two components of 18 points" begin
        @polyvar x y
        F = System([(x^10 + y^10 - 1) * (x^8 + y^8 - 1.02)]; variables = [x, y])
        tracker_options = TrackerOptions(; a = 0.9, β_τ = 3.0)
        for s in UInt32.(2:9)
            N = solve(
                F, IrreducibleDecomposition(; tracker_options);
                seed = s, show_progress = false,
            )
            @test sort(degree.(irreducible_components(N; dims = [1]))) == [8, 10]
        end
    end

    @testset "three components in coordinates with linear relations" begin
        @polyvar x y z w
        tracker_options = TrackerOptions(; a = 0.9, β_τ = 3.0)
        for (f, s) in (
                ((x^3 + y^3 - 1 + x * y) * (x^4 + y^4 - 2 + x * y^2) * (x^2 + 3y^2 - 1), 9),
                ((x^4 + y^4 - 1) * (x^3 + y^3 - 1.02) * (x^2 + y^2 - 1.04), 1),
            )
            F = System([f, z - x - y, w - x + 2y]; variables = [x, y, z, w])
            N = solve(F, IrreducibleDecomposition(; tracker_options); seed = UInt32(s), show_progress = false)
            @test sort(degree.(irreducible_components(N; dims = [1]))) == [2, 3, 4]
        end
    end

    @testset "three components of 24 points under a loose tracker" begin
        @polyvar x y
        F = System(
            [(x^10 + y^10 - 1) * (x^8 + y^8 - 1.02) * (x^6 + y^6 - 1.04)]; variables = [x, y],
        )
        tracker_options = TrackerOptions(; a = 0.9, β_τ = 3.0)
        N = solve(F, IrreducibleDecomposition(; tracker_options); seed = UInt32(1), show_progress = false)
        @test sort(degree.(irreducible_components(N; dims = [1]))) == [6, 8, 10]
    end

    @testset "a nearly flat curve is one component" begin
        @polyvar x y
        F = System([y - 1.0e-12 * x^3]; variables = [x, y])
        for s in UInt32.(1:8)
            N = solve(F, IrreducibleDecomposition(); seed = s, show_progress = false)
            @test degree.(irreducible_components(N; dims = [1])) == [3]
        end
    end

    @testset "a double point is reported, not dropped" begin
        @polyvar x y
        F = System([y - x^2, y]; variables = [x, y])
        N = solve(F, IrreducibleDecomposition(); seed = UInt32(3), show_progress = false)
        @test return_code(N) != DecompositionCode.COMPLETE
        # A singular junk endpoint on the line `x = 0`, whose accuracy the clamp leaves
        # unknown, is placed on the line rather than counted lost.
        G = System([x * (y - x^2), x * (y - 1)]; variables = [x, y])
        for s in UInt32.(1:5)
            M = solve(G, IrreducibleDecomposition(); seed = s, show_progress = false)
            @test return_code(M) == DecompositionCode.COMPLETE
        end
    end

    @testset "intersect with a hypersurface" begin
        # The hypersurface lives in the ambient space of the witness set and may leave
        # variables out. A homogeneous one is sliced affinely like any other.
        @polyvar x1 x2 x3 x4
        Wp = solve(System([x1^2 + x2^2 + x3^2 - 4]), Witness(; dim = 2); show_progress = false)
        X = [x1, x2, x3]
        @test degree(only(intersect(Wp, System([x1^2 - x2^2 - 1]; variables = X); show_progress = false))) == 4
        @test degree(only(intersect(Wp, System([x1^2 - x2^2]; variables = X); show_progress = false))) == 4

        @var y1 y2 y3
        We = solve(
            System([y1^2 + y2^2 + y3^2 - 4]; variables = [y1, y2, y3]),
            Witness(; dim = 2); show_progress = false,
        )
        Y = [y1, y2, y3]
        @test degree(only(intersect(We, System([y1^2 - y2^2 - 1]; variables = Y); show_progress = false))) == 4
        @test degree(only(intersect(We, System([y1^2 - y2^2]; variables = Y); show_progress = false))) == 4

        message(V, W = We) = sprint(showerror, (@test_throws ArgumentError intersect(W, V; show_progress = false)).value)
        @test occursin("same order", message(System([x1^2 - x4^2])))
        @test occursin("same order", message(System([y1^2 - y2^2]; variables = [y2, y1, y3])))
        @test degree(only(intersect(We, System([y1, y2]; variables = Y); show_progress = false))) == 2
        cone = solve(System([y1^2 + y2^2 - y3^2]; variables = Y), Witness(; dim = 1); show_progress = false)
        @test occursin("projective", message(System([y1 - 1]; variables = Y), cone))
    end

    @testset "Hypersurface of degree 5" begin
        @polyvar x[1:4]
        f = rand_poly(ComplexF64, x, 5)
        Hyp = System([f]; variables = x)

        N_Hyp = solve(Hyp, IrreducibleDecomposition())
        @test degree.(irreducible_components(N_Hyp)) == [5]
        @test length(irreducible_components(N_Hyp)) == 1
    end

    @testset "Curve of degree 6" begin
        @polyvar x[1:3]
        f = rand_poly(ComplexF64, x, 2)
        g = rand_poly(ComplexF64, x, 3)
        Curve = System([f, g]; variables = x)

        N_Curve = solve(Curve, IrreducibleDecomposition())
        @test degree.(irreducible_components(N_Curve)) == [6]
        @test length(irreducible_components(N_Curve)) == 1
    end

    @testset "Homogeneous systems" begin
        @polyvar x[1:4]
        a = x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2
        b = x[1]^3 + x[2]^3 + 2x[3]^3 + 3x[4]^3
        c = x[1]^4 + 2x[2]^4 + 4x[3]^4 - x[4]^4
        # V(a*c, b*c) = V(c) ∪ V(a, b): a quartic surface and a degree-6 curve
        # in P³. Homogeneous input is regenerated projectively, so the witness
        # sets are cut by linear (not affine) subspaces.
        G = System([a * c, b * c]; variables = x)
        N = solve(G, IrreducibleDecomposition(); seed = 0x00000078)
        @test degree.(irreducible_components(N)) == [4, 6]
        W1, W2 = irreducible_components(N)
        @test all(W -> is_linear(subspace(W)), [W1, W2])
        # Every rescaling of a point of a projective component is a member. The
        # slice through a rescaled witness point of the curve shares a plane
        # with the witness slice, so the membership homotopy follows a geodesic
        # with vanishing principal angles.
        scales = (2.0 + 1.0im, 1.0, 1.0e-8, 1.0e8, 1.0e-8im, -3.7e5 + 2.0e5im)
        for seed in (0x00000002, 0x00000005), W in (W1, W2), q in solutions(W)
            @test all(m -> return_code(m) == MembershipCode.MEMBER, membership(W, [s .* q for s in scales]; seed = seed, show_progress = false))
            @test all(s -> return_code(membership(W, s .* q; seed = seed, show_progress = false)) == MembershipCode.MEMBER, scales)
        end
        # A generic point of the quartic surface is not on the sextic curve,
        # at any scale.
        p = first(solutions(W1))
        @test !any(m -> return_code(m) == MembershipCode.MEMBER, membership(W2, [s .* p for s in scales]; seed = 0x00000002, show_progress = false))

        # `EquationSorting.RANDOMIZED` combines equations of different degrees,
        # which does not stay homogeneous.
        @test_throws ArgumentError solve(
            G,
            Regeneration(; equation_sorting = EquationSorting.RANDOMIZED); show_progress = false,
        )
    end

    @testset "randomization" begin
        @polyvar x y z
        # A degree-2 and a degree-3 surface meeting in a degree-6 curve. The
        # random upper-triangular combination leaves V(f, g) unchanged.
        f = rand_poly(ComplexF64, [x, y, z], 2)
        g = rand_poly(ComplexF64, [x, y, z], 3)
        N = solve(
            solve(
                System([f, g]; variables = [x, y, z]),
                Regeneration(; equation_sorting = EquationSorting.RANDOMIZED),
            ),
            IrreducibleDecomposition(),
        )
        @test degree.(irreducible_components(N)) == [6]
        @test length(irreducible_components(N)) == 1
    end

    @testset "Overdetermined Test" begin
        @polyvar x y z
        TwistedCubicSphere =
            System([x * z - y^2, y - z^2, x - y * z, rand_poly(ComplexF64, [x, y, z], 1)])

        N_TwistedCubicSphere = solve(TwistedCubicSphere, IrreducibleDecomposition())
        @test degree.(irreducible_components(N_TwistedCubicSphere)) == [1, 1, 1]
        @test length(irreducible_components(N_TwistedCubicSphere)) == 3
    end

    @testset "Three Lines" begin
        @polyvar x y z
        f = x * z + y
        g = y * z + x
        ThreeLines = System([f, g]; variables = [x, y, z])

        N_ThreeLines = solve(ThreeLines, IrreducibleDecomposition())
        @test degree.(irreducible_components(N_ThreeLines)) == [1, 1, 1]
        @test length(irreducible_components(N_ThreeLines)) == 3
    end
end
