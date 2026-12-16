using Test, Random
using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry
using MonodromyHomotopy: incomplete_tol, trace_tol
using NumericalAlgebraicGeometry: DecompositionCode, NumericalIrreducibleDecomposition,
    WitnessSetCode, unresolved_witness_sets
using DynamicPolynomials: @polyvar
import MultivariatePolynomials as MP

function rand_poly(T, vars, d; homogeneous = false)
    monos = homogeneous ? MP.monomials(vars, d) : MP.monomials(vars, 0:d)
    return sum(randn(T) * m for m in monos)
end
rand_poly(vars, d; homogeneous = false) = rand_poly(Float64, vars, d; homogeneous = homogeneous)


@testset "NID preserves unresolved witness points" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    # Exact complete witness set of V(xy): x + y = 1 meets the two
    # irreducible lines at (1,0) and (0,1).
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1]])
    @test degree(W) == 2

    N = solve(
        W,
        IrreducibleDecomposition(; max_iters = 0); executor = SerialExecutor(), seed = UInt32(0x92),
    )
    @test N isa NumericalIrreducibleDecomposition
    @test isempty(irreducible_components(N))
    @test sum(degree, unresolved_witness_sets(N); init = 0) == degree(W)
    @test irreducibility(witness_set(N, 1)) == Irreducibility.UNKNOWN
    @test degree(witness_set(N, 1)) == degree(W)
    @test occursin("unresolved", sprint(show, N))
end

@testset "an input point rejected as a start counts as lost" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    # Off V(xy), and Newton's method on the slice stalls at it.
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1], ComplexF64[0.5, 0.5]])
    N = solve(W, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x92))
    @test statistics(N).lost_paths == 1
    @test return_code(N) == DecompositionCode.INCONCLUSIVE
end

@testset "IrreducibleDecomposition tracks with its tracker options" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1]])
    decompose(max_steps) = solve(
        W,
        IrreducibleDecomposition(; tracker_options = TrackerOptions(; max_steps)); executor = SerialExecutor(), seed = UInt32(0x92),
    )
    @test sum(degree, unresolved_witness_sets(decompose(10_000)); init = 0) == 0
    @test return_code(decompose(10_000)) == DecompositionCode.COMPLETE
    # A loop that may take a single step never closes, so nothing is resolved.
    starved = decompose(1)
    @test sum(degree, unresolved_witness_sets(starved); init = 0) == degree(W)
    @test return_code(starved) == DecompositionCode.INCONCLUSIVE
    @test return_code(starved; dims = [0]) == DecompositionCode.COMPLETE
    @test occursin("INCONCLUSIVE", sprint(show, starved))
end

@testset "a superset short of a point fails its trace test" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    W = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x92), show_progress = false)
    half = WitnessSet(F, subspace(W), solutions(W)[1:1])
    for seed in (UInt32(0x92), UInt32.(1:20)...)
        N = solve(half, IrreducibleDecomposition(); executor = SerialExecutor(), seed = seed)
        @test return_code(N) == DecompositionCode.INCOMPLETE
    end
    @test return_code(solve(W, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x92))) ==
        DecompositionCode.COMPLETE
end

@testset "lost paths keep a decomposition from being complete" begin
    @polyvar x y
    opts = (; seed = UInt32(3), show_progress = false)
    verdict(F) = return_code(solve(F, IrreducibleDecomposition(); opts...))
    # A double line has no witness points, and a double point is no witness point.
    @test verdict(System([(x - 1)^2]; variables = [x, y])) == DecompositionCode.INCONCLUSIVE
    @test verdict(System([(x - 1)^2 * (x - 2), y - 1]; variables = [x, y])) ==
        DecompositionCode.INCONCLUSIVE
    @test verdict(System([(x - 2) * (x - 3), y - 1]; variables = [x, y])) ==
        DecompositionCode.COMPLETE
    @test verdict(System([(x - 1) * y]; variables = [x, y])) == DecompositionCode.COMPLETE
end

@testset "inaccurate input points are refined before they are compared" begin
    @polyvar x y
    F = System([(x^2 + y^2 - 5) * (x - y - 1)]; variables = [x, y])
    W = solve(F, Witness(; dim = 1); seed = UInt32(3), show_progress = false)
    P = [p .+ 1.0e-7 for p in solutions(W)]
    N = solve(WitnessSet(F, subspace(W), P), IrreducibleDecomposition(); seed = UInt32(3), show_progress = false)
    @test return_code(N) == DecompositionCode.COMPLETE
    @test sort(degree.(irreducible_components(N; dims = [1]))) == [1, 2]
end

@testset "the decomposition's trace thresholds" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    N = solve(F, IrreducibleDecomposition(; trace_tol = 1.0e-9); seed = UInt32(3), show_progress = false)
    @test trace_tol(N) == 1.0e-9
    @test incomplete_tol(N) == 1.0e-6
    @test_throws ArgumentError IrreducibleDecomposition(; trace_tol = 1.0e-4, incomplete_tol = 1.0e-5)
end

@testset "inconclusive queries alone add no empty witness set" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(
        F, L, [ComplexF64[1, 0], ComplexF64[0, 1]]; inconclusive_queries = 2, lost_paths = 1,
    )
    @test statistics(W) ==
        (; lost_paths = 1, inconclusive_queries = 2, from_run = false, seed = UInt32(0))
    N = solve(W, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x92))
    @test all(V -> degree(V) > 0, irreducible_components(N))
    @test isempty(unresolved_witness_sets(N))
    @test statistics(N).inconclusive_queries == 2
    @test statistics(N).lost_paths == 1

    # An incomplete user-supplied witness set decomposes as INCOMPLETE and its
    # assembled witness_set(N, 1) does not claim WitnessSetCode.SUCCESS.
    F_circ = System([x^2 + y^2 - 1]; variables = [x, y])
    W_inc = WitnessSet(F_circ, AffineSubspace(ComplexF64[1 0], ComplexF64[0]), [ComplexF64[0, 1]])
    N_inc = solve(W_inc, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(1))
    @test return_code(N_inc) != DecompositionCode.COMPLETE
    @test return_code(witness_set(N_inc, 1)) != WitnessSetCode.SUCCESS
end

@testset "degree-1 fast path and mixed-degree trace precheck" begin
    @polyvar x y
    circle = x^2 + y^2 - 1
    cubic = y - x^3 + 2x - 1
    line1 = x - 2y
    line2 = x + y - 3

    # Mixed degree-1 and higher-degree components resolve cleanly and deterministically.
    F_lc = System([line1 * line2 * circle]; variables = [x, y])
    W_lc = solve(F_lc, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x5be0f3a1), show_progress = false)
    N1 = solve(W_lc, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x5be0f3a1), show_progress = false)
    N2 = solve(W_lc, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x5be0f3a1), show_progress = false)
    @test return_code(N1) == DecompositionCode.COMPLETE
    @test isempty(unresolved_witness_sets(N1))
    @test sort(degree.(irreducible_components(N1; dims = [1]))) == [1, 1, 2]
    @test degree.(irreducible_components(N1)) == degree.(irreducible_components(N2))

    # Two higher-degree components split in a single iteration via cached traces and
    # combinatorial orbit unions.
    F_cc = System([circle * cubic]; variables = [x, y])
    W_cc = solve(F_cc, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(0x2d4c1a73), show_progress = false)
    N_cc = solve(
        W_cc, IrreducibleDecomposition(; max_iters = 1);
        executor = SerialExecutor(), seed = UInt32(0x2d4c1a73), show_progress = false,
    )
    @test return_code(N_cc) == DecompositionCode.COMPLETE
    @test isempty(unresolved_witness_sets(N_cc))
    @test sort(degree.(irreducible_components(N_cc; dims = [1]))) == [2, 3]

    # An incomplete witness set of a mixed-degree system is flagged INCOMPLETE.
    W_cc_partial = WitnessSet(F_cc, subspace(W_cc), solutions(W_cc)[1:3])
    N_partial = solve(
        W_cc_partial, IrreducibleDecomposition();
        executor = SerialExecutor(), seed = UInt32(0x2d4c1a73), show_progress = false,
    )
    @test return_code(N_partial) == DecompositionCode.INCOMPLETE

    # A single point on a nearly flat higher-degree curve is not mistaken for a
    # degree-1 component by the degree-1 fast path.
    F_flat = System([y - 1.0e-12 * x^3]; variables = [x, y])
    W_flat = solve(F_flat, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(7), show_progress = false)
    W_flat_one = WitnessSet(F_flat, subspace(W_flat), solutions(W_flat)[1:1])
    N_flat = solve(
        W_flat_one, IrreducibleDecomposition();
        executor = SerialExecutor(), seed = UInt32(7), show_progress = false,
    )
    @test return_code(N_flat) == DecompositionCode.INCOMPLETE
    @test all(V -> degree(V) == 3, irreducible_components(N_flat; dims = [1]))

    # Regeneration with trace precheck fills up degree-1 and higher-degree components
    # cleanly without stopping.
    @polyvar u v w
    F_sp = System(
        [(u^2 + v^2 + w^2 - 1) * (u - 0.5), (u^2 + v^2 + w^2 - 1) * (v - 0.5)];
        variables = [u, v, w],
    )
    N_sp = solve(F_sp, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
    @test return_code(N_sp) == DecompositionCode.COMPLETE
    @test statistics(N_sp).stopped_fillups == 0
    @test degree.(irreducible_components(N_sp; dims = [2])) == [2]
    @test degree.(irreducible_components(N_sp; dims = [1])) == [1]
end
