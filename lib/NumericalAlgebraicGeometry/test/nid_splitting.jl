using Test, Random
using HomotopyContinuation, NumericalAlgebraicGeometry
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
        IrreducibleDecomposition(; max_iters = 0, warning = false); executor = SerialExecutor(), seed = UInt32(0x92),
    )
    @test N isa NumericalIrreducibleDecomposition
    all_sets = witness_sets(N)
    @test all(
        Wi -> irreducibility(Wi) == Irreducibility.UNKNOWN,
        Iterators.flatten(values(all_sets)),
    )
    @test sum(degree, Iterators.flatten(values(all_sets)); init = 0) == degree(W)
    @test isempty(irreducible_components(N))
    @test ncomponents(N) == 0
    @test isempty(degrees(N))
    @test sum(degree, Iterators.flatten(values(unresolved_witness_sets(N))); init = 0) == degree(W)
    @test unresolved_degree(N) == degree(W)
    @test occursin("unresolved", sprint(show, N))
end

@testset "IrreducibleDecomposition tracks with its tracker options" begin
    @polyvar x y
    F = System([x * y]; variables = [x, y])
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    W = WitnessSet(F, L, [ComplexF64[1, 0], ComplexF64[0, 1]])
    decompose(max_steps) = solve(
        W,
        IrreducibleDecomposition(; tracker_options = TrackerOptions(; max_steps), warning = false); executor = SerialExecutor(), seed = UInt32(0x92),
    )
    @test unresolved_degree(decompose(10_000)) == 0
    @test return_code(decompose(10_000)) == DecompositionCode.COMPLETE
    # A loop that may take a single step never closes, so nothing is resolved.
    starved = decompose(1)
    @test unresolved_degree(starved) == degree(W)
    @test return_code(starved) == DecompositionCode.INCONCLUSIVE
    @test return_code(starved; dims = [0]) == DecompositionCode.COMPLETE
    @test occursin("INCONCLUSIVE", sprint(show, starved))
end

@testset "a superset short of a point fails its trace test" begin
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    W = solve(F, Witness(); executor = SerialExecutor(), seed = UInt32(0x92), show_progress = false)
    half = WitnessSet(F, subspace(W), solutions(W)[1:1])
    for seed in (UInt32(0x92), UInt32.(1:20)...)
        N = solve(half, IrreducibleDecomposition(; warning = false); executor = SerialExecutor(), seed = seed)
        @test return_code(N) == DecompositionCode.INCOMPLETE
    end
    @test return_code(solve(W, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(0x92))) ==
        DecompositionCode.COMPLETE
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
    @test all(V -> degree(V) > 0, Iterators.flatten(values(witness_sets(N))))
    @test unresolved_degree(N) == 0
    @test statistics(N).inconclusive_queries == 2
    @test statistics(N).lost_paths == 1
end
