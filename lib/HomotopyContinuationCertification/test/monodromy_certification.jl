using Test
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore:
    System, SerialExecutor, ThreadedExecutor,
    solve, solutions, nsolutions, results, Singularity,
    slice, AffineSubspace,
    SubspaceCoords, statistics,
    return_code,
    residual, path_results
using MonodromyHomotopy:
    Monodromy, MonodromyCode, base_point,
    monodromy_certified_solutions, monodromy_certify_candidate, monodromy_file_certified!,
    monodromy_certified_endpoint, AddSolutionCode
using HomotopyContinuationCertification:
    Certification, CertificationCache, CertifiedDuplicates, DistinctCertifiedSolutions,
    certify
using DynamicPolynomials: differentiate

# The toric ED fixture and its group action are shared with the core suite.
include(joinpath(@__DIR__, "..", "..", "..", "test", "helpers", "test_systems.jl"))

# ─────────────────────────────────────────────────────────────────────────────
# `duplicate_check = CertifiedDuplicates()`: a monodromy endpoint is kept only if it
# certifies as a solution distinct from every solution found so far, and what is
# stored is the midpoint of its certified interval.
# ─────────────────────────────────────────────────────────────────────────────

certified(base...; kwargs...) = Monodromy(
    base...; duplicate_check = CertifiedDuplicates(), max_loops_no_progress = 20, kwargs...,
)

@testset "certified duplicate checks" begin
    @polyvar x a
    F = System([x^2 - a]; variables = [x], parameters = [a])
    p = [1.0 + 0im]

    for (exec, starts) in (
            (SerialExecutor(), [[1.0 + 0im], [1.0 + 0im], [-1.0 + 0im], [-1.0 + 0im]]),
            (ThreadedExecutor(), [[1.0 + 0im]]),
        )
        r = solve(
            F, certified(starts, p; target_solutions_count = 2);
            executor = exec, seed = 0x0dc1, show_progress = false,
        )
        cert = certify(F, r, Certification(); executor = SerialExecutor(), show_progress = false)
        @test return_code(r) == MonodromyCode.SUCCESS
        @test statistics(r).certified_check
        @test nsolutions(r) == 2
        @test length(solutions(r)) == nsolutions(r)
        @test nsolutions(r; singularity = Singularity.ANY) == length(results(r))
        # Every certified endpoint counts, the duplicates of a solution included.
        @test nsolutions(r; singularity = Singularity.ANY) + statistics(r).certified_duplicates >= nsolutions(r)
        @test statistics(r).discarded_uncertified == 0
        @test nsolutions(cert) == nsolutions(r)
        # Every stored endpoint is the midpoint of a certified interval, and its
        # diagnostics were measured there.
        @test all(s -> abs(s[1]^2 - 1) < 1.0e-12, solutions(r))
        @test all(pr -> residual(pr) < 1.0e-12, path_results(r))
    end

    @testset "heuristic route is unchanged" begin
        r = solve(
            F, Monodromy([[1.0 + 0im]], p; target_solutions_count = 2); executor = SerialExecutor(), seed = 0x0dc2, show_progress = false,
        )
        @test !statistics(r).certified_check
        @test nsolutions(r) == 2
        @test statistics(r).discarded_uncertified == 0
        @test statistics(r).certification_attempts == 0
    end

    @testset "a certified endpoint is the refined solution" begin
        # A point 1e-7 short of a simple root, which a path would report singular
        # from its winding number and conditioning: certification files it as new
        # and stores the refined midpoint, at which the solution is well conditioned.
        store = monodromy_certified_solutions(F, p, CertifiedDuplicates())
        near = ComplexF64[1.0 + 1.0e-7]
        candidate = monodromy_certify_candidate(store, near)
        @test monodromy_file_certified!(store, candidate, 1) == (AddSolutionCode.NEW, 1)
        endpoint = monodromy_certified_endpoint(store, candidate)
        @test abs(only(endpoint.solution) - 1) < 1.0e-12
        @test endpoint.residual < 1.0e-12
        @test endpoint.accuracy < 1.0e-12
        @test endpoint.condition < 1.0e3
        # The same point is now a certified duplicate of the stored solution.
        again = monodromy_certify_candidate(store, near)
        @test monodromy_file_certified!(store, again, 2) == (AddSolutionCode.DUPLICATE, 1)

        # A point that is no solution certifies as neither. Refinement is off:
        # Newton would pull it onto a solution first.
        raw = monodromy_certified_solutions(F, p, CertifiedDuplicates(; refine = false))
        far = monodromy_certify_candidate(raw, ComplexF64[100.0])
        @test first(monodromy_file_certified!(raw, far, 1)) == AddSolutionCode.INCONCLUSIVE
    end

    @testset "equivalence classes" begin
        # The ED discriminant of the twisted cubic: 21 solutions in 7 orbits of
        # the cube roots of unity acting on the first two coordinates.
        toric, _ = toric_ed_system()
        r = solve(
            toric,
            certified(;
                group_actions = toric_ed_roots_of_unity, target_solutions_count = 7,
            ); executor = SerialExecutor(), seed = 0x2f7c1a05, show_progress = false,
        )
        @test return_code(r) == MonodromyCode.SUCCESS
        @test nsolutions(r) == 7
        @test length(solutions(r)) == nsolutions(r)
        @test nsolutions(r; singularity = Singularity.ANY) + statistics(r).certified_duplicates == 7
    end

    # Both subspace regimes: the solutions are certified in ambient coordinates,
    # which is where the run reports them whichever regime tracked them.
    @testset "linear subspace (intrinsic = $intrinsic)" for intrinsic in (false, true)
        @polyvar z[1:2]
        G = System([z[1]^2 + z[2]^2 - 1]; variables = z)
        L = AffineSubspace([1.0 + 0im 0.0 + 0im], [0.0 + 0im])
        r = solve(
            G,
            certified(
                [[0.0 + 0im, 1.0 + 0im], [0.0 + 0im, -1.0 + 0im]], L;
                target_solutions_count = 2,
                coords = intrinsic ? SubspaceCoords.INTRINSIC :
                    SubspaceCoords.EXTRINSIC,
            ); executor = SerialExecutor(), seed = 0x0dc3, show_progress = false,
        )
        sliced = certify(
            System(slice(G, base_point(r))), solutions(r),
            Certification(); executor = SerialExecutor(), show_progress = false,
        )
        @test return_code(r) == MonodromyCode.SUCCESS
        @test nsolutions(r) == 2
        @test nsolutions(r; singularity = Singularity.ANY) + statistics(r).certified_duplicates == 2
        @test nsolutions(sliced) == 2
        wrong_cache = CertificationCache(System([z[1] - 1, z[2] - 1]; variables = z))
        @test_throws ArgumentError certify(r; cache = wrong_cache, show_progress = false)
        d1 = DistinctCertifiedSolutions(System(slice(G, base_point(r))))
        d2 = DistinctCertifiedSolutions(System([z[1] - 1, z[2] - 1]; variables = z))
        @test_throws ArgumentError merge!(d1, d2)
    end

end
