using Test
using HomotopyContinuation:
    @polyvar, System, Monodromy, with_monodromy_solver, add_endpoint!, SerialExecutor, ThreadedExecutor,
    solve, solutions, nsolutions, results, is_singular, Singularity,
    winding_number, slice, base_point, AffineSubspace, PathResult, PathCode,
    SubspaceCoords, statistics,
    return_code, MonodromyCode,
    accuracy, residual, condition_jacobian, path_results, TrackerOptions
using Random: Random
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

    @testset "a certified endpoint is not singular" begin
        # A path that stopped 1e-7 short of the solution with a winding number
        # and an ill-conditioned Jacobian, and was therefore reported singular:
        # certification decides the point is a simple solution, so it is accepted
        # and stored as non-singular.
        singular_endpoint = PathResult(
            PathCode.SUCCESS, ComplexF64[1.0 + 1.0e-7], 0.0, 1.0e-6, 1.0,
            1.0e-6, 3.2e-7, 1.0e10, 2, true, 0, 0, 0, false, ComplexF64[1.0], 0.0, 1,
            ComplexF64[1.0], Float64[], 1,
        )
        with_monodromy_solver(
            F, p, Monodromy(; duplicate_check = CertifiedDuplicates()).options,
            TrackerOptions(), Random.default_rng(), Vector{ComplexF64}[],
        ) do MS
            id, added, accepted = add_endpoint!(MS, singular_endpoint, 1)
            @test added
            @test id == 1
            @test !is_singular(accepted)
            # The winding number describes the path, so it survives.
            @test winding_number(accepted) == 2
            @test residual(accepted) < 1.0e-12 < residual(singular_endpoint)
            @test accuracy(accepted) < 1.0e-12 < accuracy(singular_endpoint)
            @test condition_jacobian(accepted) <
                1.0e3 < condition_jacobian(singular_endpoint)
            # The same point is now a certified duplicate, not a second solution.
            _, added_again, _ = add_endpoint!(MS, singular_endpoint, 2)
            @test !added_again
            @test MS.statistics.certified_duplicates[] == 1
            return nothing
        end

        # A point that is no solution certifies as neither, and is discarded.
        # Refinement is off: Newton would pull it onto a solution first.
        far_off = PathResult(
            PathCode.SUCCESS, ComplexF64[100.0], 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 1, false, 0, 0, 0, false, ComplexF64[100.0], 0.0, 2,
            ComplexF64[100.0], Float64[], 1,
        )
        with_monodromy_solver(
            F, p,
            Monodromy(; duplicate_check = CertifiedDuplicates(; refine = false)).options,
            TrackerOptions(), Random.default_rng(), Vector{ComplexF64}[],
        ) do MS_raw
            id_far, added_far, _ = add_endpoint!(MS_raw, far_off, 1)
            @test !added_far
            @test id_far == 0
            @test MS_raw.statistics.uncertified_discards[] == 1
            return nothing
        end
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
