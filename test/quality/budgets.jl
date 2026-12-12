# Allocation and streaming budgets for retargeting, sweep steps, and
# `ResultIterator` (#24 / #34).
#
# Every measurement runs inside a typed function after warmup so testset-scope
# boxing is not charged to the measured call. Each budget is a property, exact
# zero or a comparison between two measurements of the same run, never a byte
# count.

using Test
using DynamicPolynomials: @polyvar
using Random: MersenneTwister
using HomotopyContinuation
using HomotopyContinuation: start_parameters!, target_parameters!, init

alloc_start_parameters(H, p) = @allocated start_parameters!(H, p)
alloc_target_parameters(H, q) = @allocated target_parameters!(H, q)
alloc_set_parameters(H, p, q) = @allocated set_parameters!(H, p => q)

function retarget_and_track!(tracker, H, p, q, x)
    set_parameters!(H, p => q)
    return track!(tracker, x)
end

alloc_retarget_and_track(tracker, H, p, q, x) =
    @allocated retarget_and_track!(tracker, H, p, q, x)

alloc_iterate_first(ri) = @allocated iterate(ri)
alloc_iterate_next(ri, st) = @allocated iterate(ri, st)
alloc_sweep(F, alg) = @allocated solve(F, alg; executor = SerialExecutor())

@testset "Retargeting, sweep-step, and ResultIterator budgets" begin
    @polyvar x y a b c
    F = System(
        [x^2 + y^2 - a, b * x + c * y - 1];
        variables = [x, y], parameters = [a, b, c],
    )
    rng = MersenneTwister(0x2401)
    p0 = randn(rng, ComplexF64, 3)
    p1 = randn(rng, ComplexF64, 3)
    p2 = randn(rng, ComplexF64, 3)
    starts = solutions(
        solve(fix_parameters(F, p0), TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
    )
    x0 = starts[1]

    @testset "Parameter homotopy retargeting (zero allocations)" begin
        H = ParameterHomotopy(F, p0 => p1)
        H_chart = on_affine_chart(H, randn(rng, ComplexF64, 2))

        alloc_start_parameters(H, p2)
        alloc_target_parameters(H, p2)
        alloc_set_parameters(H, p0, p1)
        alloc_start_parameters(H_chart, p2)
        alloc_target_parameters(H_chart, p2)
        alloc_set_parameters(H_chart, p0, p1)

        @test alloc_start_parameters(H, p2) == 0
        @test alloc_target_parameters(H, p2) == 0
        @test alloc_set_parameters(H, p0, p1) == 0
        @test alloc_start_parameters(H_chart, p2) == 0
        @test alloc_target_parameters(H_chart, p2) == 0
        @test alloc_set_parameters(H_chart, p0, p1) == 0
    end

    @testset "Retarget + track! single sweep step" begin
        H = ParameterHomotopy(F, p0 => p1)
        tr = Tracker(H)
        eg = EndgameTracker(H)

        retarget_and_track!(tr, H, p0, p1, x0)
        retarget_and_track!(eg, H, p0, p1, x0)

        a_tr = alloc_retarget_and_track(tr, H, p0, p2, x0)
        a_eg = alloc_retarget_and_track(eg, H, p0, p2, x0)
        @test a_tr == 0
        @test a_eg == 0
    end

    @testset "ParameterSweep marginal per-target allocation budget" begin
        targets1 = [p1]
        targets10 = [randn(rng, ComplexF64, 3) for _ in 1:10]
        alg1 = ParameterSweep(starts, p0 => targets1)
        alg10 = ParameterSweep(starts, p0 => targets10)

        alloc_sweep(F, alg1)
        alloc_sweep(F, alg10)

        a1 = alloc_sweep(F, alg1)
        a10 = alloc_sweep(F, alg10)
        marginal = div(a10 - a1, 9)
        # A worker rebuilt for every target would make a target cost at least the setup.
        @test marginal < a1 - marginal
    end

    @testset "Subspace homotopy retargeting budgets" begin
        @polyvar u v w
        Fsurf = System([u^2 + v^2 + w^2 - 1]; variables = [u, v, w])
        L0 = rand_subspace(rng, 3; codim = 2)
        L1 = rand_subspace(rng, 3; codim = 2)
        L2 = rand_subspace(rng, 3; codim = 2)

        for make_H in (
                (g) -> IntrinsicSubspaceHomotopy(Fsurf, L0 => L1; gamma = g),
                (g) -> ExtrinsicSubspaceHomotopy(Fsurf, L0 => L1; gamma = g),
            )
            H_unit = make_H(1)
            alloc_set_parameters(H_unit, L0, L1)
            alloc_set_parameters(H_unit, L0, L2)
            alloc_target_parameters(H_unit, L1)
            alloc_target_parameters(H_unit, L2)
            @test alloc_set_parameters(H_unit, L0, L1) == 0
            @test alloc_target_parameters(H_unit, L2) == 0

            H_gamma = make_H(ComplexF64(0.6, 0.8))
            alloc_set_parameters(H_gamma, L0, L1)
            alloc_set_parameters(H_gamma, L0, L2)
            alloc_target_parameters(H_gamma, L1)
            alloc_target_parameters(H_gamma, L2)
            # `target_parameters!` keeps the already-rotated start subspace and hits the cache.
            @test alloc_target_parameters(H_gamma, L2) == 0
            # `set_parameters!` with non-unit gamma reuses the rotated start subspace and
            # the cached geodesic.
            @test alloc_set_parameters(H_gamma, L0, L1) == 0
            # An uncached retarget costs the same however many retargets came before, so
            # the geodesic cache stays bounded. Both measurements find the cache full.
            L_fresh = rand_subspace(rng, 3; codim = 2)
            for _ in 1:10
                target_parameters!(H_gamma, rand_subspace(rng, 3; codim = 2))
            end
            early = alloc_target_parameters(H_gamma, L_fresh)
            for _ in 1:20
                target_parameters!(H_gamma, rand_subspace(rng, 3; codim = 2))
            end
            @test alloc_target_parameters(H_gamma, L_fresh) == early
        end
    end

    @testset "ResultIterator streaming and first-result contract" begin
        starts4 = [copy(x0) for _ in 1:4]
        starts256 = [copy(x0) for _ in 1:256]

        # Warmup compilation before measuring fresh iterators.
        ri_warm = init(F, Continuation(starts4, p0 => p1); show_progress = false)
        _, st_warm = iterate(ri_warm)
        iterate(ri_warm, st_warm)

        ri4 = init(F, Continuation(starts4, p0 => p1); show_progress = false)
        ri256 = init(F, Continuation(starts256, p0 => p1); show_progress = false)

        # The cost of a result does not depend on the number of start paths.
        @test alloc_iterate_first(ri256) == alloc_iterate_first(ri4)

        pr1, st1 = iterate(ri256)
        @test path_number(pr1) == 1
        @test is_success(pr1)

        _, st4 = iterate(ri4)
        @test alloc_iterate_next(ri256, st1) == alloc_iterate_next(ri4, st4)

        pr2, _ = iterate(ri256, st1)
        @test path_number(pr2) == 2
        @test is_success(pr2)

        # Total-degree start solutions are generated lazily: 16 and 81 Bezout paths
        # cost the same per result, and every step costs the same.
        @polyvar z[1:4]
        chain(d) = System(
            [z[1]^d + z[2] - 1, z[2]^d + z[3] - 2, z[3]^d + z[4] - 3, z[4]^d + z[1] - 4];
            variables = z,
        )
        function td_costs(G)
            ri = init(G, TotalDegree(); seed = UInt32(1), show_progress = false)
            first = alloc_iterate_first(ri)
            _, st = iterate(ri)
            next1 = alloc_iterate_next(ri, st)
            _, st = iterate(ri, st)
            return length(ri), first, next1, alloc_iterate_next(ri, st)
        end
        td_costs(chain(2))
        td_costs(chain(3))
        n16, first16, next16, step16 = td_costs(chain(2))
        n81, first81, next81, step81 = td_costs(chain(3))
        @test (n16, n81) == (16, 81)
        @test first81 == first16
        @test next81 == next16 == step81 == step16
    end
end
