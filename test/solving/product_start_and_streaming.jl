using Test
using DynamicPolynomials: @polyvar
using LinearAlgebra: norm
using HomotopyContinuation
using HomotopyContinuation:
    SerialExecutor, ThreadedExecutor, System, TotalDegree, Polyhedral,
    ProductStart, CartesianProductStarts, PathView, EndgameOptions,
    init, solve, solutions, nsolutions, npaths, statistics, restrict,
    foreach_path_view, fill_start!,
    is_success, solution, path_number, residual,
    DigestProjection, CompactDigest32, CompactDigest64,
    digest_point, find_digest_collisions!, merge_digests, merge_shards, verify_collisions!

@testset "ProductStart, CartesianProductStarts, PathView, and CompactDigest" begin
    @testset "CartesianProductStarts indexing and zero-alloc fill_start!" begin
        r1 = ComplexF64[1.0 + 0.0im -1.0 + 0.0im; 0.0 + 1.0im 0.0 - 1.0im]
        r2 = ComplexF64[2.0 + 0.0im 3.0 + 0.0im 4.0 + 0.0im]
        starts = CartesianProductStarts([[1, 3], [2]], [r1, r2])
        @test length(starts) == 6
        @test size(starts) == (6,)
        @test starts[1] == ComplexF64[1.0 + 0.0im, 2.0 + 0.0im, 0.0 + 1.0im]
        @test starts[2] == ComplexF64[-1.0 + 0.0im, 2.0 + 0.0im, 0.0 - 1.0im]
        @test starts[6] == ComplexF64[-1.0 + 0.0im, 4.0 + 0.0im, 0.0 - 1.0im]

        buf = Vector{ComplexF64}(undef, 3)
        fill_start!(buf, starts, 4)
        @test buf == starts[4]
        allocs = @allocated fill_start!(buf, starts, 5)
        @test allocs == 0

        @test_throws BoundsError starts[0]
        @test_throws BoundsError starts[7]
        @test_throws ArgumentError CartesianProductStarts([[1, 1], [2]], [r1, r2])
        @test_throws ArgumentError CartesianProductStarts([[1, 2]], [r1, r2])
    end

    @testset "ProductStart coupled 2-KPO exact 5^2 solve" begin
        @polyvar z1 w1 z2 w2
        # Local 1-oscillator KPO in Wirtinger coordinates (exact 5 roots per oscillator)
        δ, Γ, λ, β = 0.25, 0.1, 0.35, 0.75
        G_single = System(
            [
                (δ + im * Γ) * z1 + λ * w1 + β * z1^2 * w1,
                (δ - im * Γ) * w1 + λ * z1 + β * z1 * w1^2,
            ];
            variables = [z1, w1],
        )
        r_single = solve(G_single, TotalDegree(); executor = SerialExecutor(), show_progress = false)
        roots_1 = solutions(r_single)
        @test length(roots_1) == 5

        G = System(
            [
                (δ + im * Γ) * z1 + λ * w1 + β * z1^2 * w1,
                (δ - im * Γ) * w1 + λ * z1 + β * z1 * w1^2,
                (δ + im * Γ) * z2 + λ * w2 + β * z2^2 * w2,
                (δ - im * Γ) * w2 + λ * z2 + β * z2 * w2^2,
            ];
            variables = [z1, w1, z2, w2],
        )
        J = 0.12
        F = System(
            [
                (δ + im * Γ) * z1 + λ * w1 + β * z1^2 * w1 + J * z2,
                (δ - im * Γ) * w1 + λ * z1 + β * z1 * w1^2 + J * w2,
                (δ + im * Γ) * z2 + λ * w2 + β * z2^2 * w2 + J * z1,
                (δ - im * Γ) * w2 + λ * z2 + β * z2 * w2^2 + J * w1,
            ];
            variables = [z1, w1, z2, w2],
        )

        starts = CartesianProductStarts([[1, 2], [3, 4]], [roots_1, roots_1])
        @test length(starts) == 25
        alg = ProductStart(G, starts)
        res_prod = solve(F, alg; executor = SerialExecutor(), seed = UInt32(19), show_progress = false)
        @test npaths(res_prod) == 25
        @test nsolutions(res_prod) == 25
        @test statistics(res_prod).failed == 0

        res_ref = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(19), show_progress = false)
        @test nsolutions(res_ref) == 25
        for x in solutions(res_ref)
            @test any(y -> norm(x - y) < 1.0e-8, solutions(res_prod))
        end

        # Verify ProductStart on Driven Duffing (λ -> 0): 11 finite + 14 at infinity
        F_duff = System(
            [
                (δ + im * Γ) * z1 + β * z1^2 * w1 + J * z2 - 0.3,
                (δ - im * Γ) * w1 + β * z1 * w1^2 + J * w2 - 0.3,
                (δ + im * Γ) * z2 + β * z2^2 * w2 + J * z1 - 0.25,
                (δ - im * Γ) * w2 + β * z2 * w2^2 + J * w1 - 0.25,
            ];
            variables = [z1, w1, z2, w2],
        )
        res_duff = solve(F_duff, alg; executor = SerialExecutor(), seed = UInt32(23), show_progress = false)
        @test nsolutions(res_duff) == 11
        @test statistics(res_duff).at_infinity == 14
        @test statistics(res_duff).failed == 0
    end

    @testset "foreach_path_view streaming, range sharding, and CompactDigest" begin
        @polyvar x y
        F = System([x^3 - 1 + 0.1 * y, y^3 - 1 - 0.1 * x]; variables = [x, y])
        ri_ser = init(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        ri_threaded = init(F, TotalDegree(); executor = ThreadedExecutor(), seed = UInt32(11), show_progress = false)

        proj = DigestProjection(2, UInt32(42))
        function collect_digests(ri, range = nothing)
            buckets = Vector{CompactDigest32}[]
            lk = ReentrantLock()
            make = () -> begin
                v = CompactDigest32[]
                @lock lk push!(buckets, v)
                v
            end
            cb = (st, k, pv::PathView) -> begin
                if is_success(pv)
                    push!(st, digest_point(CompactDigest32, proj, solution(pv), path_number(pv)))
                end
                nothing
            end
            if range === nothing
                foreach_path_view(cb, make, ri)
            else
                foreach_path_view(cb, make, ri, range)
            end
            return merge_digests(buckets)
        end

        d_ser = collect_digests(ri_ser)
        d_threaded = collect_digests(ri_threaded)
        @test length(d_ser) == 9
        @test length(d_threaded) == 9
        @test isempty(find_digest_collisions!(copy(d_ser)))
        @test isempty(find_digest_collisions!(copy(d_threaded)))

        # Range sharding equals full run
        d_s1 = collect_digests(ri_ser, 1:4)
        d_s2 = collect_digests(ri_ser, 5:9)
        d_merged = merge_digests([d_s1, d_s2])
        @test length(d_merged) == 9
        @test isempty(find_digest_collisions!(d_merged))

        # Restricted ResultIterator
        mask = BitVector([true, false, true, false, true, false, false, false, true])
        d_res = collect_digests(restrict(ri_ser, mask))
        @test length(d_res) == 4

        # Injected collision detection + verify_collisions! (forced ComplexDF64 extended precision)
        d_dup = copy(d_ser)
        push!(d_dup, d_ser[1])
        pairs = find_digest_collisions!(d_dup)
        @test length(pairs) == 1
        @test pairs[1] == (Int(d_ser[1].path_id), Int(d_ser[1].path_id))
        ver = verify_collisions!(ri_ser, pairs)
        @test length(ver.confirmed) == 1
        @test isempty(ver.failed)
        @test is_success(ver.retracked[pairs[1][1]])
        @test residual(ver.retracked[pairs[1][1]]) < 1.0e-12

        # CompactDigest64 + k-way min-heap merge_shards parity check
        x1 = ComplexF64[0.3 + 0.4im, -0.7 + 0.2im]
        x2 = x1 .+ ComplexF64[1.0e-9, -1.0e-9im]
        x3 = ComplexF64[-1.2 + 0.1im, 0.8 - 0.5im]
        x4 = x3 .+ ComplexF64[-2.0e-9im, 1.0e-9]
        d64 = [
            digest_point(CompactDigest64, proj, x1, 10),
            digest_point(CompactDigest64, proj, x2, 20),
            digest_point(CompactDigest64, proj, x3, 30),
        ]
        p64 = find_digest_collisions!(d64)
        @test p64 == [(10, 20)]

        sh1_32 = [
            digest_point(CompactDigest32, proj, x1, 1),
            digest_point(CompactDigest32, proj, x3, 3),
        ]
        sh2_32 = [
            digest_point(CompactDigest32, proj, x2, 2),
            digest_point(CompactDigest32, proj, x4, 4),
        ]
        sort!(sh1_32; by = d -> d.p1_re)
        sort!(sh2_32; by = d -> d.p1_re)
        p_shards_32 = sort!(HomotopyContinuation.merge_shards([sh1_32, sh2_32]))
        @test p_shards_32 == [(1, 2), (3, 4)]

        sh1_64 = [
            digest_point(CompactDigest64, proj, x1, 10),
            digest_point(CompactDigest64, proj, x3, 30),
        ]
        sh2_64 = [
            digest_point(CompactDigest64, proj, x2, 20),
            digest_point(CompactDigest64, proj, x4, 40),
        ]
        sort!(sh1_64; by = d -> d.p1_re)
        sort!(sh2_64; by = d -> d.p1_re)
        p_shards_64 = sort!(merge_shards([sh1_64, sh2_64]))
        @test p_shards_64 == [(10, 20), (30, 40)]

        # Regression: sliding-window eviction with large |p1_im| and intervening small-|p1_im| entry
        dA = CompactDigest32(0.0, Float32(1.0e6), UInt32(1))
        dB = CompactDigest32(10.00005, Float32(0.0), UInt32(2))
        dC = CompactDigest32(10.00006, Float32(1.0e6 + 10.0), UInt32(3))
        @test find_digest_collisions!([dA, dB, dC]; rtol = 1.0e-5, atol = 1.0e-5) == [(1, 3)]
        @test merge_shards([[dA, dC], [dB]]; rtol = 1.0e-5, atol = 1.0e-5) == [(1, 3)]

        # Regression: Float32 quantization boundary slack in digests_close
        f_lo = Float32(1000.0)
        f_hi = nextfloat(f_lo)
        q1 = CompactDigest64(1.0, Float32(0.0), f_lo, Int64(1))
        q2 = CompactDigest64(1.0, Float32(0.0), f_hi, Int64(2))
        @test find_digest_collisions!([q1, q2]; rtol = 1.0e-5, atol = 1.0e-5) == [(1, 2)]

        # Regression: foreach_path_view on Polyhedral() and restricted range k-offset
        ri_poly = init(F, Polyhedral(); executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        poly_cnt = Ref(0)
        foreach_path_view(Returns(nothing), ri_poly) do _, _, pv
            is_success(pv) && (poly_cnt[] += 1)
            return nothing
        end
        @test poly_cnt[] == 9

        ri_rest = restrict(ri_ser, mask)
        ks_seen = Int[]
        foreach_path_view(Returns(nothing), ri_rest, 2:4) do _, k, _
            push!(ks_seen, k)
            return nothing
        end
        @test ks_seen == [2, 3, 4]

        # Regression: verify_collisions! with endgame_start = 0.0
        ri_no_eg = init(
            F, TotalDegree(; endgame_options = EndgameOptions(; endgame_start = 0.0));
            executor = SerialExecutor(), seed = UInt32(11), show_progress = false,
        )
        ver0 = verify_collisions!(ri_no_eg, [(1, 1)])
        @test ver0.confirmed == [(1, 1)]
        @test isempty(ver0.failed)

        # Regression: ProductStart validates start dimensions
        bad_starts = CartesianProductStarts([[1]], [ComplexF64[1.0 -1.0]])
        @test_throws DimensionMismatch solve(
            F, ProductStart(F, bad_starts); executor = SerialExecutor(), show_progress = false,
        )
    end
end
