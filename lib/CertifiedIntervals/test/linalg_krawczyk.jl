using Test
using LinearAlgebra: LinearAlgebra, I, inv
using Random: MersenneTwister
using StraightLinePrograms: StraightLinePrograms as SLP
using CertifiedIntervals:
    Interval, IntervalF64, IComplexF64,
    mid, rad, mag, sqr, isbounded, inf_norm_bound, inverse_norm_bound,
    RumpRealWorkspace, RumpComplexWorkspace, sqr_mul!, sqr_mul_rump!,
    SolutionRelation, KrawczykStatus,
    box_contains, box_overlaps, box_contains_point, box_relation

@testset "Real IntervalF64 edge cases and transcendentals" begin
    # Exact zero multiplication has no subnormal bloat, while 0 * Inf/NaN stays NaN.
    z = IntervalF64(0.0)
    wide = IntervalF64(-2.0, 3.0)
    @test z * wide == z
    @test wide * z == z
    @test 0.0 * wide == z
    @test isempty(z * IntervalF64(0.0, Inf))
    @test isempty(z * IntervalF64(NaN))

    # Non-negativity of sqr and non-throwing inv on zero-straddling boxes.
    @test sqr(IntervalF64(-2.0, 3.0)).lo == 0.0
    @test sqr(z) == z
    @test isempty(inv(IntervalF64(-1.0, 1.0)))
    @test isempty(inv(z))

    # Real tan, tanh, asin, acos, non-integer ^
    rng = MersenneTwister(0x7a11)
    for (lo, hi) in ((-0.8, 0.9), (0.1, 1.2))
        a = IntervalF64(lo, hi)
        ta = tan(a)
        @test isbounded(ta)
        for _ in 1:30
            t = lo + rand(rng) * (hi - lo)
            @test tan(t) ∈ ta
        end
    end
    @test isempty(tan(IntervalF64(1.0, 2.0))) # straddles pi/2
    @test isempty(tan(IntervalF64(-4.0, 4.0)))

    th = tanh(IntervalF64(-3.0, 2.0))
    @test -1.0 <= th.lo && th.hi <= 1.0
    for t in (-3.0, -1.0, 0.0, 2.0)
        @test tanh(t) ∈ th
    end

    as = asin(IntervalF64(-0.5, 0.7))
    ac = acos(IntervalF64(-0.5, 0.7))
    for t in (-0.5, 0.0, 0.7)
        @test asin(t) ∈ as
        @test acos(t) ∈ ac
    end
    @test isempty(asin(IntervalF64(-1.5, 0.5)))
    @test isempty(acos(IntervalF64(0.0, 1.5)))

    pw = IntervalF64(1.5, 2.5)^IntervalF64(0.5, 1.5)
    @test (2.0^1.2) ∈ pw
end

@testset "StraightLinePrograms real IntervalF64 execution" begin
    x = SLP.variable(:x)
    y = SLP.variable(:y)
    # Exact rational constants (1/3, 3/4) + zero-straddling powers x^2, x^3, x^4
    exprs = SLP.Expression[
        (1 // 3) * x^4 - (3 // 4) * x^3 + x^2 + y,
        sin(x) + tan(y),
    ]
    spec = SLP.SystemSpec(exprs, SLP.Expression[x, y], SLP.Expression[])

    interp_e = SLP.Interpreter(Vector{IntervalF64}, spec.eval_sequence)
    interp_j = SLP.Interpreter(Vector{IntervalF64}, spec.jacobian_sequence)

    box = IntervalF64[IntervalF64(-1.0, 2.0), IntervalF64(-0.4, 0.4)]
    out = Vector{IntervalF64}(undef, 2)
    J = Matrix{IntervalF64}(undef, 2, 2)
    SLP.execute!(out, interp_e, box)
    SLP.execute!(out, J, interp_j, box)

    # Check exact rational enclosure at boundary and interior points
    for xv in (-1.0, 0.0, 1.0, 2.0), yv in (-0.4, 0.0, 0.4)
        f1 = (1 / 3) * xv^4 - (3 / 4) * xv^3 + xv^2 + yv
        f2 = sin(xv) + tan(yv)
        @test f1 ∈ out[1]
        @test f2 ∈ out[2]
        df1dx = (4 / 3) * xv^3 - (9 / 4) * xv^2 + 2 * xv
        @test df1dx ∈ J[1, 1]
        @test 1.0 ∈ J[1, 2]
        @test cos(xv) ∈ J[2, 1]
        @test (1 / cos(yv)^2) ∈ J[2, 2]
    end

    # Even power x^4 on [-1, 2] stays strictly non-negative via op_pow_int -> op_sqr
    spec_p4 = SLP.SystemSpec(SLP.Expression[x^4, x^3], SLP.Expression[x], SLP.Expression[])
    interp_p4 = SLP.Interpreter(Vector{IntervalF64}, spec_p4.eval_sequence)
    p4_out = Vector{IntervalF64}(undef, 2)
    SLP.execute!(p4_out, interp_p4, IntervalF64[IntervalF64(-1.0, 2.0)])
    @test p4_out[1].lo >= 0.0
    @test 16.0 ∈ p4_out[1]
    @test p4_out[2].lo <= -1.0 && p4_out[2].hi >= 8.0
    @test p4_out[2].lo > -1.01 # monotonic cube does not bloat to [-4, 8]

    # Complex constant rejected in real IntervalF64 tape
    spec_c = SLP.SystemSpec(SLP.Expression[(1 + 2im) * x], SLP.Expression[x], SLP.Expression[])
    @test_throws ArgumentError SLP.Interpreter(Vector{IntervalF64}, spec_c.eval_sequence)
end

@testset "Rump BLAS-3 sqr_mul_rump! and inverse_norm_bound" begin
    rng = MersenneTwister(0x5255)
    for n in (4, 12)
        p = n + 3
        C = randn(rng, n, n)
        Mmid = randn(rng, n, p)
        Mrad = 1.0e-3 * rand(rng, n, p)
        B = [IntervalF64(Mmid[i, j] - Mrad[i, j], Mmid[i, j] + Mrad[i, j]) for i in 1:n, j in 1:p]
        ws = RumpRealWorkspace(n, p)
        out_rump = Matrix{IntervalF64}(undef, n, p)
        out_scalar = Matrix{IntervalF64}(undef, n, p)
        sqr_mul_rump!(out_rump, C, B, ws)
        sqr_mul!(out_scalar, C, B)

        # Sample corners inside B and check enclosure in both
        for _ in 1:10
            Bpt = [Mmid[i, j] + (2 * rand(rng) - 1) * Mrad[i, j] for i in 1:n, j in 1:p]
            P = C * Bpt
            for idx in eachindex(P)
                @test P[idx] ∈ out_rump[idx]
                @test P[idx] ∈ out_scalar[idx]
            end
        end

        # Complex rectangular Rump matmul
        Cc = complex.(randn(rng, n, n), randn(rng, n, n))
        Bc = [
            IComplexF64(
                IntervalF64(Mmid[i, j] - Mrad[i, j], Mmid[i, j] + Mrad[i, j]),
                IntervalF64(-Mrad[i, j], Mrad[i, j]),
            ) for i in 1:n, j in 1:p
        ]
        wsc = RumpComplexWorkspace(n, p)
        out_rc = Matrix{IComplexF64}(undef, n, p)
        sqr_mul_rump!(out_rc, Cc, Bc, wsc)
        Pmid = Cc * ComplexF64.(Mmid)
        for idx in eachindex(Pmid)
            @test Pmid[idx] ∈ out_rc[idx]
        end

        # Rump inverse_norm_bound
        A = 3.0 * Matrix{Float64}(I, n, n) + 0.1 * randn(rng, n, n)
        R = inv(A)
        AM = [IntervalF64(A[i, j] - 1.0e-5, A[i, j] + 1.0e-5) for i in 1:n, j in 1:n]
        b1 = inverse_norm_bound(R, AM)
        b2 = inverse_norm_bound(R, AM, Matrix{IntervalF64}(undef, n, n), RumpRealWorkspace(n))
        exact_norm = maximum(sum(abs, R; dims = 2))
        @test isfinite(b1) && b1 >= exact_norm
        @test isfinite(b2) && b2 >= exact_norm
    end
end

@testset "Sound (I, U) box_relation deduplication" begin
    # Distinct boxes
    Ia = IntervalF64[IntervalF64(0.0, 0.1)]
    Ua = IntervalF64[IntervalF64(-0.2, 0.3)]
    Ib = IntervalF64[IntervalF64(0.5, 0.6)]
    Ub = IntervalF64[IntervalF64(0.4, 0.7)]
    @test box_relation(Ia, Ua, Ib, Ub) == SolutionRelation.DISTINCT

    # Same root: Ib subset Ua
    Ib2 = IntervalF64[IntervalF64(0.05, 0.25)]
    Ub2 = IntervalF64[IntervalF64(0.0, 0.3)]
    @test box_relation(Ia, Ua, Ib2, Ub2) == SolutionRelation.SAME

    # Overlapping enclosures without either inside the other's uniqueness box -> UNRESOLVED
    Ia3 = IntervalF64[IntervalF64(0.0, 0.5)]
    Ua3 = IntervalF64[IntervalF64(0.0, 0.5)]
    Ib3 = IntervalF64[IntervalF64(0.3, 0.8)]
    Ub3 = IntervalF64[IntervalF64(0.3, 0.8)]
    @test box_relation(Ia3, Ua3, Ib3, Ub3) == SolutionRelation.UNRESOLVED

    @test box_contains_point(Ua, [0.05])
    @test !box_contains_point(Ua, [0.5])
    @test KrawczykStatus.EXCLUDED != KrawczykStatus.CERTIFIED
end
