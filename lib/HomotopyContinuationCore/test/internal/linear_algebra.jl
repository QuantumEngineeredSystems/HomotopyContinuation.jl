using Test
using LinearAlgebra: LinearAlgebra, Diagonal, cond, ldiv!, norm, opnorm
using Random: Random
using HomotopyContinuationCore: HomotopyContinuationCore, MatrixWorkspace, WeightedNorm,
    updated!, factorize!, iterative_refinement!, skeel_row_scaling!, apply_row_scaling!
using DoubleDoubles: ComplexDF64, DoubleF64

using FixedSizeArrays: FixedSizeVectorDefault
const Vec{T} = FixedSizeVectorDefault{T}

cvec(v::AbstractVector) = Vec{ComplexF64}(collect(ComplexF64, v))
cvec(n::Integer) = Vec{ComplexF64}(zeros(ComplexF64, n))

function workspace(A::AbstractMatrix)
    WS = MatrixWorkspace(size(A)...)
    copyto!(WS, A)
    updated!(WS)
    return WS
end

function solve(WS::MatrixWorkspace, b::AbstractVector)
    x = cvec(size(WS, 2))
    ldiv!(x, WS, cvec(b))
    return collect(x)
end

function bigfloat_solution(A, b)
    return setprecision(BigFloat, 256) do
        ComplexF64.(Complex{BigFloat}.(A) \ Complex{BigFloat}.(b))
    end
end

relerr(x, y) = norm(x - y, Inf) / norm(y, Inf)

@testset "construction" begin
    @test size(MatrixWorkspace(4, 4)) == (4, 4)
    @test size(MatrixWorkspace(6, 4)) == (6, 4)
    @test_throws ArgumentError MatrixWorkspace(2, 5)
end

@testset "1x1 system" begin
    WS = MatrixWorkspace(1, 1)
    WS[1, 1] = 3.0 + 1.0im
    updated!(WS)
    @test only(solve(WS, [2.0 + 0.5im])) ≈ (2.0 + 0.5im) / (3.0 + 1.0im)
    @test cond(WS) == 1.0
    WS[1, 1] = 0.0
    updated!(WS)
    @test cond(WS) == Inf
    WS[1, 1] = complex(NaN)
    updated!(WS)
    @test isnan(cond(WS))
end

@testset "a NaN entry in any row gives a NaN condition estimate" begin
    for row in 1:3, col in 1:3
        A = ComplexF64[2 1 0; 1 3 1; 0 1 4]
        A[row, col] = NaN
        @test isnan(cond(workspace(A)))
    end
    for n in (2, 5, 16), row in (1, n), col in (1, n)
        A = zeros(ComplexF64, n, n)
        for k in 1:n
            k != col && (A[k, k] = 1.0)
        end
        A[row, col] = NaN
        @test isnan(cond(workspace(A)))
    end
end

@testset "square LU solve against dense LinearAlgebra" begin
    Random.seed!(0x1a2b)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 13, 20, 25)
        WS = MatrixWorkspace(n, n)
        # The same workspace is refilled, so every solve must refactorize.
        for _ in 1:3
            A = randn(ComplexF64, n, n)
            b = randn(ComplexF64, n)
            ref = A \ b
            copyto!(WS, A)
            updated!(WS)
            @test solve(WS, b) ≈ ref rtol = 1.0e-10

            # AbstractVector and in-place aliasing paths.
            x_vec = copy(b)
            ldiv!(x_vec, WS, x_vec)
            @test x_vec ≈ ref rtol = 1.0e-10

            x_fs = cvec(b)
            ldiv!(x_fs, WS, x_fs)
            @test collect(x_fs) ≈ ref rtol = 1.0e-10

            # Scaled solve via Skeel row scaling.
            copyto!(WS, A)
            updated!(WS)
            skeel_row_scaling!(WS, ones(n))
            apply_row_scaling!(WS)
            @test solve(WS, b) ≈ ref rtol = 1.0e-10
            x_scaled = Vector{ComplexF64}(undef, n)
            ldiv!(x_scaled, WS, b)
            @test x_scaled ≈ ref rtol = 1.0e-10
        end
    end
end

@testset "singular zero-pivot columns across rank-1 and rank-2 sizes" begin
    rng = Random.MersenneTwister(0x2b3c)
    for n in (2, 5, 8, 20, 25), zero_col in (1, 2, n)
        zero_col <= n || continue
        A = randn(rng, ComplexF64, n, n)
        A[:, zero_col] .= 0.0
        WS = workspace(A)
        @test isinf(cond(WS))
        b = randn(rng, ComplexF64, n)
        x = solve(WS, b)
        @test !all(isfinite, x)
    end
end

@testset "extreme pivot scales beyond squared-magnitude and reciprocal range" begin
    rng = Random.MersenneTwister(0x4d5e)
    for n in (1, 2, 5, 8, 20), σ in (1.0e-200, 1.0e200, 1.0e-310, 1.0e305)
        A0 = randn(rng, ComplexF64, n, n) + 3.0 * LinearAlgebra.I
        x_true = randn(rng, ComplexF64, n)
        b0 = A0 * x_true
        A = σ .* A0
        b = σ .* b0
        @test solve(workspace(A), b) ≈ x_true rtol = 1.0e-10
    end
end

@testset "repeated solves after changing single entries" begin
    Random.seed!(0x3c4d)
    n = 5
    A = randn(ComplexF64, n, n)
    WS = workspace(A)
    bs = [randn(ComplexF64, n) for _ in 1:3]
    for b in bs
        @test solve(WS, b) ≈ A \ b rtol = 1.0e-10
    end
    for (i, j) in ((1, 1), (3, 5), (5, 2))
        A[i, j] += 2.0 - 1.0im
        WS[i, j] = A[i, j]
        updated!(WS)
        for b in bs
            @test solve(WS, b) ≈ A \ b rtol = 1.0e-10
        end
    end

    # An explicit `factorize!` after `updated!` serves every right-hand side that
    # follows.
    A[2, 4] -= 1.5im
    WS[2, 4] = A[2, 4]
    updated!(WS)
    factorize!(WS)
    factorize!(WS)
    for b in bs
        @test solve(WS, b) ≈ A \ b rtol = 1.0e-10
    end
end

@testset "overdetermined least squares against dense QR" begin
    rng = Random.MersenneTwister(0x5e6f)
    for (m, n) in (
            (2, 1), (3, 1), (4, 3), (5, 4), (6, 4),
            (9, 2), (10, 6), (13, 7), (20, 10), (21, 20), (40, 17),
        )
        WS = MatrixWorkspace(m, n)
        for _ in 1:2
            A = randn(rng, ComplexF64, m, n)
            copyto!(WS, A)
            updated!(WS)
            # A consistent system is solved exactly, an inconsistent one in the
            # least-squares sense.
            x_true = randn(rng, ComplexF64, n)
            @test solve(WS, A * x_true) ≈ x_true rtol = 1.0e-10
            b = randn(rng, ComplexF64, m)
            b_copy = copy(b)
            x = solve(WS, b)
            @test b == b_copy
            ref = LinearAlgebra.qr(A) \ b
            @test x ≈ ref rtol = cond(A) * 1.0e-13
            @test norm(A' * (A * x - b)) < 1.0e-10 * norm(A) * norm(b)

            # Plain Vector ldiv! matches FSVec path and preserves b.
            x_vec = Vector{ComplexF64}(undef, n)
            ldiv!(x_vec, WS, b)
            @test b == b_copy
            @test x_vec == x

            # Repeated solves reuse the factorization without changing the result.
            b2 = randn(rng, ComplexF64, m)
            @test solve(WS, b2) ≈ LinearAlgebra.qr(A) \ b2 rtol = cond(A) * 1.0e-13
        end
    end
end

@testset "overdetermined QR edge cases: rank deficiency, ill-conditioning, scales, non-finite" begin
    rng = Random.MersenneTwister(0x8a9b)

    # Zero columns and zero leading entries.
    for (m, n) in ((4, 3), (6, 4), (10, 6)), zero_col in (1, min(2, n), n)
        A = randn(rng, ComplexF64, m, n)
        A[:, zero_col] .= 0.0
        A[1, 1] = 0.0
        WS = workspace(A)
        factorize!(WS)
        b = randn(rng, ComplexF64, m)
        x = solve(WS, b)
        @test !all(isfinite, x)
    end

    # Ill-conditioned rectangular Hilbert-like matrix.
    A_ill = ComplexF64[1 / (i + j - 1) for i in 1:10, j in 1:6] .* cis(0.25)
    b_ill = randn(rng, ComplexF64, 10)
    x_ill = solve(workspace(A_ill), b_ill)
    ref_ill = LinearAlgebra.qr(A_ill) \ b_ill
    @test x_ill ≈ ref_ill rtol = cond(A_ill) * 1.0e-13
    @test norm(A_ill' * (A_ill * x_ill - b_ill)) < 1.0e-10 * norm(A_ill) * norm(b_ill)

    # Extreme scales beyond squared-magnitude and reciprocal range.
    for (m, n) in ((4, 3), (6, 4), (10, 6)), σ in (1.0e-200, 1.0e200, 1.0e-310, 1.0e305)
        A0 = randn(rng, ComplexF64, m, n)
        for k in 1:n
            A0[k, k] += 3.0
        end
        x_true = randn(rng, ComplexF64, n)
        b0 = A0 * x_true
        @test solve(workspace(σ .* A0), σ .* b0) ≈ x_true rtol = 1.0e-10
    end

    # Non-finite entries (NaN and Inf) never report a finite solution.
    for val in (complex(NaN, 0.0), complex(0.0, NaN), complex(Inf, 0.0), complex(0.0, -Inf))
        for (row, col) in ((1, 1), (4, 2), (6, 4))
            A = randn(rng, ComplexF64, 6, 4)
            A[row, col] = val
            b = randn(rng, ComplexF64, 6)
            x = solve(workspace(A), b)
            @test !all(isfinite, x)
        end
    end
end

@testset "condition estimate against dense cond(A, Inf)" begin
    Random.seed!(0x7a8b)
    scales = exp10.(range(-6, 6; length = 6))
    for _ in 1:5
        for A in (
                randn(ComplexF64, 6, 6),
                randn(ComplexF64, 6, 6) * Diagonal(scales),
                Diagonal(reverse(scales)) * randn(ComplexF64, 6, 6),
            )
            exact = cond(A, Inf)
            estimate = cond(workspace(A))
            # A 1-norm estimator of the inverse: a lower bound, rarely far below.
            @test exact / 10 <= estimate <= exact * (1 + 1.0e-8)
        end
    end
    n = 10
    hilbert = ComplexF64[1 / (i + j - 1) for i in 1:n, j in 1:n]
    @test cond(workspace(hilbert)) ≈ cond(hilbert, Inf) rtol = 0.1
end

@testset "row scaling leaves the condition estimate of A unchanged" begin
    # The inverse of a diagonal matrix is exact, so κ∞ = 2^20 exactly.
    A = ComplexF64[1 0 0; 0 2.0^-10 0; 0 0 2.0^-20]
    WS = workspace(A)
    skeel_row_scaling!(WS, ones(3))
    apply_row_scaling!(WS)
    @test cond(WS) == cond(workspace(A)) == 2.0^20
end

@testset "solves and condition are invariant under power-of-two scaling" begin
    Random.seed!(0x9c0d)
    A = randn(ComplexF64, 5, 5)
    b = randn(ComplexF64, 5)
    x = solve(workspace(A), b)
    κ = cond(workspace(A))
    for σ in (exp2(-40.0), exp2(20.0), exp2(60.0))
        @test solve(workspace(σ .* A), σ .* b) == x
        @test solve(workspace(σ .* A), b) == x ./ σ
        @test cond(workspace(σ .* A)) ≈ κ rtol = 4 * eps()
    end
end

@testset "iterative refinement recovers accuracy on ill-conditioned systems" begin
    Random.seed!(0xe1f2)
    for n in (8, 10)
        A = ComplexF64[1 / (i + j - 1) for i in 1:n, j in 1:n] .* cis(0.3)
        b = A * randn(ComplexF64, n)
        x_ref = bigfloat_solution(A, b)
        WS = workspace(A)
        x = cvec(n)
        ldiv!(x, WS, cvec(b))
        before = relerr(collect(x), x_ref)
        # cond(A) ≈ 1e10 and 1e13: the Float64 solve alone loses many digits.
        @test before > 1.0e-10
        result = iterative_refinement!(x, WS, cvec(b); tol = 1.0e-20, max_iters = 10)
        @test relerr(collect(x), x_ref) <= 4 * eps()
        @test result.accuracy < 1.0e-15
    end

    @testset "badly scaled system" begin
        A = ComplexF64[
            1.0e8 1.0 0.0 0.0
            1.0 1.0e-8 1.0 0.0
            0.0 1.0 1.0e6 1.0
            1.0 0.0 1.0 1.0e-6
        ]
        b = A * ComplexF64[1.0e-3, -2.0, 5.0e1, -3.0e-2]
        x_ref = bigfloat_solution(A, b)
        WS = workspace(A)
        x = cvec(4)
        ldiv!(x, WS, cvec(b))
        before = relerr(collect(x), x_ref)
        result = iterative_refinement!(x, WS, cvec(b))
        @test relerr(collect(x), x_ref) <= min(before, 4 * eps())
        @test !result.diverged
    end

    @testset "a well-conditioned solve converges in one round" begin
        A = randn(ComplexF64, 6, 6) + 5.0 * LinearAlgebra.I
        b = randn(ComplexF64, 6)
        WS = workspace(A)
        x = cvec(6)
        ldiv!(x, WS, cvec(b))
        result = iterative_refinement!(x, WS, cvec(b); max_iters = 1)
        @test result.accuracy < sqrt(eps())
        @test !result.diverged
        @test relerr(collect(x), bigfloat_solution(A, b)) <= 4 * eps()
    end

    @testset "a non-finite correction reports diverged" begin
        A = ComplexF64[1.0 0.0; 0.0 0.0]
        WS = workspace(A)
        x = cvec(ComplexF64[1.0, 1.0])
        b = cvec(ComplexF64[1.0, 0.0])
        result = iterative_refinement!(x, WS, b)
        @test isnan(result.accuracy)
        @test result.diverged
    end

    @testset "a solution beyond the range of squared magnitudes still converges" begin
        A = ComplexF64[2.0 1.0; 1.0 3.0]
        b = A * ComplexF64[1.0e160, -2.0e160]
        WS = workspace(A)
        x = cvec(ComplexF64[1.0e160 * (1 + 1.0e-4), -2.0e160])
        result = iterative_refinement!(x, WS, cvec(b))
        @test !result.diverged
        @test result.accuracy < sqrt(eps())
    end

    @testset "a zero solution converges in the weighted norm" begin
        A = ComplexF64[2.0 1.0; 1.0 3.0]
        WS = workspace(A)
        x = cvec(ComplexF64[1.0e-12, -1.0e-12])
        weights = WeightedNorm(2)
        result = iterative_refinement!(x, WS, cvec(2), weights)
        @test !result.diverged
        @test all(iszero, x)
    end

    @testset "cancelling columns do not round away a small right-hand side" begin
        A = ComplexF64[
            1.0e18 1.0e18 1.0
            1.0 1.0 0.0
            0.0 1.0 0.0
        ]
        b = cvec(ComplexF64[1.0e-16, 0.0, 1.0])
        WS = workspace(A)
        x = cvec(ComplexF64[-1.0, 1.0, 0.0])
        result = iterative_refinement!(x, WS, b)
        @test !result.diverged
        @test x[1] == -1.0 + 0.0im
        @test x[2] == 1.0 + 0.0im
        @test x[3] ≈ 1.0e-16 + 0.0im rtol = 4 * eps()

        # Trailing cancelling columns (odd and even n >= 4).
        for n in (4, 5)
            An = Matrix{ComplexF64}(LinearAlgebra.I, n, n)
            An[1, n - 1] = 1.0e18
            An[1, n] = 1.0e18
            An[n - 1, n] = 1.0
            bn = zeros(ComplexF64, n)
            bn[1] = 1.0e-16
            bn[n] = 1.0
            xn = zeros(ComplexF64, n)
            xn[n - 1] = -1.0
            xn[n] = 1.0
            WSn = workspace(An)
            x_fs = cvec(xn)
            res_n = iterative_refinement!(x_fs, WSn, cvec(bn))
            @test !res_n.diverged
            @test x_fs[1] ≈ 1.0e-16 + 0.0im rtol = 4 * eps()
        end
    end
end

@testset "condition estimation across split-LU and extreme-pivot paths" begin
    rng = Random.MersenneTwister(0x71a2)
    for n in (2, 3, 4, 5, 6, 7, 8, 12, 17, 20)
        row_scales = exp10.(range(-3.0, 3.0; length = n))
        col_scales = exp10.(range(-2.0, 2.0; length = n))
        A = Diagonal(row_scales) *
            (randn(rng, ComplexF64, n, n) + 3.0 * LinearAlgebra.I) *
            Diagonal(col_scales)
        exact_cond = opnorm(A, Inf) * opnorm(inv(A), Inf)

        WS = workspace(A)
        est = cond(WS)
        @test isfinite(est) && est > 0.0
        @test est <= exact_cond * (1.0 + 1.0e-11)
        @test exact_cond <= n * est * (1.0 + 1.0e-11)

        b = cvec(randn(rng, ComplexF64, n))
        x = cvec(n)
        ldiv!(x, WS, b)
        @test collect(x) ≈ A \ collect(b) rtol = 1.0e-10
        ref = iterative_refinement!(x, WS, b)
        @test !ref.diverged
        @test collect(x) ≈ A \ collect(b) rtol = 1.0e-13

        WS_sc = workspace(A)
        skeel_row_scaling!(WS_sc, Vec{Float64}(ones(Float64, n)))
        apply_row_scaling!(WS_sc)
        @test cond(WS_sc) ≈ est rtol = 1.0e-12
        x_sc = cvec(n)
        ldiv!(x_sc, WS_sc, b)
        @test collect(x_sc) ≈ A \ collect(b) rtol = 1.0e-11
    end

    for σ in (1.0e-152, 1.0e152)
        A0 = randn(rng, ComplexF64, 5, 5) + 3.0 * LinearAlgebra.I
        b0 = cvec(σ .* randn(rng, ComplexF64, 5))
        WS0 = workspace(σ .* A0)
        x0 = cvec(5)
        ldiv!(x0, WS0, b0)
        @test collect(x0) ≈ (σ .* A0) \ collect(b0) rtol = 1.0e-11
        @test cond(WS0) ≈ cond(workspace(A0)) rtol = 1.0e-12
    end

    @test cond(workspace(randn(rng, ComplexF64, 6, 4))) == Inf
end

@testset "ExtendedLinearWorkspace SoA LU across sizes and scales" begin
    rng = Random.MersenneTwister(0x3a91)
    for n in (1, 2, 3, 5, 16, 32)
        A = ComplexDF64.(randn(rng, ComplexF64, n, n))
        b = ComplexDF64.(randn(rng, ComplexF64, n))
        W = HomotopyContinuationCore.ExtendedLinearWorkspace(n)
        W.A .= A
        W.residual .= b
        @test HomotopyContinuationCore.extended_factorize!(W)
        @test HomotopyContinuationCore.extended_ldiv!(W)
        x = Vector(W.correction)
        r = maximum(abs.(A * x .- b)) / (maximum(abs.(A)) * maximum(abs.(x)))
        @test Float64(r) < 1.0e-29
    end
    for σ in (1.0e-280, 1.0e280, 1.0e305)
        n = 6
        A = ComplexDF64.(randn(rng, ComplexF64, n, n) .* σ)
        b = ComplexDF64.(randn(rng, ComplexF64, n) .* σ)
        W = HomotopyContinuationCore.ExtendedLinearWorkspace(n)
        W.A .= A
        W.residual .= b
        @test HomotopyContinuationCore.extended_factorize!(W)
        @test HomotopyContinuationCore.extended_ldiv!(W)
        x = Vector(W.correction)
        r = maximum(abs.(A * x .- b)) / (maximum(abs.(A)) * maximum(abs.(x)))
        @test Float64(r) < 1.0e-29
    end
    # Exact-cancellation Schur update `c - a * b` where `real(a * b)` cancels to O(2^-54).
    let W = HomotopyContinuationCore.ExtendedLinearWorkspace(2)
        a = ComplexDF64(1.0 + 2.0^-27, 1.0 + 2.0^-26)
        b = ComplexDF64(1.0 + 2.0^-27, 1.0)
        c = ComplexDF64(DoubleF64(2.0^-54, 1.0e-34), DoubleF64(0.0))
        W.A[1, 1] = one(ComplexDF64)
        W.A[1, 2] = b
        W.A[2, 1] = a
        W.A[2, 2] = c
        W.residual[1] = one(ComplexDF64)
        W.residual[2] = one(ComplexDF64)
        @test HomotopyContinuationCore.extended_factorize!(W)
        @test HomotopyContinuationCore.extended_ldiv!(W)
        Amat = Matrix(W.A)
        x = Vector(W.correction)
        r = maximum(abs.(Amat * x .- Vector(W.residual))) /
            (maximum(abs.(Amat)) * maximum(abs.(x)))
        @test Float64(r) < 1.0e-29
    end
    W0 = HomotopyContinuationCore.ExtendedLinearWorkspace(4)
    @test !HomotopyContinuationCore.extended_ldiv!(W0)
    fill!(W0.A, zero(ComplexDF64))
    @test !HomotopyContinuationCore.extended_factorize!(W0)
    @test !HomotopyContinuationCore.extended_ldiv!(W0)
end

@testset "large MatrixWorkspace LAPACK and overdetermined QR" begin
    rng = Random.MersenneTwister(0x9f21)
    A = randn(rng, ComplexF64, 164, 164) + 10.0 * LinearAlgebra.I
    b = cvec(randn(rng, ComplexF64, 164))
    WS = workspace(A)
    x = cvec(164)
    ldiv!(x, WS, b)
    @test collect(x) ≈ A \ collect(b) rtol = 1.0e-12
    c = cond(WS)
    @test isfinite(c) && c > 1.0

    Aqr = randn(rng, ComplexF64, 200, 164)
    bqr = cvec(randn(rng, ComplexF64, 200))
    WSqr = workspace(Aqr)
    xqr = cvec(164)
    ldiv!(xqr, WSqr, bqr)
    @test collect(xqr) ≈ Aqr \ collect(bqr) rtol = 1.0e-12

    for σ in (1.0e-200, 1.0e200, 1.0e-310, 1.0e305)
        x_true = randn(rng, ComplexF64, 164)
        @test solve(workspace(σ .* Aqr), σ .* (Aqr * x_true)) ≈ x_true rtol = 1.0e-10
    end

    A0 = copy(Aqr)
    A0[:, 80] .= 0.0
    @test !all(isfinite, solve(workspace(A0), collect(bqr)))
    Anan = copy(Aqr)
    Anan[7, 90] = complex(NaN, 0.0)
    @test !all(isfinite, solve(workspace(Anan), collect(bqr)))
end
