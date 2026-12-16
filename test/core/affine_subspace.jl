using Test, Random
using LinearAlgebra
using HomotopyContinuation
using HomotopyContinuation: ExtrinsicDescription, IntrinsicDescription, SubspaceCoords,
    ambient_dim, coord_change, extrinsic, geodesic, geodesic_distance,
    intrinsic, is_linear, rand_subspace!, translate

@testset "AffineSubspace round trips" begin
    Random.seed!(7)
    L = rand_subspace(5; dim = 2, seed = 7)
    @test dim(L) == 2
    @test codim(L) == 3
    @test ambient_dim(L) == 5

    u = randn(ComplexF64, 2)
    x = intrinsic(L).A * u + intrinsic(L).b
    @test norm(extrinsic(L).A * x - extrinsic(L).b) < 1.0e-13

    u2 = coord_change(L, SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC, x)
    x2 = coord_change(L, SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC, u2)
    @test x2 ≈ x atol = 1.0e-12
end

@testset "rand_subspace through a point" begin
    Random.seed!(8)
    x0 = randn(ComplexF64, 4)
    L = rand_subspace(length(x0); dim = 2, through = x0, seed = 8)
    @test norm(extrinsic(L).A * x0 - extrinsic(L).b) < 1.0e-12
end

@testset "rand_subspace argument validation" begin
    @test_throws ArgumentError rand_subspace(4)
    @test_throws ArgumentError rand_subspace(4; dim = 1, codim = 3)
    @test_throws ArgumentError rand_subspace(4; dim = 5)
    @test_throws ArgumentError rand_subspace(4; codim = -1)
    @test_throws ArgumentError rand_subspace(randn(ComplexF64, 4); dim = 1)
    @test_throws ArgumentError rand_subspace(4; dim = 1, through = randn(ComplexF64, 3))
end

@testset "coordinates need a definite choice" begin
    L = rand_subspace(4; dim = 2, seed = 1)
    @test_throws ArgumentError L(randn(ComplexF64, 4), SubspaceCoords.AUTO)
    @test_throws ArgumentError coord_change(
        L, SubspaceCoords.AUTO, SubspaceCoords.INTRINSIC, randn(ComplexF64, 4),
    )
    @test_throws ArgumentError translate(L, randn(ComplexF64, 3))
end

@testset "rand_subspace!" begin
    Random.seed!(21)
    A = zeros(ComplexF64, 3, 5)
    b = zeros(ComplexF64, 3)

    L = rand_subspace!(A, b; seed = 21)
    @test dim(L) == 2
    @test codim(L) == 3
    @test ambient_dim(L) == 5
    @test !is_linear(L)

    Llin = rand_subspace!(A, b; linear = true, seed = 22)
    @test is_linear(Llin)
    @test iszero(extrinsic(Llin).b)

    x0 = randn(ComplexF64, 5)
    Lx = rand_subspace!(A, b; through = x0, seed = 23)
    @test norm(extrinsic(Lx).A * x0 - extrinsic(Lx).b) < 1.0e-12

    Lray = rand_subspace!(A, b; linear = true, through = x0, seed = 24)
    @test is_linear(Lray)
    @test norm(extrinsic(Lray).A * x0) < 1.0e-12
    @test norm(extrinsic(Lray).A * (3.5 * x0)) < 1.0e-12

    kept = copy(extrinsic(Lray).A)
    rand_subspace!(A, b; seed = 25)
    @test extrinsic(Lray).A == kept

    @test_throws ArgumentError rand_subspace!(A, zeros(ComplexF64, 2))
    @test_throws ArgumentError rand_subspace!(A, b; through = randn(ComplexF64, 4))
end

@testset "translate" begin
    Random.seed!(9)
    L = rand_subspace(4; dim = 1, seed = 9)
    v = randn(ComplexF64, 3)
    Lt = translate(L, v)
    u = randn(ComplexF64, 1)
    x = intrinsic(Lt).A * u + intrinsic(Lt).b
    @test norm(extrinsic(Lt).A * x - extrinsic(Lt).b) < 1.0e-12
    @test extrinsic(Lt).b ≈ extrinsic(L).b + v atol = 1.0e-13
end

@testset "AffineSubspace API" begin
    Random.seed!(16)
    A = AffineSubspace([1 0 3; 2 1 3], [5, -2])
    @test dim(A) == dim(intrinsic(A)) == dim(extrinsic(A)) == 1
    @test codim(A) == codim(intrinsic(A)) == codim(extrinsic(A)) == 2
    @test ambient_dim(A) == 3
    @test startswith(sprint(show, A), "1-dim. affine linear subspace")
    @test intrinsic(A) isa IntrinsicDescription
    @test startswith(sprint(show, intrinsic(A)), "IntrinsicDescription")
    @test extrinsic(A) isa ExtrinsicDescription
    @test startswith(sprint(show, extrinsic(A)), "ExtrinsicDescription")

    u = rand(1)
    x = A(u, SubspaceCoords.INTRINSIC)
    @test coord_change(A, SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC, x) ≈ u rtol = 1.0e-12
    @test coord_change(A, SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC, u) ≈ x rtol = 1.0e-12
    @test norm(A(x, SubspaceCoords.EXTRINSIC)) ≈ 0 atol = 1.0e-14
    @test norm(ExtrinsicDescription(intrinsic(A))(x)) ≈ 0.0 atol = 1.0e-12

    B = rand_subspace(3; codim = 2, seed = 16)
    @test B != A
    copy!(B, A)
    @test extrinsic(B) == extrinsic(A)
    @test intrinsic(B) == intrinsic(A)
    @test B == A
    @test copy(A) == A
    @test copy(A) !== A

    C = rand_subspace(Float64, 3; dim = 1, seed = 17)
    @test C isa AffineSubspace{Float64}
    @test geodesic_distance(A, C) > 0
    γ = geodesic(A, C)
    γ1 = γ(1)
    @test ambient_dim(γ1) == ambient_dim(A)
    @test dim(γ1) == dim(A)

    A2 = translate(A, [1, 1])
    A3 = AffineSubspace(extrinsic(A).A, extrinsic(A).b + [1, 1])
    for L in (A2, A3)
        point = L(randn(ComplexF64, dim(L)), SubspaceCoords.INTRINSIC)
        other = L === A2 ? A3 : A2
        @test norm(other(point, SubspaceCoords.EXTRINSIC)) < 1.0e-12
    end

    x5 = randn(ComplexF64, 5)
    L2 = rand_subspace(length(x5); dim = 2, linear = true, through = x5, seed = 18)
    @test is_linear(L2)
    @test norm(L2(x5)) ≈ 0 atol = 1.0e-8
end

@testset "intersect subspaces" begin
    Random.seed!(17)
    L₁ = rand_subspace(7; codim = 2, seed = 17)
    L₂ = rand_subspace(7; codim = 3, seed = 18)
    L₃ = L₁ ∩ L₂
    @test codim(L₃) == 5
    @test dim(L₃) == 2
    @test ambient_dim(L₃) == 7
    E₃ = extrinsic(L₃)
    x = E₃.A \ E₃.b
    @test norm(L₁(x, SubspaceCoords.EXTRINSIC)) ≈ 0 atol = 1.0e-12
    @test norm(L₂(x, SubspaceCoords.EXTRINSIC)) ≈ 0 atol = 1.0e-12
    @test norm(L₃(x, SubspaceCoords.EXTRINSIC)) ≈ 0 atol = 1.0e-12
    @test_throws ArgumentError intersect(L₁, rand_subspace(6; codim = 2, seed = 19))
    @test_throws ArgumentError intersect(L₁, rand_subspace(7; codim = 6, seed = 20))
end

@testset "geodesic: consistent endpoint convention" begin
    Random.seed!(10)
    A = rand_subspace(4; dim = 1, seed = 10)
    B = rand_subspace(4; dim = 1, seed = 11)
    γ = geodesic(A, B)
    for (t, L) in ((1.0, A), (0.0, B))
        G = γ(t)
        u = randn(ComplexF64, 1)
        x = intrinsic(L)(u)
        @test norm(extrinsic(G)(x)) < 1.0e-8
    end
    @test geodesic_distance(A, B) ≈ geodesic_distance(B, A) atol = 1.0e-12
end

@testset "geodesic: subspaces sharing directions" begin
    # Two linear hyperplanes of C⁴ meet in a plane, so two principal angles
    # vanish. The geodesic keeps that plane fixed and reaches both endpoints to
    # working precision, which the membership test relies on.
    Random.seed!(0x0120)
    for i in 1:50
        A = rand_subspace(4; codim = 1, linear = true, seed = 2i)
        B = rand_subspace(4; codim = 1, linear = true, seed = 2i + 1)
        common = nullspace([extrinsic(A).A; extrinsic(B).A])
        @test geodesic_distance(A, A) < 1.0e-13
        γ = geodesic(A, B)
        for (t, L) in ((1.0, A), (0.0, B))
            x = L(randn(ComplexF64, dim(L)), SubspaceCoords.INTRINSIC)
            @test norm(extrinsic(γ(t)).A * x) < 1.0e-13
        end
        for t in (0.25, 0.5, 0.75)
            x = common * randn(ComplexF64, 2)
            @test norm(extrinsic(γ(t)).A * x) < 1.0e-13 * norm(x)
        end
    end
end

@testset "AffineSubspace endpoint dimensions" begin
    for L in (
            rand_subspace(3; dim = 0),
            rand_subspace(3; codim = 3),
        )
        @test dim(L) == 0
        @test codim(L) == 3
        @test ambient_dim(L) == 3
    end

    for L in (
            rand_subspace(3; dim = 3),
            rand_subspace(3; codim = 0),
        )
        @test dim(L) == 3
        @test codim(L) == 0
        @test ambient_dim(L) == 3
        @test is_linear(L)
    end

    x = ComplexF64[1, 2, 3]
    Lpoint = rand_subspace(length(x); dim = 0, through = x)
    @test dim(Lpoint) == 0
    @test norm(extrinsic(Lpoint).A * x - extrinsic(Lpoint).b) < 1.0e-12

    Lfull = rand_subspace(length(x); codim = 0, through = x)
    @test dim(Lfull) == 3
    @test codim(Lfull) == 0

    @test_throws ArgumentError rand_subspace(length(x); dim = 0, linear = true, through = x)

    Lzero = rand_subspace(3; dim = 0, linear = true, through = zeros(ComplexF64, 3))
    @test dim(Lzero) == 0
    @test is_linear(Lzero)
end

@testset "rand_subspace! through the zero vector" begin
    A = zeros(ComplexF64, 2, 3)
    b = zeros(ComplexF64, 2)
    x = zeros(ComplexF64, 3)

    L = rand_subspace!(A, b; linear = true, through = x)
    @test is_linear(L)
    @test all(isfinite, extrinsic(L).A)
    @test norm(extrinsic(L).A * x) == 0
end

@testset "rand_subspace! through a point at extreme scale" begin
    # |x|² overflows or underflows for these points; the subspace must still
    # contain the ray through x.
    Random.seed!(7)
    A = zeros(ComplexF64, 2, 3)
    b = zeros(ComplexF64, 2)
    for s in (exp2(700), exp2(-700))
        x = s .* randn(ComplexF64, 3)
        L = rand_subspace!(A, b; linear = true, through = x, seed = 7)
        @test all(isfinite, extrinsic(L).A)
        @test norm(extrinsic(L).A * (x ./ norm(x))) < 1.0e-12
    end
end

@testset "translate promotes coefficient type" begin
    L = rand_subspace(Float64, 4; dim = 1)
    δb = ComplexF64[0.2 + 0.3im, -0.7im, 1.1 - 0.4im]
    Lt = translate(L, δb)

    @test Lt isa AffineSubspace{ComplexF64}
    @test extrinsic(Lt).b ≈ ComplexF64.(extrinsic(L).b) + δb
    @test L isa AffineSubspace{Float64}
end

@testset "rand_subspace and rand_subspace! draw from their seed alone" begin
    Random.seed!(0x5eed)
    before = copy(Random.default_rng())
    L₁ = rand_subspace(4; dim = 2, seed = 3)
    L₂ = rand_subspace(4; dim = 2, seed = 3)
    @test extrinsic(L₁) == extrinsic(L₂)
    @test extrinsic(rand_subspace(4; dim = 2, seed = 4)) != extrinsic(L₁)
    @test extrinsic(rand_subspace(Float64, 4; dim = 2, seed = 3)) ==
        extrinsic(rand_subspace(Float64, 4; dim = 2, seed = 3))
    rand_subspace(4; dim = 2)
    A, b = zeros(ComplexF64, 2, 4), zeros(ComplexF64, 2)
    @test extrinsic(rand_subspace!(A, b; seed = 3)) == extrinsic(rand_subspace!(A, b; seed = 3))
    rand_subspace!(A, b)
    @test Random.default_rng() == before
    @test_throws ArgumentError rand_subspace(4; dim = 2, seed = -1)
    @test_throws ArgumentError rand_subspace!(A, b; seed = typemax(UInt32) + 1)
    @test_throws ArgumentError AffineSubspace([0.0 0.0], [0.0])
    @test_throws ArgumentError AffineSubspace([1.0 1.0; 1.0 1.0], [0.0, 0.0])
    @test_throws ArgumentError AffineSubspace([1.0 0.0], [NaN])
    @test_throws ArgumentError AffineSubspace([1.0 Inf], [0.0])

    # Geodesic midpoint stays orthogonal even when offsets have a large component
    # along the interpolated tangent directions.
    L_far1 = AffineSubspace([1.0 0.0 0.0], [1.0e8])
    L_far2 = AffineSubspace([0.0 1.0 0.0], [1.0e8])
    mid_far = geodesic(L_far1, L_far2)(0.5)
    @test geodesic_distance(mid_far, mid_far) < 1.0e-13
end
