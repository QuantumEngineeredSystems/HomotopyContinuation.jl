using Test
using LinearAlgebra: normalize
using Random: MersenneTwister
using HomotopyContinuationCore: @var, System, expand, solve, return_code
using NumericalAlgebraicGeometry: Witness
using HomotopyContinuationCertification: certify_membership, CertifiedMembershipCode

const MEMBER = CertifiedMembershipCode.MEMBER
const NOT_MEMBER = CertifiedMembershipCode.NOT_MEMBER

@var x y z
X = x - 1
Y = y - 1

witness_set(f, seed) =
    solve(System([f]; variables = [x, y]), Witness(; dim = 1); seed, show_progress = false)

codes(W, points, seed) = return_code.(certify_membership(W, points; seed))

# The singular point (1, 1) of each curve, and points at a distance from it. The
# default query radius is about 1.5e-8.
const DIRECTION = normalize(randn(MersenneTwister(7), ComplexF64, 2))
const POINTS = [ComplexF64[1, 1] .+ d .* DIRECTION for d in (0.0, 1.0e-9, 1.0e-7, 1.0e-5)]
const CURVES = [
    ("triple point", X^3 + Y^4 + X^2 * Y^2),
    ("triple point, expanded", expand(X^3 + Y^4 + X^2 * Y^2)),
    ("node", Y^2 - X^2 - X^3),
    ("cusp", Y^2 - X^3),
]

@testset "certify_membership near a singular point: $name" for (name, f) in CURVES
    for seed in UInt32(1):UInt32(5)
        on, near, mid, far = codes(witness_set(f, seed), POINTS, seed)
        @test on == MEMBER
        @test near == MEMBER
        @test mid != MEMBER
        @test far == NOT_MEMBER
    end
end

@testset "certify_membership at smooth points" begin
    for seed in UInt32(1):UInt32(5)
        @test codes(witness_set(Y^2 - X^3, seed), [ComplexF64[2, 2], ComplexF64[5, 9]], seed) ==
            [MEMBER, MEMBER]
        @test codes(witness_set(x + y - 2, seed), [ComplexF64[1, 1], ComplexF64[1, 1.1]], seed) ==
            [MEMBER, NOT_MEMBER]
    end
end

# The point lies about 8.5e-9 from the circle, within the query radius.
@testset "certify_membership gives one code over seeds" begin
    f = x^2 + y^2 - 2
    for seed in UInt32(1):UInt32(10)
        @test codes(witness_set(f, seed), [ComplexF64[1, 1 + 1.2e-8], ComplexF64[1, 1 + 1.0e-5]], seed) ==
            [MEMBER, NOT_MEMBER]
    end
end

@testset "certify_membership of a component of another dimension" begin
    F = System([x - 1, y - 1]; variables = [x, y, z])
    W = solve(F, Witness(; dim = 1); seed = UInt32(1), show_progress = false)
    @test codes(W, [ComplexF64[1, 1, 2], ComplexF64[1, 2, 2]], 1) ==
        [CertifiedMembershipCode.INCONCLUSIVE, NOT_MEMBER]
end

@testset "certify_membership rejects a projective witness set" begin
    F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
    W = solve(F, Witness(; dim = 1); seed = UInt32(1), show_progress = false)
    @test_throws ArgumentError certify_membership(W, ComplexF64[3, 4, 5]; seed = 1)
end

# `System` divides the gradient entry `2c x` by a power of two once `2c` exceeds 1e8;
# the zero `(±t, c t²)`, or `(±i t, -c t²)`, lies `t = 5e-7` from the point.
@testset "certify_membership of an equation with a large coefficient" begin
    c = 6.0e7
    t = 0.5e-6
    W = witness_set(c * x^2 - y, UInt32(1))
    for p in (ComplexF64[0, c * t^2], ComplexF64[0, -c * t^2])
        @test return_code(certify_membership(W, p; atol = 1.0e-6, rtol = 0.0, seed = 1)) ==
            MEMBER
    end
end

@testset "certify_membership decides each point of a batch alone" begin
    f = expand(X^3 + Y^4 + X^2 * Y^2)
    for seed in UInt32(1):UInt32(3)
        W = witness_set(f, seed)
        @test codes(W, POINTS, seed) == [codes(W, [p], seed)[1] for p in POINTS]
    end
end

# The witness points of a squared equation are not regular zeros, so Krawczyk's
# method certifies none and `MEMBER` is not proven.
@testset "certify_membership of a witness set that does not certify" begin
    W = witness_set((x^2 + y^2 - 2)^2, UInt32(1))
    @test codes(W, [ComplexF64[1, 1], ComplexF64[1, 2]], 1) ==
        [CertifiedMembershipCode.INCONCLUSIVE, NOT_MEMBER]
end
