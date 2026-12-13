using Test
using SagbiHomotopy: column_hnf, integer_kernel_basis, lattice_index, toric_ideal_generators

@testset "Integer linear algebra and toric ideals" begin
    @testset "column_hnf and integer_kernel_basis" begin
        A = [
            1 1 1 1
            0 1 2 3
        ]
        H, U, r = column_hnf(A)
        @test r == 2
        @test BigInt.(A) * U == H
        @test all(iszero, H[:, 3:4])

        K = integer_kernel_basis(A)
        @test size(K) == (4, 2)
        @test all(iszero, BigInt.(A) * K)
    end

    @testset "lattice_index" begin
        # Diagonal (2, 2, 2) -> index 8
        @test lattice_index([2 0 0; 0 2 0; 0 0 2]) == 8
        # Unimodular -> index 1
        @test lattice_index([1 0 2; 0 1 3]) == 1
        # Rank deficient -> 0
        @test lattice_index([1 2; 2 4]) == 0
        # 2x2 with det 18
        @test lattice_index([3 -3; 3 3]) == 18
    end

    @testset "toric_ideal_generators" begin
        # Twisted cubic: (1, t, t^2, t^3) -> 3 quadratic generators
        A = [
            1 1 1 1
            0 1 2 3
        ]
        gens = toric_ideal_generators(A)
        @test length(gens) == 3
        for (u, v) in gens
            @test A * u == A * v
            @test all(>=(0), u)
            @test all(>=(0), v)
            @test all(i -> u[i] == 0 || v[i] == 0, eachindex(u))
        end

        # Full column rank -> trivial toric ideal
        I4 = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
        @test isempty(toric_ideal_generators(I4))

        # Segre P1 x P1: z1*z4 - z2*z3
        S = [
            1 1 1 1
            1 1 0 0
            1 0 1 0
        ]
        sgens = toric_ideal_generators(S)
        @test length(sgens) == 1
        u, v = sgens[1]
        @test S * u == S * v
        @test sum(u) == 2 && sum(v) == 2
    end
end
