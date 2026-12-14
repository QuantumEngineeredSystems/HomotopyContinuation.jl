using Test
using HomotopyContinuationCore, NumericalAlgebraicGeometry
using DynamicPolynomials: @polyvar

@testset "system inputs" begin
    @testset "witness sets reject variable groups" begin
        @polyvar x y v w
        F = System([x * y - 2v * w, x^2 - 4v^2]; variable_groups = [[x, v], [y, w]])
        @test_throws "variable groups" solve(F, Witness(; dim = 0))
    end

    @testset "witness sets take composed systems" begin
        @polyvar x y
        line = System([x + y - 3])
        for input in (line, line ∘ System([x, y]))
            W = solve(input, Witness(; dim = 1); executor = SerialExecutor(), seed = UInt32(4), show_progress = false)
            @test degree(W) == 1
        end
    end

    @testset "witness sets reject non-polynomial equations" begin
        @var x y
        @test_throws ArgumentError solve(
            System([x / y - 1]; variables = [x, y]),
            Witness(; dim = 1); executor = SerialExecutor(), show_progress = false,
        )
    end

    @testset "regeneration supports rational expressions and rejects nonalgebraic variables" begin
        @var x y z
        polynomial = System([x^2 + y^2 - z, x + y + z - 1]; variables = [x, y, z])
        regeneration = solve(polynomial, Regeneration(); show_progress = false)
        @test degree.(regeneration) == [2]
        @test length(irreducible_components(solve(polynomial, IrreducibleDecomposition()))) == 1
        witness = solve(polynomial, Witness(; dim = 1); show_progress = false)
        @test degree(witness) == 2

        rational = System(
            [x^2 + y^2 - z, x / (y - 1) + y + z - 1];
            variables = [x, y, z],
        )
        @test degree.(solve(rational, Regeneration(); show_progress = false)) == [4]

        for equation in (
                sqrt(x) + y - 1,
                1 / sqrt(x) + y - 1,
                x / (1 + sqrt(x)) + y - 1,
                1 / sin(x) + y - 1,
            )
            F = System([equation, x * y - z]; variables = [x, y, z])
            @test_throws ArgumentError solve(F, Regeneration(); show_progress = false)
            @test_throws ArgumentError solve(F, IrreducibleDecomposition())
        end

        W = first(regeneration)
        for equation in (1 / sqrt(x), x / (1 + sqrt(y)))
            V = System([equation]; variables = [x, y, z])
            @test_throws ArgumentError intersect(W, V; show_progress = false)
        end
    end
end
