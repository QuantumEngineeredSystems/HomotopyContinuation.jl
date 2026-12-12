using Test
using HomotopyContinuation
using HomotopyContinuation: StraightLineHomotopy

@testset "Straight-line homotopy" begin
    @var x y
    G = System([x^2 - 1, y^2 - 1]; variables = [x, y])
    F = System([x^2 + y^2 - 5, x * y - 2]; variables = [x, y])

    @testset "tracks the start roots to the target roots" begin
        H = StraightLineHomotopy(G => F; gamma = cis(0.7))
        T = EndgameTracker(H)
        ends = [solution(track(T, [a, b])) for a in (-1, 1) for b in (-1, 1)]
        @test all(s -> maximum(abs, F(s)) < 1.0e-10, ends)
        @test length(unique(s -> round.(s; digits = 6), ends)) == 4
    end

    @testset "invalid inputs are rejected" begin
        @var z p
        @test_throws ArgumentError StraightLineHomotopy(G => F; gamma = 0)
        @test_throws ArgumentError StraightLineHomotopy(
            G => System([x^2 + z^2 - 5, x * z - 2]; variables = [x, z]),
        )
        @test_throws ArgumentError StraightLineHomotopy(
            G => System([x^2 - p, y - 1]; variables = [x, y], parameters = [p]),
        )
    end
end
