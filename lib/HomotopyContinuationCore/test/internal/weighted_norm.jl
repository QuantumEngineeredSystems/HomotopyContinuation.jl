using Test
using HomotopyContinuationCore: WeightedNorm, satisfies_triangle_inequality

@testset "WeightedNorm of finite vectors" begin
    x = ComplexF64[3 + 4im, -1, 2im]
    y = ComplexF64[0, 1, -2im]
    w = WeightedNorm(3)
    @test w(x) == 5.0
    @test w(x, y) == 5.0
end

@testset "WeightedNorm yields NaN on a NaN coordinate" begin
    for i in 1:3
        x = ComplexF64[1, 2, 3]
        x[i] = complex(NaN, 0.0)
        y = zeros(ComplexF64, 3)
        w = WeightedNorm(3)
        @test isnan(w(x))
        @test isnan(w(x, y))
    end
end

@testset "WeightedNorm checks its arguments" begin
    w = WeightedNorm(3)
    @test_throws DimensionMismatch w([1.0, 2.0])
    @test_throws DimensionMismatch w([1.0, 2.0, 3.0], [1.0])
    @test_throws DimensionMismatch w([1.0, 2.0], [1.0, 2.0])
end

@testset "a WeightedNorm from given weights is a metric" begin
    w = WeightedNorm([2.0, 1 // 2])
    @test w([4.0, 1.0]) == 2.0
    @test w([4.0, 1.0], [2.0, 1.0]) == 1.0
    @test satisfies_triangle_inequality(w)
    @test satisfies_triangle_inequality(WeightedNorm(2))
    @test_throws ArgumentError WeightedNorm([1.0, 0.0])
    @test_throws ArgumentError WeightedNorm([1.0, Inf])
    @test_throws ArgumentError WeightedNorm([NaN])
end
