using Test
using HomotopyContinuationCore: InfNorm, EuclideanNorm, WeightedNorm,
    satisfies_triangle_inequality

@testset "norms of finite vectors" begin
    x = ComplexF64[3 + 4im, -1, 2im]
    y = ComplexF64[0, 1, -2im]
    w = WeightedNorm(3)
    @test InfNorm()(x) == 5.0
    @test InfNorm()(x, y) == 5.0
    @test w(x) == 5.0
    @test w(x, y) == 5.0
    @test EuclideanNorm()(x) ≈ sqrt(30.0)
    @test InfNorm()([1.0e-300, -2.0e-300]) == 2.0e-300
    @test InfNorm()([1.0e300, -2.0e300]) == 2.0e300
end

@testset "a NaN coordinate yields a NaN norm" begin
    for i in 1:3
        x = ComplexF64[1, 2, 3]
        x[i] = complex(NaN, 0.0)
        y = zeros(ComplexF64, 3)
        w = WeightedNorm(3)
        @test isnan(InfNorm()(x))
        @test isnan(InfNorm()(x, y))
        @test isnan(InfNorm()(y, x))
        @test isnan(w(x))
        @test isnan(w(x, y))
        @test isnan(EuclideanNorm()(x))
        @test isnan(EuclideanNorm()(x, y))
    end
    @test isnan(InfNorm()([1.0, NaN, 2.0]))
    @test isnan(InfNorm()([Inf, NaN]))
    @test isnan(InfNorm()([NaN, Inf]))
    @test isnan(InfNorm()([1.0e300, NaN]))
    @test isnan(InfNorm()([1.0e-300, NaN]))
    @test InfNorm()([1.0, Inf, 2.0]) == Inf
end

@testset "norm kernels check their arguments" begin
    w = WeightedNorm(3)
    @test InfNorm()(Float64[]) === 0.0
    @test InfNorm()(ComplexF64[], ComplexF64[]) === 0.0
    @test_throws DimensionMismatch InfNorm()([1.0, 5.0, 7.0], [1.0])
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
