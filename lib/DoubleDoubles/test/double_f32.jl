using Test
using DoubleDoubles: DoubleF32, ComplexDF32

@testset "DoubleF32 and ComplexDF32 arithmetic" begin
    a = DoubleF32(1.0 / 3.0)
    b = DoubleF32(1.0 / 7.0)
    @test abs(Float64(a + b) - (1.0 / 3.0 + 1.0 / 7.0)) < 1.0e-13
    @test abs(Float64(a - b) - (1.0 / 3.0 - 1.0 / 7.0)) < 1.0e-13
    @test abs(Float64(a * b) - (1.0 / 21.0)) < 1.0e-13
    @test abs(Float64(a / b) - (7.0 / 3.0)) < 1.0e-13
    @test abs(Float64(sqrt(DoubleF32(2.0))) - sqrt(2.0)) < 1.0e-13

    z = ComplexDF32(a, b)
    w = z * inv(z)
    @test abs(Float64(real(w)) - 1.0) < 1.0e-13
    @test abs(Float64(imag(w))) < 1.0e-13
    @test isnan(real(inv(ComplexDF32(DoubleF32(NaN), DoubleF32(0.0)))))

    @test_throws ErrorException DoubleF32(1.0f0) + 1.0
end
