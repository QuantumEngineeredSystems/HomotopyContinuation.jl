using Test
using StraightLinePrograms: FSVec
using HomotopyContinuationCore: @var, System, ParameterHomotopy,
    evaluate, evaluate!, target_parameters!

@testset "target_parameters! retargets the t = 0 end" begin
    @var x y a b
    F = System([a * x^2 + b * y - 1, x * y - a + b]; variables = [x, y], parameters = [a, b])
    p1 = ComplexF64[1.2 - 0.3im, -0.5 + 0.7im]
    p0 = ComplexF64[-0.4 + 0.8im, 1.5 - 0.2im]
    H = ParameterHomotopy(F, p1 => p0)
    xvals = ComplexF64[0.4 - 0.2im, -1.1 + 0.3im]
    u = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    target_parameters!(H, p1)
    evaluate!(u, H, FSVec{ComplexF64}(xvals), complex(0.0))
    @test u ≈ evaluate(F, xvals, p1) rtol = 1.0e-14
    @test_throws ArgumentError target_parameters!(H, ComplexF64[])
end
