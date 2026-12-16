using Test
using HomotopyContinuationCore: @var, System, solution, statistics
using HomotopyContinuationCertification: Certification, certify, certificates

@testset "Principal logarithm certification" begin
    @var x
    F = System([log(x)]; variables = [x])
    result = certify(
        F, [ComplexF64[1.0]],
        Certification(); show_progress = false,
    )
    @test statistics(result).certified == 1
    @test only(solution(only(certificates(result)))) ≈ 1
end
