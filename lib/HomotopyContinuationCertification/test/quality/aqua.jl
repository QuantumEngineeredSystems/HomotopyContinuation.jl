using Test
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using HomotopyContinuationCore: monodromy_certified_solutions
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(
        Cert;
        piracies = (; treat_as_own = [monodromy_certified_solutions]),
    )
end
