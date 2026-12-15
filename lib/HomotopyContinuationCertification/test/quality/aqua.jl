using Test
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(Cert)
end
