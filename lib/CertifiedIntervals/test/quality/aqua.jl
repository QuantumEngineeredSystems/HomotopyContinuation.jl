using Test
using CertifiedIntervals: CertifiedIntervals
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(CertifiedIntervals)
end
