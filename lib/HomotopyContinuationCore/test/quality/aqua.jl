using Test
using HomotopyContinuationCore: HomotopyContinuationCore
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(HomotopyContinuationCore)
end
