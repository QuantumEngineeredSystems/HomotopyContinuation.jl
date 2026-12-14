using Test
using PolyhedralHomotopy: PolyhedralHomotopy
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(PolyhedralHomotopy)
end
