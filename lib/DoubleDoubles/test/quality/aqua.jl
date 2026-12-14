using Test
using DoubleDoubles: DoubleDoubles
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(DoubleDoubles)
end
