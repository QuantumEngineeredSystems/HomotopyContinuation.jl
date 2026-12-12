using Test
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(
        NAG;
        deps_compat = (; ignore = [:HomotopyContinuation]),
    )
end
