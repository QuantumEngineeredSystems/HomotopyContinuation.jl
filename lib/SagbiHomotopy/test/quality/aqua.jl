using Test
using SagbiHomotopy: SagbiHomotopy as SH
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(
        SH;
        deps_compat = (; ignore = [:HomotopyContinuation]),
    )
end
