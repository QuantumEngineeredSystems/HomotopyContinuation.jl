using Test
using HomotopyContinuationCore: @var, System, TotalDegree, solve, nsolutions

@testset "HomotopyContinuationCore standalone solve" begin
    @var x y
    F = System([x^2 + y^2 - 5, x - y + 1])
    R = solve(F, TotalDegree(); seed = UInt32(1), show_progress = false)
    @test nsolutions(R) == 2
end
