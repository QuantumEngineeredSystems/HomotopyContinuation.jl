using Test
using LinearAlgebra: norm
using HomotopyContinuation: @var, System, StraightLineHomotopy,
    EndgameTracker, track, is_success, solution, condition_jacobian

@testset "regular endpoint landing and condition across even, odd, and overdetermined sizes" begin
    for n in (1, 2, 3, 5, 8)
        @var x[1:n]
        vars = collect(x)
        roots_start = [cis(0.5 * k) for k in 1:n]
        roots_target = [1.5 * cis(0.7 * k) for k in 1:n]
        G = System([vars[k]^2 - roots_start[k]^2 for k in 1:n]; variables = vars)
        F = System([vars[k]^2 - roots_target[k]^2 for k in 1:n]; variables = vars)
        eg = EndgameTracker(StraightLineHomotopy(G => F; gamma = 0.6 + 0.8im))
        res = track(eg, roots_start)
        @test is_success(res)
        @test isfinite(condition_jacobian(res)) && condition_jacobian(res) > 0.0
        @test norm(abs.(solution(res)) .- abs.(roots_target), Inf) < 1.0e-11
    end

    @var u v
    G_od = System([u - 1.0, v - 2.0, (u - 1.0) + (v - 2.0)]; variables = [u, v])
    F_od = System([u - 1.5, v + 0.5, (u - 1.5) + (v + 0.5)]; variables = [u, v])
    eg_od = EndgameTracker(StraightLineHomotopy(G_od => F_od; gamma = 0.8 + 0.6im))
    res_od = track(eg_od, ComplexF64[1.0, 2.0])
    @test is_success(res_od)
    @test isfinite(condition_jacobian(res_od)) && condition_jacobian(res_od) >= 1.0
    @test norm(solution(res_od) .- ComplexF64[1.5, -0.5], Inf) < 1.0e-11
end
