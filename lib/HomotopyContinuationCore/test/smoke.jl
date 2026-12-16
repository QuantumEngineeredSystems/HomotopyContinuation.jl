using Test
using HomotopyContinuationCore:
    @var, AffineChart, AffineSubspace, CommonOptions, EndgameCode, EndgameOptions,
    HomotopyContinuationCore, NewtonCache, PathResult, PathRoute, PathWork, RunSettings,
    SerialExecutor, SlicedSystem, StopOnNonRegular, SubspaceCoords, SubspaceTracker,
    System, TotalDegree, TrackSeed, TrackerCode, TrackerOptions, TrackingPlan,
    algorithm_endgame_options, algorithm_tracker_options, endgame_options, extrinsic, init,
    is_real, is_success, newton, npaths, nsolutions, plan_route, set_parameters!,
    set_subspace!, slice, solution, solutions, solve, solve!, stops_after,
    sweep_subspace_paths, track!, track_segment!, tracker_options, translate, work_modules

@testset "HomotopyContinuationCore standalone solve" begin
    @var x y
    F = System([x^2 + y^2 - 5, x - y + 1])
    R = solve(F, TotalDegree(); seed = UInt32(1), show_progress = false)
    @test nsolutions(R) == 2
end

@testset "subspace sweep, set_subspace!, and SubspaceTracker segments" begin
    @var x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    L0 = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    L1 = translate(L0, ComplexF64[0.5])
    L2 = translate(L0, ComplexF64[-0.5])
    pts = [ComplexF64[2, -1], ComplexF64[-1, 2]]
    pts_orig = deepcopy(pts)
    run = RunSettings(; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)

    prs = sweep_subspace_paths(F, pts, L0 => [L1, L2], run; stop = StopOnNonRegular())
    @test pts == pts_orig
    @test length(prs) == 4
    @test all(is_success, prs)
    @test all(pr -> !stops_after(StopOnNonRegular(), pr), prs)
    @test isempty(sweep_subspace_paths(F, pts, L0 => AffineSubspace{ComplexF64}[], run))

    # StopOnNonRegular must stop on a failed path (and on a singular path).
    L_bad = AffineSubspace(ComplexF64[1 1], ComplexF64[1000.0])
    prs_fail = sweep_subspace_paths(
        F, [ComplexF64[NaN, NaN], pts[1]], L0 => [L_bad], run;
        stop = StopOnNonRegular(),
    )
    @test length(prs_fail) == 1
    @test !is_success(prs_fail[1])
    @test stops_after(StopOnNonRegular(), prs_fail[1])

    # set_subspace! updates SlicedSystem NewtonCache in place.
    nc = NewtonCache(SlicedSystem(F, L0, AffineChart()))
    r0 = newton(nc, pts[1])
    @test is_success(r0)
    @test set_subspace!(nc, L1) === nc
    r1 = newton(nc, solution(prs[1]))
    @test is_success(r1)
    E1 = extrinsic(L1)
    @test maximum(abs, E1.A * solution(r1) .- E1.b) < 1.0e-12
    @test_throws ArgumentError set_subspace!(NewtonCache(F), L1)
    @test_throws ArgumentError set_subspace!(nc, AffineSubspace(zeros(ComplexF64, 0, 2), ComplexF64[]))

    # SubspaceTracker track_segment! and seeded track! work in intrinsic and extrinsic coords.
    for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC)
        T = SubspaceTracker(F, L0 => L1; coords)
        x_cur = copy(pts[1])
        code1, sd1 = track_segment!(T, x_cur, TrackSeed())
        @test code1 == TrackerCode.SUCCESS
        set_parameters!(T, L1 => L0)
        code2 = track!(T, x_cur, sd1)
        @test code2 == EndgameCode.SUCCESS
        @test abs(x_cur[1]^2 + x_cur[2]^2 - 5) < 1.0e-10
        @test abs(x_cur[1] + x_cur[2] - 1) < 1.0e-10
        pr = PathResult(T)
        @test is_success(pr)
    end
end

module WorkModulesFixture
    using HomotopyContinuationCore: PathRoute, PathWork
    struct CustomRoute <: PathRoute end
    struct CustomWork <: PathWork{Int} end
end

@testset "is_real on SlicedSystem and work_modules" begin
    @var x y
    F_real = System([x^2 + y^2 - 5]; variables = [x, y])
    F_complex = System([x^2 + im * y^2 - 5]; variables = [x, y])
    L_real = AffineSubspace([1.0 1.0], [1.0])
    L_complex = AffineSubspace(ComplexF64[1.0 im], ComplexF64[1.0])

    @test is_real(slice(F_real, L_real))
    @test !is_real(slice(F_real, L_complex))
    @test !is_real(slice(F_complex, L_real))

    @test work_modules(WorkModulesFixture.CustomWork()) == (WorkModulesFixture,)
    plan = TrackingPlan(
        WorkModulesFixture.CustomRoute(),
        [ComplexF64[1.0]],
        Vector{Int}[],
        CommonOptions(TrackerOptions(), EndgameOptions()),
        RunSettings(; executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
    )
    mods = work_modules(plan)
    @test HomotopyContinuationCore in mods
    @test WorkModulesFixture in mods
    @test plan_route(plan) === WorkModulesFixture.CustomRoute()
    @test tracker_options(plan) == TrackerOptions()
    @test endgame_options(plan) == EndgameOptions()
end

module CustomStartAlgorithmFixture
    using Random: MersenneTwister
    using HomotopyContinuationCore:
        AbstractStartSystemAlgorithm, CommonOptions, HomotopyRoute, RunSettings,
        SolveCache, StraightLineHomotopy, System, TrackingPlan,
        algorithm_endgame_options, algorithm_tracker_options, degrees, random_gamma, seed,
        total_degree_start_solutions, variables
    import HomotopyContinuationCore: route_homotopy, solve_cache

    struct MinimalStartAlg <: AbstractStartSystemAlgorithm end

    struct MinimalStartRoute{S <: System} <: HomotopyRoute
        start::S
        target::S
        γ::ComplexF64
    end

    route_homotopy(r::MinimalStartRoute) = StraightLineHomotopy(r.start => r.target; gamma = r.γ)

    function solve_cache(F::System, alg::MinimalStartAlg, run::RunSettings)
        vars = collect(variables(F))
        degs = degrees(F)
        G = System([vars[i]^degs[i] - 1 for i in eachindex(vars)]; variables = vars)
        γ = random_gamma(MersenneTwister(seed(run)))
        route = MinimalStartRoute(G, F, γ)
        common = CommonOptions(algorithm_tracker_options(alg), algorithm_endgame_options(alg))
        plan = TrackingPlan(route, total_degree_start_solutions(degs), Vector{Int}[], common, run)
        return SolveCache(run, plan, alg)
    end
end

@testset "custom AbstractStartSystemAlgorithm and HomotopyRoute seam" begin
    alg = CustomStartAlgorithmFixture.MinimalStartAlg()
    @test algorithm_tracker_options(alg) == TrackerOptions()
    @test algorithm_endgame_options(alg) == EndgameOptions()

    @var x y
    F = System([x^2 + y^2 - 5, x - y + 1])
    @test npaths(F, alg; seed = UInt32(1)) == 2

    R = solve(F, alg; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
    @test nsolutions(R) == 2
    sols = sort(solutions(R); by = s -> real(s[1]))
    @test sols[1] ≈ [-2.0, -1.0] atol = 1.0e-10
    @test sols[2] ≈ [1.0, 2.0] atol = 1.0e-10

    ri = init(F, alg; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
    @test length(ri) == 2
    R2 = solve!(ri)
    @test nsolutions(R2) == 2
end
