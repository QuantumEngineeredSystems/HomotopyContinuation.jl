using Test
using HomotopyContinuation
using HomotopyContinuation: AbstractHomotopy, AffineChartHomotopy, CompileMode,
    StraightLineHomotopy, TrackerCode, is_failed, path_info, winding_number
import HomotopyContinuation: evaluate!, evaluate_and_jacobian!, taylor!

# Custom homotopy that implements only Float64 Jacobian/Taylor (and generic
# evaluate!), verifying the tracker guards full double-double Jacobians/Taylor
# for unsupported homotopies.
struct Float64OnlyCustomHomotopy <: AbstractHomotopy end
Base.size(::Float64OnlyCustomHomotopy) = (2, 2)
function evaluate!(u, ::Float64OnlyCustomHomotopy, x, t)
    u[1] = x[1] + x[2] - 1
    u[2] = x[1] + x[2] - 1 + 1.0e-12 * ((1 + t) * x[2] - 1)
    return nothing
end
function evaluate_and_jacobian!(
        u::AbstractVector{ComplexF64}, U::AbstractMatrix{ComplexF64},
        H::Float64OnlyCustomHomotopy, x::AbstractVector{ComplexF64}, t::ComplexF64,
    )
    evaluate!(u, H, x, t)
    U[1, 1] = 1.0
    U[1, 2] = 1.0
    U[2, 1] = 1.0
    U[2, 2] = 1.0 + 1.0e-12 * (1 + t)
    return nothing
end
function taylor!(
        u::AbstractVector{ComplexF64}, ::Val{K}, ::Float64OnlyCustomHomotopy,
        tx, t::ComplexF64,
    ) where {K}
    if K == 1
        u[1] = zero(ComplexF64)
        u[2] = 1.0e-12 * tx[2]
    elseif K == 2
        u[1] = zero(ComplexF64)
        u[2] = 1.0e-12 * tx[2][1]
    elseif K == 3
        u[1] = zero(ComplexF64)
        u[2] = 1.0e-12 * tx[2][2]
    end
    return nothing
end

@testset "Full double-double adaptive precision" begin
    @testset "ParameterHomotopy with Float64-singular Jacobian across compile modes" begin
        @var x y p q
        for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
            F = System(
                [x + y - 1, x + y - 1 + p * ((1 + q) * y - 1)];
                variables = [x, y], parameters = [p, q], compile = mode,
            )
            H = ParameterHomotopy(F, [2.0^-60, 1.0] => [2.0^-60, 0.0])

            r = track(Tracker(H), [0.5, 0.5])
            @test is_success(r)
            @test solution(r) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12

            info = path_info(H, [0.5, 0.5])
            @test is_success(info)
            @test any(step -> step.extended_prec, info)

            r_no_ext = track(
                Tracker(H; options = TrackerOptions(; extended_precision = false)),
                [0.5, 0.5],
            )
            @test is_failed(r_no_ext)
        end

        # Finite-but-inaccurate Float64 LU (κ ~ 1e16): init_newton! must still escalate.
        F16 = System(
            [x + y - 1, x + y - 1 + p * ((1 + q) * y - 1)];
            variables = [x, y], parameters = [p, q],
        )
        H16 = ParameterHomotopy(F16, [1.0e-16, 1.0] => [1.0e-16, 0.0])
        r16 = track(Tracker(H16), [0.5, 0.5])
        @test is_success(r16)
        @test solution(r16) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12
    end

    @testset "Downgrades back to Float64 when conditioning improves" begin
        @var x y p q
        F = System(
            [x + y - 1, x + y - 1 + p * ((1 + q) * y - 1)];
            variables = [x, y], parameters = [p, q],
        )
        # Starts with Float64-singular Jacobian (p = 2^-60) and moves to well-conditioned p = 1.
        H = ParameterHomotopy(F, [2.0^-60, 1.0] => [1.0, 0.0])

        r = track(Tracker(H), [0.5, 0.5])
        @test is_success(r)
        @test solution(r) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12

        info = path_info(H, [0.5, 0.5])
        @test is_success(info)
        @test any(step -> step.extended_prec, info)
        @test !last(info).extended_prec
    end

    @testset "StraightLineHomotopy, symbolic Homotopy, and AffineChartHomotopy" begin
        @var x y z t p q
        ε = 2.0^-60
        # Quadratic term `ε * y^2` does not fold into the `y` coefficient during
        # polynomial expansion, keeping the Jacobian nonsingular in double-double
        # while numerically singular in Float64.
        G = System([x + y - 1, x + y - 1 + ε * (4y^2 - 1)]; variables = [x, y])
        F = System([x + y - 1, x + y - 1 + ε * (y^2 - 1)]; variables = [x, y])
        H_sl = StraightLineHomotopy(G => F; gamma = 1.0 + 0.0im)
        r_sl = track(Tracker(H_sl), [0.5, 0.5])
        @test is_success(r_sl)
        @test solution(r_sl) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12
        @test is_failed(
            track(
                Tracker(H_sl; options = TrackerOptions(; extended_precision = false)),
                [0.5, 0.5],
            ),
        )

        H_sym = Homotopy([x + y - 1, x + y - 1 + ε * ((1 + 3t) * y^2 - 1)], t; variables = [x, y])
        r_sym = track(Tracker(H_sym), [0.5, 0.5])
        @test is_success(r_sym)
        @test solution(r_sym) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12

        F_hom = System(
            [x + y - z, (x + y - z) * z + p * ((1 + q) * y^2 - z^2)];
            variables = [x, y, z], parameters = [p, q],
        )
        H_chart = AffineChartHomotopy(
            ParameterHomotopy(F_hom, [ε, 3.0] => [ε, 0.0]),
            ComplexF64[0.0, 0.0, 1.0],
        )
        r_chart = track(Tracker(H_chart), [0.5, 0.5, 1.0])
        @test is_success(r_chart)
        @test solution(r_chart) ≈ ComplexF64[0.0, 1.0, 1.0] atol = 1.0e-12
    end

    @testset "Extended-precision stall detection" begin
        @test_throws ArgumentError TrackerOptions(; extended_precision_stall_steps = -1)
        @test_throws ArgumentError TrackerOptions(; extended_precision_stall_progress = -0.1)
        @test_throws ArgumentError TrackerOptions(; extended_precision_stall_progress = 1.0)
        @test_throws ArgumentError TrackerOptions(; extended_precision_stall_progress = NaN)

        @var x y p q
        F = System(
            [x + y - 1, x + y - 1 + p * ((1 + q) * y - 1)];
            variables = [x, y], parameters = [p, q],
        )
        H = ParameterHomotopy(F, [2.0^-60, 1.0] => [2.0^-60, 0.0])

        # With max_step_size = 0.02, 5 steps make at most 10% progress (< 50%), triggering stall.
        stall_opts = TrackerOptions(;
            max_step_size = 0.02,
            extended_precision_stall_steps = 5,
            extended_precision_stall_progress = 0.5,
        )
        info = path_info(H, [0.5, 0.5]; tracker_options = stall_opts)
        @test !is_success(info)
        @test return_code(info) == TrackerCode.TERMINATED_STEP_SIZE_TOO_SMALL
        @test length(info) <= 20

        # Disabling stall detection (0) lets the constrained step size finish.
        no_stall_opts = TrackerOptions(;
            max_step_size = 0.02,
            extended_precision_stall_steps = 0,
        )
        r = track(Tracker(H; options = no_stall_opts), [0.5, 0.5])
        @test is_success(r)
        @test solution(r) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12

        # m == 1 measures progress of the single step (does not unconditionally stall).
        one_step_ok = TrackerOptions(;
            max_step_size = 0.02,
            extended_precision_stall_steps = 1,
            extended_precision_stall_progress = 0.01,
        )
        r_one = track(Tracker(H; options = one_step_ok), [0.5, 0.5])
        @test is_success(r_one)
        @test solution(r_one) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-12

        # Jump-to-zero rewind in EndgameTracker must not trigger a spurious stall with m == 1.
        @var z
        res_eg = solve(
            System([(z - 10)^5]),
            TotalDegree(;
                tracker_options = TrackerOptions(;
                    extended_precision_stall_steps = 1,
                    extended_precision_stall_progress = 1.0e-4,
                ),
            );
            seed = UInt32(1), executor = SerialExecutor(), show_progress = false,
        )
        paths_eg = path_results(res_eg)
        @test length(paths_eg) == 5
        @test all(r -> is_singular(r) && winding_number(r) == 5, paths_eg)
    end

    @testset "Unsupported custom homotopy and overdetermined system guards" begin
        H_custom = Float64OnlyCustomHomotopy()
        r_custom = track(Tracker(H_custom), [0.5, 0.5])
        @test is_success(r_custom)
        @test solution(r_custom) ≈ ComplexF64[0.0, 1.0] atol = 1.0e-10

        @var x y a
        F_over = System(
            [x - a, y - 2a, x + y - 3a];
            variables = [x, y], parameters = [a],
        )
        res = solve(
            F_over,
            Continuation([[1.0, 2.0]], [1.0] => [3.0]);
            executor = SerialExecutor(), show_progress = false,
        )
        @test nsolutions(res) == 1
        @test only(solutions(res)) ≈ ComplexF64[3.0, 6.0] atol = 1.0e-10
    end
end
