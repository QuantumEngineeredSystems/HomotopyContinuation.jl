using Test
using CommonSolve: CommonSolve
using DynamicPolynomials: @polyvar
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuation
using HomotopyContinuation: SubspaceCoords, fix_parameters, npaths, path_number, restrict,
    select_paths
using HomotopyContinuationCore: HomotopyContinuationCore

include("../helpers/solution_sets.jl")

const HC = HomotopyContinuation

@testset "GPU executor public behavior" begin
    @polyvar x y z a b
    backend = KernelAbstractions.CPU()

    @testset "constructor, accessors, and show" begin
        exec = GPUExecutor(backend)
        @test HC.gpu_backend(exec) === backend
        @test HC.gpu_precision(exec) == GPUPrecision.FLOAT64
        @test HC.fallback_executor(exec) == ThreadedExecutor()
        @test HC.batch_size(exec) == typemax(Int)
        @test HC.workgroup_size(exec) == 64
        @test HC.min_gpu_paths(exec) == 512
        @test occursin("GPUExecutor(", sprint(show, exec))
        @test !occursin("precision =", sprint(show, exec))

        custom = GPUExecutor(
            backend;
            precision = GPUPrecision.FLOAT32,
            fallback = SerialExecutor(),
            batch_size = 16,
            workgroup_size = 32,
            min_gpu_paths = 4,
        )
        @test HC.gpu_precision(custom) == GPUPrecision.FLOAT32
        @test HC.fallback_executor(custom) == SerialExecutor()
        @test HC.batch_size(custom) == 16
        @test HC.workgroup_size(custom) == 32
        @test HC.min_gpu_paths(custom) == 4
        s = sprint(show, custom)
        @test occursin("GPUPrecision.FLOAT32", s)
        @test occursin("fallback = SerialExecutor()", s)
        @test occursin("batch_size = 16", s)
        @test occursin("workgroup_size = 32", s)
        @test occursin("min_gpu_paths = 4", s)

        @test_throws ArgumentError GPUExecutor(backend; batch_size = 0)
        @test_throws ArgumentError GPUExecutor(backend; workgroup_size = 0)
        @test_throws ArgumentError GPUExecutor(backend; min_gpu_paths = 0)
        @test_throws ArgumentError GPUExecutor(backend; fallback = exec)
        @test_throws ArgumentError GPUExecutor(backend; fallback = DistributedExecutor())
        err = try
            GPUExecutor(:not_a_backend)
        catch e
            e
        end
        @test err isa ArgumentError && !occursin("extension", err.msg)
    end

    F_sq = System([x^2 + y^2 - 5, x * y - 2])
    F_over = System([x^2 + y^2 - 5, x * y - 2, x + y - 3]; variables = [x, y])
    F_proj = System([x^2 + y^2 - 5 * z^2, x * y - 2 * z^2]; variables = [x, y, z])
    F_mhom = System([x * y - 2, x^2 + y - 5]; variable_groups = [[x], [y]])
    F_sing = System([(x - 1)^2, y - 2])
    F_illcond = System([(x - 1)^2 - 1.0e-12, y - 2])
    F_inf = System([x^2 + y^2 - 1, x^2 + y^2 + x - 2])
    G_start = System([x^2 - 1, y^2 - 1])
    F_param = System([x^2 + y^2 - a, x * y - b]; variables = [x, y], parameters = [a, b])
    F_proj_param = System(
        [x^2 + y^2 - a * z^2, x * y - b * z^2]; variables = [x, y, z], parameters = [a, b],
    )
    F_torus = System([x * (x - 1), y^2 - 4]; variables = [x, y])

    p0 = [5.0 + 0im, 2.0 + 0im]
    p1 = [10.0 + 0im, 3.0 + 0im]
    starts_G = solutions(
        solve(G_start, TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
    )
    starts_p = solutions(
        solve(
            fix_parameters(F_param, p0), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        ),
    )
    sweep_targets = [[5.0 + k + 0im, 2.0 + 0.1 * k + 0im] for k in 1:3]

    ref_sq = solve(F_sq, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_over = solve(F_over, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_proj = solve(F_proj, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_mhom = solve(F_mhom, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_sing = solve(F_sing, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_illcond = solve(F_illcond, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_inf = solve(F_inf, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_st = solve(F_sq, Continuation(starts_G, G_start); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_param = solve(F_param, Continuation(starts_p, p0 => p1); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_sweep = solve(F_param, ParameterSweep(starts_p, p0 => sweep_targets); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_poly_sq = solve(F_sq, Polyhedral(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_poly_over = solve(F_over, Polyhedral(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    ref_poly_torus = solve(F_torus, Polyhedral(; only_torus = true); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
    starts_proj_p = solutions(
        solve(
            fix_parameters(F_proj_param, p0), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        ),
    )

    @testset "precision = $prec" for prec in (
            GPUPrecision.FLOAT64, GPUPrecision.MIXED, GPUPrecision.FLOAT32,
        )
        exec = GPUExecutor(
            backend;
            precision = prec,
            fallback = SerialExecutor(),
            min_gpu_paths = 1,
            batch_size = 2,
            workgroup_size = 64,
        )

        @testset "TotalDegree routes" begin
            r_sq = solve(F_sq, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test npaths(r_sq) == npaths(ref_sq)
            @test nsolutions(r_sq) == 4
            @test same_solution_set(solutions(r_sq), solutions(ref_sq))
            @test all(pr -> residual(pr) < 1.0e-10, path_results(r_sq))

            r_over = solve(F_over, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_over) == nsolutions(ref_over) == 2
            @test same_solution_set(solutions(r_over), solutions(ref_over))

            r_proj = solve(F_proj, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_proj) == nsolutions(ref_proj) == 4

            r_mhom = solve(F_mhom, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_mhom) == nsolutions(ref_mhom)
            @test same_solution_set(solutions(r_mhom), solutions(ref_mhom))

            r_sing = solve(F_sing, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_sing; singularity = Singularity.ANY) ==
                nsolutions(ref_sing; singularity = Singularity.ANY) == 1
            @test count(is_singular, path_results(r_sing)) ==
                count(is_singular, path_results(ref_sing))

            r_ill = solve(F_illcond, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_ill; singularity = Singularity.ANY) ==
                nsolutions(ref_illcond; singularity = Singularity.ANY) == 2
            @test same_solution_set(
                solutions(r_ill; singularity = Singularity.ANY),
                solutions(ref_illcond; singularity = Singularity.ANY);
                atol = 1.0e-6,
            )

            r_inf = solve(F_inf, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_inf) == nsolutions(ref_inf) == 0
            @test count(is_at_infinity, path_results(r_inf)) ==
                count(is_at_infinity, path_results(ref_inf))
        end

        @testset "Continuation and ParameterSweep" begin
            r_st = solve(F_sq, Continuation(starts_G, G_start); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_st) == 4
            @test same_solution_set(solutions(r_st), solutions(ref_st))

            r_param = solve(F_param, Continuation(starts_p, p0 => p1); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_param) == 4
            @test same_solution_set(solutions(r_param), solutions(ref_param))

            r_sweep = solve(F_param, ParameterSweep(starts_p, p0 => sweep_targets); executor = exec, seed = UInt32(42), show_progress = false)
            @test length(r_sweep) == length(ref_sweep) == 3
            for k in eachindex(r_sweep, ref_sweep)
                @test same_solution_set(solutions(r_sweep[k][1]), solutions(ref_sweep[k][1]))
                @test r_sweep[k][2] == ref_sweep[k][2]
            end
        end

        @testset "Polyhedral routes" begin
            r_poly = solve(F_sq, Polyhedral(); executor = exec, seed = UInt32(42), show_progress = false)
            @test npaths(r_poly) == npaths(ref_poly_sq)
            @test nsolutions(r_poly) == 4
            @test same_solution_set(solutions(r_poly), solutions(ref_poly_sq))
            @test all(pr -> residual(pr) < 1.0e-10, path_results(r_poly))

            r_poly_over = solve(F_over, Polyhedral(); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_poly_over) == nsolutions(ref_poly_over) == 2
            @test same_solution_set(solutions(r_poly_over), solutions(ref_poly_over))

            r_poly_torus = solve(F_torus, Polyhedral(; only_torus = true); executor = exec, seed = UInt32(42), show_progress = false)
            @test nsolutions(r_poly_torus) == nsolutions(ref_poly_torus) == 2
            @test same_solution_set(solutions(r_poly_torus), solutions(ref_poly_torus))

            it_poly = CommonSolve.init(F_sq, Polyhedral(); executor = exec, seed = UInt32(42), show_progress = false)
            mask_poly = select_paths(pr -> isodd(path_number(pr)), it_poly)
            r_poly_sel = CommonSolve.solve!(restrict(it_poly, mask_poly))
            @test npaths(r_poly_sel) == count(mask_poly)
            @test all(is_success, path_results(r_poly_sel))
        end

        @testset "Monodromy routes" begin
            r_mono = solve(
                F_param, Monodromy([starts_p[1]], p0; max_loops_no_progress = 4);
                executor = exec, seed = UInt32(11), show_progress = false,
            )
            @test nsolutions(r_mono) == 4
            @test same_solution_set(solutions(r_mono), starts_p)

            r_mono_proj = solve(
                F_proj_param, Monodromy([starts_proj_p[1]], p0; max_loops_no_progress = 4);
                executor = exec, seed = UInt32(11), show_progress = false,
            )
            @test nsolutions(r_mono_proj) == 4
        end

        @testset "early_stop_callback and select_paths" begin
            r_stop = solve(
                F_sq, TotalDegree(; early_stop_callback = _ -> true);
                executor = exec, seed = UInt32(42), show_progress = false,
            )
            @test 0 < npaths(r_stop) < npaths(ref_sq)
            @test statistics(r_stop).failed == 0

            it = CommonSolve.init(F_sq, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
            mask = select_paths(pr -> isodd(path_number(pr)), it)
            sel = restrict(it, mask)
            r_sel = CommonSolve.solve!(sel)
            @test npaths(r_sel) == 2
            @test path_number.(path_results(r_sel)) == [1, 3]
        end
    end

    @testset "fallback routes and ResultIterator contract" begin
        exec_hi = GPUExecutor(backend; fallback = SerialExecutor(), min_gpu_paths = 512, workgroup_size = 64)
        r_small = solve(F_sq, TotalDegree(); executor = exec_hi, seed = UInt32(42), show_progress = false)
        @test same_solution_set(solutions(r_small), solutions(ref_sq))

        exec_lo = GPUExecutor(backend; fallback = SerialExecutor(), min_gpu_paths = 1, workgroup_size = 64)

        exec_overlap = GPUExecutor(
            backend;
            fallback = ThreadedExecutor(; ntasks = min(2, Threads.nthreads())),
            min_gpu_paths = 1,
            batch_size = 2,
            workgroup_size = 64,
        )
        r_overlap = solve(F_sq, TotalDegree(); executor = exec_overlap, seed = UInt32(42), show_progress = false)
        @test same_solution_set(solutions(r_overlap), solutions(ref_sq))


        C = System([x + y, x - 2]) ∘ System([y^2 + 2 * x + 3, x - 1])
        r_comp = solve(C, TotalDegree(); executor = exec_lo, seed = UInt32(17), show_progress = false)
        r_comp_ref = solve(C, TotalDegree(); executor = SerialExecutor(), seed = UInt32(17), show_progress = false)
        @test same_solution_set(solutions(r_comp), solutions(r_comp_ref))

        r_mono_hi = solve(
            F_param, Monodromy([starts_p[1]], p0; max_loops_no_progress = 3);
            executor = exec_hi, seed = UInt32(11), show_progress = false,
        )
        @test nsolutions(r_mono_hi) == 4

        # Row-equilibrated LU on a badly scaled system.
        F_scaled = System([1.0e10 * (x^2 + y - 1), 1.0e-4 * (x * y - 0.5)])
        ref_scaled = solve(F_scaled, TotalDegree(); executor = SerialExecutor(), seed = UInt32(42), show_progress = false)
        r_scaled64 = solve(F_scaled, TotalDegree(); executor = exec_lo, seed = UInt32(42), show_progress = false)
        @test same_solution_set(solutions(r_scaled64), solutions(ref_scaled))
        exec_f32 = GPUExecutor(
            KernelAbstractions.CPU();
            precision = GPUPrecision.FLOAT32,
            fallback = SerialExecutor(),
            min_gpu_paths = 1,
            workgroup_size = 64,
        )
        r_scaled32 = solve(F_scaled, TotalDegree(); executor = exec_f32, seed = UInt32(42), show_progress = false)
        @test same_solution_set(solutions(r_scaled32), solutions(ref_scaled))

        # Transcendental system exercises the full AllOps SLP dispatch path.
        @var u v q
        F_trans = System([exp(u) + v - q, u + cos(v) - 2.0]; variables = [u, v], parameters = [q])
        p_t0 = ComplexF64[exp(1.0)]
        p_t1 = ComplexF64[exp(1.0) + 0.3 + 0.1im]
        x_t0 = ComplexF64[1.0, 0.0]
        ref_t = solve(
            F_trans, Continuation([x_t0], p_t0 => p_t1);
            executor = SerialExecutor(), seed = UInt32(9), show_progress = false,
        )
        r_t64 = solve(
            F_trans, Continuation([x_t0], p_t0 => p_t1);
            executor = exec_lo, seed = UInt32(9), show_progress = false,
        )
        r_t32 = solve(
            F_trans, Continuation([x_t0], p_t0 => p_t1);
            executor = exec_f32, seed = UInt32(9), show_progress = false,
        )
        @test nsolutions(r_t64) == nsolutions(ref_t) == 1
        @test nsolutions(r_t32) == nsolutions(ref_t) == 1
        @test same_solution_set(solutions(r_t64), solutions(ref_t))
        @test same_solution_set(solutions(r_t32), solutions(ref_t))

        # Cooperative shared-memory LU tiers (n = 8, 18, 36 > 32) in FP64 and FP32.
        @testset "cooperative SMEM LU (n = $n_dim)" for n_dim in (8, 18, 36)
            @var w[1:n_dim] q_coop
            F_coop = System(
                [w[i]^2 + 0.1 * w[mod1(i + 1, n_dim)] - q_coop for i in 1:n_dim];
                variables = collect(w),
                parameters = [q_coop],
            )
            x0_coop = fill(ComplexF64(1.0), n_dim)
            p0_coop = ComplexF64[1.1]
            p1_coop = ComplexF64[1.5 + 0.2im]
            ref_coop = solve(
                F_coop, Continuation([x0_coop], p0_coop => p1_coop);
                executor = SerialExecutor(), seed = UInt32(13), show_progress = false,
            )
            r_coop64 = solve(
                F_coop, Continuation([x0_coop], p0_coop => p1_coop);
                executor = exec_lo, seed = UInt32(13), show_progress = false,
            )
            r_coop32 = solve(
                F_coop, Continuation([x0_coop], p0_coop => p1_coop);
                executor = exec_f32, seed = UInt32(13), show_progress = false,
            )
            @test nsolutions(r_coop64) == nsolutions(ref_coop) == 1
            @test nsolutions(r_coop32) == nsolutions(ref_coop) == 1
            @test same_solution_set(solutions(r_coop64), solutions(ref_coop))
            @test same_solution_set(solutions(r_coop32), solutions(ref_coop))
        end

        # Ill-conditioned algebraic roots exercise compacted on-device ComplexDF64 IR polish.
        F_ill = System([(x - 1.0)^2 - 1.0e-14, (y - 2.0)^2 - 1.0e-14])
        ref_ill = solve(F_ill, TotalDegree(); executor = SerialExecutor(), seed = UInt32(7), show_progress = false)
        r_ill64 = solve(F_ill, TotalDegree(); executor = exec_lo, seed = UInt32(7), show_progress = false)
        exec_mixed = GPUExecutor(
            backend;
            precision = GPUPrecision.MIXED,
            fallback = SerialExecutor(),
            min_gpu_paths = 1,
            workgroup_size = 64,
        )
        r_ill_mix = solve(F_ill, TotalDegree(); executor = exec_mixed, seed = UInt32(7), show_progress = false)
        @test nsolutions(r_ill64) == nsolutions(ref_ill) == 4
        @test nsolutions(r_ill_mix) == nsolutions(ref_ill) == 4
        @test same_solution_set(solutions(r_ill64), solutions(ref_ill); atol = 1.0e-6)
        @test same_solution_set(solutions(r_ill_mix), solutions(ref_ill); atol = 1.0e-6)

        # On-device singular endgame (Cauchy circle + zero-recompile LVZ corank-1 deflation)
        # and valuation AT_INFINITY detection.
        r_sing64 = solve(F_sing, TotalDegree(); executor = exec_lo, seed = UInt32(42), show_progress = false)
        sing_prs = filter(is_success, path_results(r_sing64))
        @test length(sing_prs) == 2
        @test all(is_singular, sing_prs)
        @test all(pr -> residual(pr) < 1.0e-12, sing_prs)
        @test all(pr -> maximum(abs.(solution(pr) .- ComplexF64[1.0, 2.0])) < 1.0e-10, sing_prs)

        r_inf64 = solve(F_inf, TotalDegree(); executor = exec_lo, seed = UInt32(42), show_progress = false)
        @test count(is_at_infinity, path_results(r_inf64)) == count(is_at_infinity, path_results(ref_inf))
        @test same_solution_set(solutions(r_inf64), solutions(ref_inf); atol = 1.0e-4)

        @var mw[1:4] mc[1:4] md[1:4]
        F_mono4 = System(
            [mw[i]^2 + mc[i] * mw[mod1(i + 1, 4)] - md[i] for i in 1:4];
            variables = collect(mw),
            parameters = vcat(collect(mc), collect(md)),
        )
        x_m4 = ComplexF64[1.1 + 0.2im, -0.7 + 0.4im, 0.5 - 0.9im, -1.2 - 0.3im]
        c_m4 = ComplexF64[0.3 + 0.1im, -0.4 + 0.2im, 0.2 - 0.5im, 0.6 + 0.3im]
        d_m4 = ComplexF64[x_m4[i]^2 + c_m4[i] * x_m4[mod1(i + 1, 4)] for i in 1:4]
        p_m4 = vcat(c_m4, d_m4)
        exec_mono_wave = GPUExecutor(
            backend;
            fallback = SerialExecutor(),
            min_gpu_paths = 8,
            batch_size = 64,
            workgroup_size = 64,
        )
        r_m4 = solve(
            F_mono4, Monodromy([x_m4], p_m4; target_solutions_count = 16);
            executor = exec_mono_wave, seed = UInt32(7), show_progress = false,
        )
        @test nsolutions(r_m4) == 16

        loop_schedule(r) = (
            nsolutions(r), return_code(r), statistics(r).generated_loops,
            statistics(r).tracked_loops, statistics(r).fruitless_bound,
        )
        schedules = map(
            (SerialExecutor(), ThreadedExecutor(), exec_mono_wave),
        ) do e
            loop_schedule(
                solve(
                    F_mono4, Monodromy([x_m4], p_m4; max_loops_no_progress = 5);
                    executor = e, seed = UInt32(7), show_progress = false,
                ),
            )
        end
        @test allequal(schedules)

        # Symbolic Homotopy(h, t) lowers directly to ParameterRoute / GPUParameterSpec.
        @var hx hy ht
        u_arc = (1 - ht) * (1 + (0.4 + 0.5im) * ht)
        H_sym = Homotopy(
            [hx^2 + u_arc * hy - 1, hy^2 + u_arc * hx - 4], ht;
            variables = [hx, hy],
        )
        starts_sym = [
            ComplexF64[1.0, 2.0], ComplexF64[1.0, -2.0],
            ComplexF64[-1.0, 2.0], ComplexF64[-1.0, -2.0],
        ]
        ref_sym = solve(
            H_sym, Continuation(starts_sym);
            executor = SerialExecutor(), seed = UInt32(19), show_progress = false,
        )
        r_sym64 = solve(
            H_sym, Continuation(starts_sym);
            executor = exec_lo, seed = UInt32(19), show_progress = false,
        )
        r_sym_mix = solve(
            H_sym, Continuation(starts_sym);
            executor = exec_mixed, seed = UInt32(19), show_progress = false,
        )
        r_sym32 = solve(
            H_sym, Continuation(starts_sym);
            executor = exec_f32, seed = UInt32(19), show_progress = false,
        )
        @test nsolutions(r_sym64) == nsolutions(ref_sym) == 4
        @test nsolutions(r_sym_mix) == nsolutions(ref_sym) == 4
        @test nsolutions(r_sym32) == nsolutions(ref_sym) == 4
        @test same_solution_set(solutions(r_sym64), solutions(ref_sym))
        @test same_solution_set(solutions(r_sym_mix), solutions(ref_sym))
        @test same_solution_set(solutions(r_sym32), solutions(ref_sym))

        # SubspaceRoute (intrinsic and extrinsic Grassmannian geodesic) across precisions.
        F_curve = System([x^2 + y^2 + z^2 - 1, x * y - z + 0.25]; variables = [x, y, z])
        L1 = rand_subspace(3; dim = 2)
        L2 = rand_subspace(3; dim = 2)
        slice_res = solve(
            slice(F_curve, L1), TotalDegree();
            executor = SerialExecutor(), seed = UInt32(23), show_progress = false,
        )
        curve_starts = solutions(slice_res)
        ref_sub_in = solve(
            F_curve, Continuation(curve_starts, L1 => L2; coords = SubspaceCoords.INTRINSIC);
            executor = SerialExecutor(), seed = UInt32(23), show_progress = false,
        )
        for ex in (exec_lo, exec_mixed, exec_f32)
            r_in = solve(
                F_curve, Continuation(curve_starts, L1 => L2; coords = SubspaceCoords.INTRINSIC);
                executor = ex, seed = UInt32(23), show_progress = false,
            )
            r_ex = solve(
                F_curve, Continuation(curve_starts, L1 => L2; coords = SubspaceCoords.EXTRINSIC);
                executor = ex, seed = UInt32(23), show_progress = false,
            )
            @test nsolutions(r_in) == nsolutions(ref_sub_in) == 4
            @test nsolutions(r_ex) == nsolutions(ref_sub_in) == 4
            @test same_solution_set(solutions(r_in), solutions(ref_sub_in))
            @test same_solution_set(solutions(r_ex), solutions(ref_sub_in))
        end

        it = CommonSolve.init(F_sq, TotalDegree(); executor = exec_lo, seed = UInt32(42), show_progress = false)
        @test_throws ArgumentError HomotopyContinuationCore.replay_ntasks(it)
        @test_throws ArgumentError HomotopyContinuationCore.foreach_path((s, k, pr) -> nothing, () -> nothing, it)

        @testset "ProductStart and foreach_path_view streaming on GPUExecutor" begin
            @polyvar u1 v1 u2 v2
            δ, Γ, λ, β, J = 0.25, 0.1, 0.35, 0.75, 0.12
            G1 = System(
                [
                    (δ + im * Γ) * u1 + λ * v1 + β * u1^2 * v1,
                    (δ - im * Γ) * v1 + λ * u1 + β * u1 * v1^2,
                ];
                variables = [u1, v1],
            )
            r1 = solutions(solve(G1, TotalDegree(); executor = SerialExecutor(), show_progress = false))
            G2 = System(
                [
                    (δ + im * Γ) * u1 + λ * v1 + β * u1^2 * v1,
                    (δ - im * Γ) * v1 + λ * u1 + β * u1 * v1^2,
                    (δ + im * Γ) * u2 + λ * v2 + β * u2^2 * v2,
                    (δ - im * Γ) * v2 + λ * u2 + β * u2 * v2^2,
                ];
                variables = [u1, v1, u2, v2],
            )
            F_duff = System(
                [
                    (δ + im * Γ) * u1 + β * u1^2 * v1 + J * u2 - 0.3,
                    (δ - im * Γ) * v1 + β * u1 * v1^2 + J * v2 - 0.3,
                    (δ + im * Γ) * u2 + β * u2^2 * v2 + J * u1 - 0.25,
                    (δ - im * Γ) * v2 + β * u2 * v2^2 + J * v1 - 0.25,
                ];
                variables = [u1, v1, u2, v2],
            )
            starts = CartesianProductStarts([[1, 2], [3, 4]], [r1, r1])
            alg = ProductStart(G2, starts)
            for prec in (GPUPrecision.FLOAT64, GPUPrecision.MIXED, GPUPrecision.FLOAT32)
                exec_p = GPUExecutor(
                    backend; precision = prec, fallback = SerialExecutor(),
                    batch_size = 8, min_gpu_paths = 1,
                )
                ri = CommonSolve.init(F_duff, alg; executor = exec_p, seed = UInt32(23), show_progress = false)
                n_ok = Ref(0)
                n_inf = Ref(0)
                n_fail = Ref(0)
                HC.foreach_path_view(
                    (st, k, pv) -> begin
                        if is_success(pv)
                            st[1][] += 1
                        elseif is_at_infinity(pv)
                            st[2][] += 1
                        else
                            st[3][] += 1
                        end
                        nothing
                    end,
                    () -> (n_ok, n_inf, n_fail),
                    ri,
                )
                @test n_ok[] == 11
                @test n_inf[] == 14
                @test n_fail[] == 0
            end
        end
    end
end

# No FP32-only device is available here, so the FP32-only route runs on the CPU backend with
# its Float64 support switched off, and every kernel it launches is compiled again for a
# SPIR-V target without Float64, the way FP32-only devices compile it.
@testset "FP32-only backend launches no Float64 device code" begin
    KAExt = Base.get_extension(HomotopyContinuationCore, :KernelAbstractionsExt)
    GPUCompiler = KernelAbstractions.POCL.GPUCompiler
    backend = KernelAbstractions.CPU()
    @var x y
    F = System([x^2 + y^2 - 5, x * y - 2])
    exec = GPUExecutor(
        backend; precision = GPUPrecision.FLOAT32, fallback = SerialExecutor(), min_gpu_paths = 1,
    )
    jobs = Set{GPUCompiler.CompilerJob}()
    @eval KAExt backend_supports_float64(::$(typeof(backend))) = false
    result = try
        GPUCompiler.with_compile_hook(job -> push!(jobs, job)) do
            solve(F, TotalDegree(); executor = exec, seed = UInt32(1), show_progress = false)
        end
    finally
        Base.delete_method(which(KAExt.backend_supports_float64, (typeof(backend),)))
    end
    @test nsolutions(result) == 4
    polish_kernel = typeof(KAExt.gpu_polish_extended_kernel!(backend).f)
    @test any(job -> job.source.specTypes.parameters[1] === polish_kernel, jobs)
    for job in jobs
        target = job.config.target
        no_fp64 = typeof(target)(;
            (f => getfield(target, f) for f in fieldnames(typeof(target)))..., supports_fp64 = false,
        )
        config = GPUCompiler.CompilerConfig(job.config; target = no_fp64)
        @test GPUCompiler.compile(
            (_, _) -> true, :llvm, GPUCompiler.CompilerJob(job.source, config, job.world),
        )
    end
end
