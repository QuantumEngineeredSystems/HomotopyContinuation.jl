using Test
using HomotopyContinuation
using HomotopyContinuation: SubspaceCoords, accepted_steps, dense_poly, fix_parameters,
    is_excess_solution, last_path_point, monodromy_permutations, npaths, path_number,
    rejected_steps, start_solution, trace_residual, valuation, winding_number
using HomotopyContinuationCore: HomotopyContinuationCore
using LinearAlgebra: cond
using DynamicPolynomials: @polyvar
using Distributed: Distributed, addprocs, rmprocs, workers, remotecall_eval
using Serialization: serialize, deserialize

function same_path_semantics(a, b)
    pa, pb = path_results(a), path_results(b)
    length(pa) == length(pb) || return false
    npaths(a) == npaths(b) || return false
    nsolutions(a) == nsolutions(b) || return false
    statistics(a).failed == statistics(b).failed || return false
    statistics(a).at_infinity == statistics(b).at_infinity || return false
    statistics(a).seed == statistics(b).seed || return false

    for (u, v) in zip(pa, pb)
        sprint(show, MIME("text/plain"), u) == sprint(show, MIME("text/plain"), v) ||
            return false
        path_number(u) == path_number(v) || return false
        is_success(u) == is_success(v) || return false
        is_success(u) == is_success(v) || return false
        is_at_infinity(u) == is_at_infinity(v) || return false
        is_excess_solution(u) == is_excess_solution(v) || return false
        is_singular(u) == is_singular(v) || return false
        is_real(u) == is_real(v) || return false
        winding_number(u) == winding_number(v) || return false
        multiplicity(u) == multiplicity(v) || return false
        accepted_steps(u) == accepted_steps(v) || return false
        rejected_steps(u) == rejected_steps(v) || return false
        isequal(solution(u), solution(v)) || return false
        isequal(start_solution(u), start_solution(v)) || return false
        isequal(last_path_point(u), last_path_point(v)) || return false
        isequal(accuracy(u), accuracy(v)) || return false
        isequal(residual(u), residual(v)) || return false
        isequal(cond(u), cond(v)) || return false
        isequal(valuation(u), valuation(v)) || return false
    end
    return true
end

_entry_result(entry::Result) = entry
_entry_result(entry::Tuple) = entry[1]

function same_sweep_semantics(a, b)
    length(a) == length(b) || return false
    return all(same_path_semantics(_entry_result(a[k]), _entry_result(b[k])) for k in eachindex(a))
end

include("../helpers/solution_sets.jl")

@testset "Distributed executor public behavior" begin
    @polyvar x y z a b

    F = System([x^3 + y^2 - 2x * y + 1, x * y^2 - 3x + 2y - 1])
    F_over = System([x^2 + y^2 - 1, x * y - 1 // 4, x - y + 1 // 10])
    F_param = System([x^2 + y^2 - a, x * y - b]; parameters = [a, b])
    F_curve = System([x^2 + y^2 + z^2 - 1, x + y + z])

    @testset "no worker process" begin
        @test workers() == [Distributed.myid()]
        err = try
            solve(F, TotalDegree(); executor = DistributedExecutor(), seed = UInt32(99), show_progress = false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("found no processes to track on", err.msg)
        @test_throws ArgumentError DistributedExecutor(; ntasks = 0)
        @test_throws ArgumentError DistributedExecutor(; batch_size = 0)
    end

    pids = addprocs(2; exeflags = ["--project=$(Base.active_project())", "-t2"])
    remotecall_eval(Main, pids, :(using HomotopyContinuation))

    try
        lockstep = DistributedExecutor([pids[1]]; ntasks = 1)

        @testset "TotalDegree parity" begin
            alg = TotalDegree()
            serial = solve(F, alg; executor = SerialExecutor(), seed = UInt32(99), show_progress = false)
            @test nsolutions(serial) > 0
            for exec in (
                    DistributedExecutor(),
                    DistributedExecutor(; batch_size = 1),
                    DistributedExecutor(; ntasks = 1),
                    lockstep,
                )
                @test same_path_semantics(serial, solve(F, alg; executor = exec, seed = UInt32(99), show_progress = false))
            end
        end

        @testset "driver-side early stop" begin
            full = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(99), show_progress = false)
            stopped = solve(
                F,
                TotalDegree(; early_stop_callback = _ -> true); executor = DistributedExecutor(; batch_size = 1), seed = UInt32(99), show_progress = false,
            )
            @test 0 < npaths(stopped) < npaths(full)
            @test statistics(stopped).failed == 0
            @test length(path_results(stopped)) == npaths(stopped)

            for stop in (_ -> true, pr -> real(solution(pr)[1]) < 0)
                alg = TotalDegree(; early_stop_callback = stop)
                serial = solve(F, alg; executor = SerialExecutor(), seed = UInt32(99), show_progress = false)
                @test npaths(serial) < npaths(full)
                for exec in (
                        DistributedExecutor(),
                        DistributedExecutor(; batch_size = 1),
                        lockstep,
                    )
                    @test same_path_semantics(serial, solve(F, alg; executor = exec, seed = UInt32(99), show_progress = false))
                end
            end
        end

        @testset "overdetermined and composition" begin
            alg_over = TotalDegree()
            serial_over = solve(F_over, alg_over; executor = SerialExecutor(), seed = UInt32(31), show_progress = false)
            @test same_path_semantics(serial_over, solve(F_over, alg_over; executor = DistributedExecutor(), seed = UInt32(31), show_progress = false))

            C = System([x + y, x - 2]) ∘ System([y^2 + 2x + 3, x - 1])
            alg_comp = TotalDegree()
            serial_comp = solve(C, alg_comp; executor = SerialExecutor(), seed = UInt32(17), show_progress = false)
            @test same_path_semantics(serial_comp, solve(C, alg_comp; executor = DistributedExecutor(), seed = UInt32(17), show_progress = false))
        end

        @testset "variable groups" begin
            @polyvar u v s t
            alg = TotalDegree()
            for G in (
                    System([u * s - 2, u^2 - 4]; variable_groups = [[u], [s]]),
                    System(
                        [u * s - 2v * t, u^2 - 4 * v^2];
                        variable_groups = [[u, v], [s, t]],
                    ),
                    System(
                        [(u^2 - 4 * v^2) * (u * s - v * t), u * s - v * t, u^2 - v^2];
                        variable_groups = [[u, v], [s, t]],
                    ),
                )
                serial = solve(G, alg; executor = SerialExecutor(), seed = UInt32(23), show_progress = false)
                @test nsolutions(serial) == 2
                @test same_path_semantics(serial, solve(G, alg; executor = DistributedExecutor(), seed = UInt32(23), show_progress = false))
            end
        end

        @testset "Polyhedral parity" begin
            alg = Polyhedral()
            serial = solve(F, alg; executor = SerialExecutor(), seed = UInt32(99), show_progress = false)
            @test nsolutions(serial) > 0
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1))
                @test same_path_semantics(serial, solve(F, alg; executor = exec, seed = UInt32(99), show_progress = false))
            end
        end

        p₀ = ComplexF64[3.0, 0.5]
        starts = solutions(
            solve(
                System([x^2 + y^2 - 3.0, x * y - 0.5]),
                TotalDegree(); executor = SerialExecutor(), seed = UInt32(7), show_progress = false,
            ),
        )

        @testset "continuation routes" begin
            q = ComplexF64[2.3, 0.9]
            opts = (; seed = UInt32(55), show_progress = false)

            serial = solve(F_param, Continuation(starts, p₀ => q); opts..., executor = SerialExecutor())
            @test length(starts) == 4
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1))
                @test same_path_semantics(
                    serial,
                    solve(F_param, Continuation(starts, p₀ => q); opts..., executor = exec),
                )
            end

            G = fix_parameters(F_param, p₀)
            H = fix_parameters(F_param, q)
            serial_target = solve(H, Continuation(starts, G); opts..., executor = SerialExecutor())
            @test nsolutions(serial_target) == 4
            @test same_path_semantics(
                serial_target,
                solve(H, Continuation(starts, G); opts..., executor = DistributedExecutor()),
            )

            hom = ParameterHomotopy(F_param, p₀ => q)
            serial_hom = solve(hom, Continuation(starts); opts..., executor = SerialExecutor())
            @test same_path_semantics(
                serial_hom,
                solve(hom, Continuation(starts); opts..., executor = DistributedExecutor()),
            )
        end

        V = rand_subspace(3; codim = 1, seed = 0x51ce)
        W = rand_subspace(3; codim = 1, seed = 0x51cf)
        starts_V = solutions(
            solve(
                slice(F_curve, V),
                TotalDegree(); executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
            ),
        )

        @testset "subspace continuation" begin
            @test length(starts_V) == 2
            for coords in (SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC)
                opts = (; seed = UInt32(8), show_progress = false)
                serial = solve(F_curve, Continuation(starts_V, V => W; coords); opts..., executor = SerialExecutor())
                @test same_path_semantics(
                    serial,
                    solve(F_curve, Continuation(starts_V, V => W; coords); opts..., executor = DistributedExecutor()),
                )
            end
        end

        @testset "parameter and subspace sweeps" begin
            targets = [ComplexF64[2.0 + 0.1k, 0.4 + 0.05k] for k in 1:7]
            opts = (; seed = UInt32(55), show_progress = false)
            serial = solve(F_param, ParameterSweep(starts, p₀ => targets); opts..., executor = SerialExecutor())
            @test length(serial) == length(targets)
            for exec in (
                    DistributedExecutor(),
                    DistributedExecutor(; batch_size = 1),
                    DistributedExecutor(; batch_size = 3),
                    lockstep,
                )
                @test same_sweep_semantics(
                    serial,
                    solve(F_param, ParameterSweep(starts, p₀ => targets); opts..., executor = exec),
                )
            end

            subspace_targets = [rand_subspace(3; codim = 1) for _ in 1:5]
            subspace_opts = (; seed = UInt32(8), show_progress = false)
            serial_subspace =
                solve(F_curve, ParameterSweep(starts_V, V => subspace_targets); subspace_opts..., executor = SerialExecutor())
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 3), lockstep)
                @test same_sweep_semantics(
                    serial_subspace,
                    solve(
                        F_curve, ParameterSweep(starts_V, V => subspace_targets); subspace_opts..., executor = exec,
                    ),
                )
            end
        end

        @testset "monodromy" begin
            G = System(
                [x^2 + y^2 - a^2, x * y - b^3];
                variables = [x, y], parameters = [a, b],
            )
            opts = (; target_solutions_count = 4, max_loops_no_progress = 50)
            run_opts = (; seed = UInt32(123), show_progress = false)
            serial = solve(G, Monodromy(; opts...); run_opts..., executor = SerialExecutor())
            @test nsolutions(serial) == 4

            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1), lockstep)
                r = solve(G, Monodromy(; opts...); run_opts..., executor = exec)
                @test return_code(r) == return_code(serial)
                @test return_code(r) == return_code(serial)
                @test nsolutions(r) == 4
                # Rounds are admitted in job order, so the run is the serial one.
                @test solutions(r) == solutions(serial)
            end

            rperm = solve(
                G,
                Monodromy(; record_permutations = true, opts...); run_opts..., executor = DistributedExecutor(),
            )
            perm = monodromy_permutations(rperm)
            @test perm == monodromy_permutations(
                solve(G, Monodromy(; record_permutations = true, opts...); run_opts..., executor = SerialExecutor()),
            )
            @test size(perm, 1) == 4
            for k in axes(perm, 2)
                @test sort(perm[:, k]) == [1, 2, 3, 4]
            end

            Q = System([x^2 + 2y^2 + 3z^2 + x * y - 1]; variables = [x, y, z])
            # Loops of lines through one point of the quadric.
            q0 = ComplexF64[1, 0, 0]
            Lq = rand_subspace(length(q0); dim = 1, through = q0, seed = 0x51ab)
            q_opts = (; seed = UInt32(99), show_progress = false)
            serial_q = solve(Q, Monodromy([q0], Lq); q_opts..., executor = SerialExecutor())
            @test nsolutions(serial_q) == 2 && return_code(serial_q) == MonodromyCode.SUCCESS
            for exec in (DistributedExecutor(), lockstep)
                r = solve(Q, Monodromy([q0], Lq); q_opts..., executor = exec)
                @test nsolutions(r) == 2
                @test return_code(r) == MonodromyCode.SUCCESS
                @test statistics(r).trace_collected && trace_residual(r) < 1.0e-10
                @test solutions(r) == solutions(serial_q)
                @test trace_residual(r) === trace_residual(serial_q)
            end

            # Two steps cannot complete a loop, so every loop fails: it maps its
            # start to no solution, counts as untracked, and the trace sums no path.
            failing = (;
                max_loops_no_progress = 2, record_permutations = true,
                tracker_options = TrackerOptions(; max_steps = 2),
            )
            serial_failing = solve(Q, Monodromy([q0], Lq; failing...); q_opts..., executor = SerialExecutor())
            @test nsolutions(serial_failing) == 1
            @test all(iszero, monodromy_permutations(serial_failing; reduced = false))
            @test occursin("• 0 tracked loops", sprint(show, serial_failing))
            for exec in (DistributedExecutor(), lockstep)
                r = solve(Q, Monodromy([q0], Lq; failing...); q_opts..., executor = exec)
                @test nsolutions(r) == 1
                @test all(is_success, path_results(r))
                @test return_code(r) == return_code(serial_failing) ==
                    MonodromyCode.MAX_LOOPS_NO_PROGRESS
                @test monodromy_permutations(r; reduced = false) ==
                    monodromy_permutations(serial_failing; reduced = false)
                @test occursin("• 0 tracked loops", sprint(show, r))
            end

            timed = solve(
                G,
                Monodromy(; target_solutions_count = 4, max_loops_no_progress = 50, monodromy_options = MonodromyOptions(; timeout = 0.0)); executor = DistributedExecutor(), seed = UInt32(123), show_progress = false,
            )
            @test return_code(timed) != MonodromyCode.SUCCESS
            @test return_code(timed) != MonodromyCode.HEURISTIC_STOP
            @test return_code(timed) == MonodromyCode.TIMEOUT
        end

        # One seeded problem per tracking route: every executor admits the same
        # paths, solutions and return codes.
        @testset "every route agrees on SerialExecutor, ThreadedExecutor and Distributed" begin
            opts = (; seed = UInt32(41), show_progress = false)
            td = TotalDegree()
            q = ComplexF64[2.3, 0.9]
            F_cone = System([x^2 + y^2 - 2z^2]; variables = [x, y, z])
            V_lin = rand_subspace(3; codim = 1, linear = true, seed = 0x9a7e)
            W_lin = rand_subspace(3; codim = 1, linear = true, seed = 0x9a7f)
            W_aff = rand_subspace(3; codim = 1, seed = 0x9a80)
            starts_cone = solutions(solve(slice(F_cone, V_lin), td; opts..., executor = SerialExecutor()))
            @test length(starts_cone) == 2
            hom = ParameterHomotopy(F_param, p₀ => q)
            routes = [
                "total degree" => exec -> solve(F, td; opts..., executor = exec),
                "squared up" => exec -> solve(F_over, td; opts..., executor = exec),
                "projective" => exec -> solve(
                    System([x^2 + y^2 - z^2, x * y - z^2]), td; opts..., executor = exec,
                ),
                "sliced" => exec -> solve(slice(F_curve, V), td; opts..., executor = exec),
                "variable groups" => exec -> solve(
                    System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]), td;
                    opts..., executor = exec,
                ),
                "polyhedral" => exec -> solve(F, Polyhedral(); opts..., executor = exec),
                "parameter" => exec -> solve(
                    F_param, Continuation(starts, p₀ => q); opts..., executor = exec,
                ),
                "start and target" => exec -> solve(
                    fix_parameters(F_param, q),
                    Continuation(starts, fix_parameters(F_param, p₀)); opts..., executor = exec,
                ),
                "homotopy" => exec -> solve(hom, Continuation(starts); opts..., executor = exec),
                "intrinsic subspace" => exec -> solve(
                    F_curve, Continuation(starts_V, V => W_aff; coords = SubspaceCoords.INTRINSIC);
                    opts..., executor = exec,
                ),
                "extrinsic subspace" => exec -> solve(
                    F_curve, Continuation(starts_V, V => W_aff; coords = SubspaceCoords.EXTRINSIC);
                    opts..., executor = exec,
                ),
                "extrinsic subspace on a chart" => exec -> solve(
                    F_cone,
                    Continuation(starts_cone, V_lin => W_lin; coords = SubspaceCoords.EXTRINSIC);
                    opts..., executor = exec,
                ),
            ]
            for (name, run) in routes
                serial = run(SerialExecutor())
                @test npaths(serial) > 0
                @test same_path_semantics(serial, run(ThreadedExecutor()))
                @test same_path_semantics(serial, run(DistributedExecutor()))
            end
        end

        @testset "public error reporting" begin
            alg = TotalDegree()
            bare = addprocs(1; exeflags = ["--project=$(Base.active_project())"])
            try
                err = try
                    solve(F, alg; executor = DistributedExecutor(bare), seed = UInt32(99), show_progress = false)
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin("does not have HomotopyContinuation loaded", err.msg)

                # With only HomotopyContinuationCore loaded on the worker, Polyhedral
                # (whose TrackingPlan is wrapped in SelectedPaths) must report the
                # missing PolyhedralHomotopy package.
                remotecall_eval(Main, bare, :(using HomotopyContinuationCore))
                err_poly = try
                    solve(
                        F, Polyhedral();
                        executor = DistributedExecutor(bare), seed = UInt32(99), show_progress = false,
                    )
                    nothing
                catch e
                    e
                end
                @test err_poly isa ArgumentError
                @test occursin("PolyhedralHomotopy", err_poly.msg)
            finally
                rmprocs(bare)
            end

            err = try
                solve(
                    F_param, ParameterSweep(starts, p₀ => [ComplexF64[1.0]]); executor = DistributedExecutor(), seed = UInt32(1), show_progress = false,
                )
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("length", err.msg)
        end

        @testset "path-solve remote exception, early stop with failure, and lost process" begin
            work_def = quote
                using HomotopyContinuationCore: HomotopyContinuationCore,
                    PathWork, path_worker, WorkerPool, map_paths, stops_after
                if !isdefined(Main, :FailingPathWork)
                    struct FailingPathWork <: PathWork{Int}
                        fail_at::Int
                        sleep_s::Float64
                    end
                    HomotopyContinuationCore.path_worker(::FailingPathWork) = nothing
                    function (w::FailingPathWork)(::Nothing, i::Int)::Int
                        w.sleep_s > 0 && sleep(w.sleep_s)
                        i == w.fail_at && error("boom at $i")
                        return i
                    end
                    struct StopAtInt
                        k::Int
                    end
                    HomotopyContinuationCore.stops_after(s::StopAtInt, r::Int)::Bool = r == s.k
                end
            end
            remotecall_eval(Main, vcat([Distributed.myid()], pids), work_def)

            # Remote exception during a path solve surfaces as an error.
            work_fail = Base.invokelatest(Main.FailingPathWork, 3, 0.0)
            pool_fail = Base.invokelatest(HomotopyContinuationCore.WorkerPool, work_fail)
            @test_throws Exception Base.invokelatest(
                HomotopyContinuationCore.map_paths,
                DistributedExecutor(pids; batch_size = 1), pool_fail, work_fail, 1:6,
            )

            # Failure at a later position combined with an early stop before it returns
            # the stopped prefix without throwing.
            stopped = Base.invokelatest(
                HomotopyContinuationCore.map_paths,
                DistributedExecutor(pids; batch_size = 1), pool_fail, work_fail, 1:6;
                stop = Base.invokelatest(Main.StopAtInt, 2),
            )
            @test stopped == [1, 2]

            # Failure before the early-stop position still throws.
            @test_throws Exception Base.invokelatest(
                HomotopyContinuationCore.map_paths,
                DistributedExecutor(pids; batch_size = 1), pool_fail, work_fail, 1:6;
                stop = Base.invokelatest(Main.StopAtInt, 4),
            )

            # Driver InterruptException stops workers from taking remaining batches and
            # leaves the worker pool reusable.
            work_slow = Base.invokelatest(Main.FailingPathWork, 0, 0.25)
            pool_slow = Base.invokelatest(HomotopyContinuationCore.WorkerPool, work_slow)
            int_task = @async Base.invokelatest(
                HomotopyContinuationCore.map_paths,
                DistributedExecutor(pids; batch_size = 1), pool_slow, work_slow, 1:20,
            )
            sleep(0.1)
            schedule(int_task, InterruptException(); error = true)
            @test timedwait(() -> istaskdone(int_task), 15.0) == :ok
            @test istaskfailed(int_task)
            @test int_task.exception isa InterruptException
            work_ok = Base.invokelatest(Main.FailingPathWork, 0, 0.0)
            pool_ok = Base.invokelatest(HomotopyContinuationCore.WorkerPool, work_ok)
            @test Base.invokelatest(
                HomotopyContinuationCore.map_paths,
                DistributedExecutor(pids; batch_size = 1), pool_ok, work_ok, 1:4,
            ) == [1, 2, 3, 4]

            # A lost process during a path solve ends with ProcessExitedException.
            lost_solve = addprocs(2; exeflags = ["--project=$(Base.active_project())"])
            try
                remotecall_eval(Main, lost_solve, work_def)
                slow_work = Base.invokelatest(Main.FailingPathWork, 0, 1.0)
                slow_pool = Base.invokelatest(HomotopyContinuationCore.WorkerPool, slow_work)
                task = @async Base.invokelatest(
                    HomotopyContinuationCore.map_paths,
                    DistributedExecutor(lost_solve; batch_size = 1), slow_pool, slow_work, 1:20,
                )
                sleep(0.5)
                @test !istaskdone(task)
                Distributed.remotecall(exit, last(lost_solve))
                @test timedwait(() -> istaskdone(task), 30.0) == :ok
                @test istaskfailed(task)
                @test task.exception isa Distributed.ProcessExitedException
            finally
                rmprocs(filter(in(workers()), lost_solve))
            end
        end

        @testset "a lost process ends a monodromy run with an error" begin
            lost = addprocs(2; exeflags = ["--project=$(Base.active_project())"])
            try
                remotecall_eval(Main, lost, :(using HomotopyContinuation))
                worker_os_pid = Distributed.remotecall_fetch(getpid, last(lost))
                @var u[1:3]
                parts = [dense_poly(u, 3; coeff_name = Symbol(:k, i)) for i in 1:3]
                G = System(
                    [first(part) for part in parts];
                    variables = u,
                    parameters = reduce(vcat, [last(part) for part in parts]),
                )
                # Without the lost process this runs until the timeout.
                endless = Monodromy(; target_solutions_count = 10^6, monodromy_options = MonodromyOptions(; timeout = 120.0))
                task = @async solve(G, endless; executor = DistributedExecutor(lost), seed = UInt32(3), show_progress = false)
                sleep(10.0)
                @test !istaskdone(task)
                if Sys.isunix()
                    ccall(:kill, Cint, (Cint, Cint), worker_os_pid, 9)
                else
                    Distributed.remotecall(exit, last(lost))
                end
                @test timedwait(() -> istaskdone(task), 60.0) == :ok
                @test istaskfailed(task)
                @test task.exception isa Distributed.ProcessExitedException
            finally
                rmprocs(filter(in(workers()), lost))
            end
        end
    finally
        rmprocs(pids)
    end
end
