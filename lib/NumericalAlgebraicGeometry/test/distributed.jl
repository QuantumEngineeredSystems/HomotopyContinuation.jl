using Test
using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry
using DynamicPolynomials: @polyvar
using Distributed: addprocs, rmprocs, remotecall_eval
using Random: Xoshiro

@testset "Distributed witness set routes" begin
    @polyvar x y z
    F_curve = System([x^2 + y^2 + z^2 - 1, x + y + z])

    pids = addprocs(2; exeflags = ["--project=$(Base.active_project())", "-t2"])
    remotecall_eval(Main, pids, :(using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry))

    try
        lockstep = DistributedExecutor([pids[1]]; ntasks = 1)

        @testset "membership and witness moves" begin
            wseed = UInt32(0x5eed)
            rng = Xoshiro(0x5eed)
            W = solve(F_curve, Witness(; dim = 1); executor = SerialExecutor(), seed = wseed, show_progress = false)
            P = [solutions(W); [randn(rng, 3) for _ in 1:3]]
            expected = membership(W, P; executor = SerialExecutor(), seed = wseed, show_progress = false)
            L = rand_subspace(rng, 3; codim = 1)
            moved = solutions(move_slice(W, L; executor = SerialExecutor(), seed = wseed, show_progress = false))
            trace = trace_test(W; executor = SerialExecutor(), seed = wseed)
            for exec in (DistributedExecutor(), DistributedExecutor(; batch_size = 1), lockstep)
                @test membership(W, P; executor = exec, seed = wseed, show_progress = false) == expected
                @test solutions(
                    move_slice(W, L; executor = exec, seed = wseed, show_progress = false),
                ) == moved
                @test isequal(trace_test(W; executor = exec, seed = wseed), trace)
            end
        end
    finally
        rmprocs(pids)
    end
end
