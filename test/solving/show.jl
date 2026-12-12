using Test
using HomotopyContinuation

@testset "show" begin
    @var x y a
    F = System([x^2 + a * y - 1, y^2 - x]; parameters = [a])
    objects = Any[
        F, ParameterHomotopy(F, [1.0] => [2.0]),
        TotalDegree(), Polyhedral(), Monodromy(),
        Continuation([[1.0, 0.0]], [1.0] => [2.0]), Continuation([[1.0, 0.0]]),
        ParameterSweep([[1.0, 0.0]], [1.0] => [[2.0]]),
        TrackerOptions(), EndgameOptions(), SerialExecutor(), ThreadedExecutor(), DistributedExecutor(),
    ]
    for obj in objects
        for text in (repr(obj), repr(MIME"text/plain"(), obj))
            for internal in (
                    "FunctionWrapper", "SystemEvaluator", "EvaluatorKernels",
                    "CommonOptions", "MonodromyOptions",
                )
                @test !occursin(internal, text)
            end
        end
        @test !occursin('\n', repr(obj))
    end

    @test repr(TrackerOptions()) == "TrackerOptions()"
    @test repr(TrackerOptions(; max_steps = 50)) == "TrackerOptions(max_steps = 50)"
    @test repr(DistributedExecutor([2, 3]; batch_size = 4)) ==
        "DistributedExecutor([2, 3], batch_size = 4)"
    @test repr(TotalDegree()) == "TotalDegree()"
    @test occursin("a", repr(MIME"text/plain"(), F))
end
