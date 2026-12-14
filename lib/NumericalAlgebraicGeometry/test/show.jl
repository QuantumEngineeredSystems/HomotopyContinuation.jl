using Test
using HomotopyContinuation, NumericalAlgebraicGeometry

@testset "show" begin
    objects = Any[Witness(), Membership(), Regeneration(), Intersection(), Decomposition()]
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
end
