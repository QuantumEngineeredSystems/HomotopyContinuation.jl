using Test
using HomotopyContinuationCore, NumericalAlgebraicGeometry

@testset "show" begin
    objects = Any[Witness(; dim = 1), Regeneration(), IrreducibleDecomposition()]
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
