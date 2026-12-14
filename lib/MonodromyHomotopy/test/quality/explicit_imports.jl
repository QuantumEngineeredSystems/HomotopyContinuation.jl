using Test
using ExplicitImports: ExplicitImports
using MonodromyHomotopy: MonodromyHomotopy
using HomotopyContinuationCore: HomotopyContinuationCore
using StraightLinePrograms: StraightLinePrograms
using DenseNumericKernels: DenseNumericKernels
using DoubleDoubles: DoubleDoubles

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

const ALLOW_UNANALYZABLE = (
    MonodromyHomotopy.MonodromyCode,
    MonodromyHomotopy.ReuseLoops,
    MonodromyHomotopy.AddSolutionCode,
    MonodromyHomotopy.TraceTestCode,
)

test_explicit_imports(
    MonodromyHomotopy;
    allow_unanalyzable = ALLOW_UNANALYZABLE,
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        MonodromyHomotopy, HomotopyContinuationCore, StraightLinePrograms,
        DenseNumericKernels, DoubleDoubles,
    ),
)
