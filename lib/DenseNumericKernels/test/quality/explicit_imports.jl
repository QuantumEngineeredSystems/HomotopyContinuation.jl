using Test
using DenseNumericKernels: DenseNumericKernels
using ExplicitImports: ExplicitImports

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    Symbol("@_propagate_inbounds_meta"),
)

test_explicit_imports(
    DenseNumericKernels;
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    test_dir = dirname(@__DIR__),
    public_api_modules = (DenseNumericKernels,),
)
