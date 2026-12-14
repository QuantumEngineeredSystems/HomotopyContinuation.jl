using Test
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using StraightLinePrograms: StraightLinePrograms
using SagbiHomotopy: SagbiHomotopy as SH
using ExplicitImports: ExplicitImports

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

test_explicit_imports(
    SH;
    allow_unanalyzable = (SH.SagbiCode, SH.SagbiWeightCode),
    qualified_owners = (HomotopyContinuationCore,),
    test_dir = dirname(@__DIR__),
    public_api_modules = (SH, HomotopyContinuationCore, PolyhedralHomotopy, StraightLinePrograms),
)
