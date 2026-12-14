using Test
using ExplicitImports: ExplicitImports
using HomotopyContinuation
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using DoubleDoubles: DoubleDoubles
using DenseNumericKernels: DenseNumericKernels
using StraightLinePrograms: StraightLinePrograms
using SemialgebraicSets: SemialgebraicSets

include(joinpath(@__DIR__, "..", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    :AbstractAlgebraicSolver, :NoAlgorithm, :promote_for,
    Symbol("default_gröbner_basis_algorithm"),
)

test_explicit_imports(
    HomotopyContinuation;
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    extensions = (Base.get_extension(HomotopyContinuation, :SemialgebraicSetsExt),),
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        HomotopyContinuation, HomotopyContinuationCore, PolyhedralHomotopy,
        MonodromyHomotopy, StraightLinePrograms, DenseNumericKernels, DoubleDoubles,
    ),
)
