using Test
using ExplicitImports: ExplicitImports
using PolyhedralHomotopy: PolyhedralHomotopy
using HomotopyContinuationCore: HomotopyContinuationCore
using StraightLinePrograms: StraightLinePrograms
using DenseNumericKernels: DenseNumericKernels
using DoubleDoubles: DoubleDoubles

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    :init, Symbol("solve!"),
    :checked_add, :checked_mul,
    :RegenerationTraverser, :CayleyIndexing, :cayley,
    :MixedCellTable, :MixedCellTableTraverser,
    :SharedWork, :carry_over!, :fill_cell!, :mixed_cell,
    :next_cell!, :start_subtree!, :take_work!,
    :LexicographicOrdering,
)

test_explicit_imports(
    PolyhedralHomotopy;
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        PolyhedralHomotopy, HomotopyContinuationCore, StraightLinePrograms,
        DenseNumericKernels, DoubleDoubles,
    ),
)
