using Test
using ExplicitImports: ExplicitImports
using HomotopyContinuationCore: HomotopyContinuationCore
using DoubleDoubles: DoubleDoubles
using DenseNumericKernels: DenseNumericKernels
using StraightLinePrograms: StraightLinePrograms
using Distributed: Distributed

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    :RefValue, :decompose, :literal_pow, :TwicePrecision,
    Symbol("@_inline_meta"), Symbol("@_propagate_inbounds_meta"),
    :power_by_squaring,
    :init, Symbol("solve!"), :solve,
    :checked_add, :checked_mul,
    :broadcastable,
    :deepcopy_internal,
    :SizeUnknown,
    :Condition, :filter,
    :RegenerationTraverser, :CayleyIndexing, :cayley,
    :MixedCellTable, :MixedCellTableTraverser,
    :SharedWork, :carry_over!, :fill_cell!, :mixed_cell,
    :next_cell!, :start_subtree!, :take_work!,
    :LexicographicOrdering,
    :PkgId, :root_module_exists, :serialize_type,
    :ProgressCore,
)

const ALLOW_UNANALYZABLE = (
    HomotopyContinuationCore.CorrectorCode,
    HomotopyContinuationCore.NewtonCode,
    HomotopyContinuationCore.PredictionMethod,
    HomotopyContinuationCore.TrackerCode,
    HomotopyContinuationCore.PathCode,
    HomotopyContinuationCore.EndgameCode,
    HomotopyContinuationCore.EndpointProbe,
    HomotopyContinuationCore.MonodromyCode,
    HomotopyContinuationCore.ReuseLoops,
    HomotopyContinuationCore.AddSolutionCode,
    HomotopyContinuationCore.SubspaceCoords,
    HomotopyContinuationCore.Singularity,
    HomotopyContinuationCore.TraceTestCode,
    HomotopyContinuationCore.SystemBackend,
    HomotopyContinuationCore.HomotopyBackend,
    HomotopyContinuationCore.SystemEvaluatorTag,
)

test_explicit_imports(
    HomotopyContinuationCore;
    allow_unanalyzable = ALLOW_UNANALYZABLE,
    public_import_ignore = (
        :FunctionWrapper,
        Symbol("@data"),
        Symbol("@derive"),
        Symbol("@RuntimeGeneratedFunction"),
    ),
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    extensions = (Base.get_extension(HomotopyContinuationCore, :DistributedExt),),
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        HomotopyContinuationCore, StraightLinePrograms, DenseNumericKernels, DoubleDoubles,
    ),
)
