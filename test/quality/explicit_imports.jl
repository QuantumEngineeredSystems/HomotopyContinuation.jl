using Test
using ExplicitImports: ExplicitImports
using HomotopyContinuation
using DoubleDoubles: DoubleDoubles
using DenseNumericKernels: DenseNumericKernels
using StraightLinePrograms: StraightLinePrograms
using Distributed: Distributed
using SemialgebraicSets: SemialgebraicSets

include(joinpath(@__DIR__, "..", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "helpers", "explicit_imports_analysis.jl"))

# Both extensions are loaded here, so the checks below cover them too: an extension
# uses the main package through its public interface only.
const EXTENSIONS = (
    Base.get_extension(HomotopyContinuation, :DistributedExt),
    Base.get_extension(HomotopyContinuation, :SemialgebraicSetsExt),
)

# Allow non-public but necessary accesses:
const QUALIFIED_ACCESS_IGNORE = (
    :RefValue, :decompose, :qrfactUnblocked!, :literal_pow, :TwicePrecision,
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
    :AbstractAlgebraicSolver, :NoAlgorithm, :promote_for,
    Symbol("default_gröbner_basis_algorithm"),
    :ProgressCore,
)

const ALLOW_UNANALYZABLE = (
    HomotopyContinuation.CorrectorCode,
    HomotopyContinuation.NewtonCode,
    HomotopyContinuation.PredictionMethod,
    HomotopyContinuation.TrackerCode,
    HomotopyContinuation.PathCode,
    HomotopyContinuation.EndgameCode,
    HomotopyContinuation.EndpointProbe,
    HomotopyContinuation.MonodromyCode,
    HomotopyContinuation.ReuseLoops,
    HomotopyContinuation.AddSolutionCode,
    HomotopyContinuation.SubspaceCoords,
    HomotopyContinuation.Singularity,
    HomotopyContinuation.TraceTestCode,
    HomotopyContinuation.SystemBackend,
    HomotopyContinuation.HomotopyBackend,
    HomotopyContinuation.SystemEvaluatorTag,
)

test_explicit_imports(
    HomotopyContinuation;
    allow_unanalyzable = ALLOW_UNANALYZABLE,
    public_import_ignore = (
        :FunctionWrapper,
        Symbol("@data"),
        Symbol("@derive"),
        Symbol("@RuntimeGeneratedFunction"),
    ),
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    extensions = EXTENSIONS,
    test_dir = dirname(@__DIR__),
    public_api_modules = (HomotopyContinuation, StraightLinePrograms, DenseNumericKernels, DoubleDoubles),
)
