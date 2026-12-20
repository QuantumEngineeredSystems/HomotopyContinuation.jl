using Test
using ExplicitImports: ExplicitImports
using HomotopyContinuationCore: HomotopyContinuationCore
using DoubleDoubles: DoubleDoubles
using StraightLinePrograms: StraightLinePrograms
using Adapt: Adapt
using Distributed: Distributed
using KernelAbstractions: KernelAbstractions

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    :RefValue, :decompose, :literal_pow, :TwicePrecision,
    Symbol("@_inline_meta"), Symbol("@_propagate_inbounds_meta"),
    :power_by_squaring,
    :init, Symbol("solve!"), :solve,
    :checked_mul,
    :broadcastable,
    :deepcopy_internal,
    :SizeUnknown,
    :Condition, :filter,
    :PkgId, :root_module_exists, :serialize_type,
    :ProgressCore,
    :getrf!, Symbol("@blasfunc"),
    Symbol("@adapt_structure"),
)

const ALLOW_UNANALYZABLE = (
    HomotopyContinuationCore.CorrectorCode,
    HomotopyContinuationCore.NewtonCode,
    HomotopyContinuationCore.PredictionMethod,
    HomotopyContinuationCore.TrackerCode,
    HomotopyContinuationCore.PathCode,
    HomotopyContinuationCore.EndgameCode,
    HomotopyContinuationCore.EndpointProbe,
    HomotopyContinuationCore.SubspaceCoords,
    HomotopyContinuationCore.Singularity,
    HomotopyContinuationCore.SystemBackend,
    HomotopyContinuationCore.HomotopyBackend,
    HomotopyContinuationCore.SystemEvaluatorTag,
    HomotopyContinuationCore.TargetSpec,
    HomotopyContinuationCore.GPUPrecision,
    HomotopyContinuationCore.GPUHomotopyKind,
    HomotopyContinuationCore.GPUPathStatus,
)

test_explicit_imports(
    HomotopyContinuationCore;
    allow_unanalyzable = ALLOW_UNANALYZABLE,
    public_import_ignore = (
        :FunctionWrapper,
        Symbol("@data"),
    ),
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    extensions = (
        Base.get_extension(HomotopyContinuationCore, :DistributedExt),
        Base.get_extension(HomotopyContinuationCore, :KernelAbstractionsExt),
    ),
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        HomotopyContinuationCore, StraightLinePrograms, DoubleDoubles,
    ),
)
