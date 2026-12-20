# Package call sites allowed to dispatch at runtime, keyed by `(function, path, callee)`,
# each with its reason. `callee` is the immediate non-package function invoked by the
# package frame (`"Module.name"`), or `":self"` when the dispatch happens directly in the
# package frame (`call_site` in `test/helpers/jet_analysis.jl`). `test/quality/jet.jl`
# fails on runtime dispatch anywhere else (including an unlisted callee inside an
# already-exempted function) and on an entry that is no longer reached;
# `test/quality/strict_mode/strict_mode.jl` accepts a `:typestable` failure only when
# all of its dispatch is charged to entries here. Every entry is a candidate for removal.

const FUNCTION_WRAPPER =
    "FunctionWrapper call; FunctionWrappers' cold `reinit_wrapper` branch for a null pointer dispatches"
const BOX = "RefValue{Any} box erases a custom homotopy factory"
const CODEGEN = "builds a RuntimeGeneratedFunction from an expression and erases it behind a FunctionWrapper"
const PROGRESS = "ProgressMeter writes to `stdout`, an abstractly typed global, through untyped fields"
const VARIABLE_NAME = "names a user variable through its own `string`/`Symbol`"
const DISTRIBUTED_RPC = "Distributed stdlib RPC and RemoteChannel transport erases message payloads"
const KERNEL_LAUNCH = "KernelAbstractions backend capability query and kernel launch go through GPUCompiler/POCL"

const EXEMPTIONS = Dict(
    (:custom_evaluate!, "lib/HomotopyContinuationCore/src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:custom_evaluate_and_jacobian!, "lib/HomotopyContinuationCore/src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:custom_taylor!, "lib/HomotopyContinuationCore/src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:eval_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:eval_jac_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:taylor_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:evaluate_once!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:evaluate_and_jacobian_once!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:route_tracker, "lib/HomotopyContinuationCore/src/runtime/tracking_plan.jl", ":self") => BOX,
    (:stops_after, "lib/HomotopyContinuationCore/src/runtime/map_paths.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:compiled_evaluation_kernels, "lib/StraightLinePrograms/src/lowering.jl", ":self") => CODEGEN,
    (
        :compiled_evaluation_kernels, "lib/StraightLinePrograms/src/lowering.jl",
        "RuntimeGeneratedFunctions.RuntimeGeneratedFunction",
    ) => CODEGEN,
    (:compiled_taylor_kernels, "lib/StraightLinePrograms/src/lowering.jl", ":self") => CODEGEN,
    (
        :compiled_taylor_kernels, "lib/StraightLinePrograms/src/lowering.jl",
        "RuntimeGeneratedFunctions.RuntimeGeneratedFunction",
    ) => CODEGEN,
    (:next_progress!, "lib/HomotopyContinuationCore/src/runtime/progress.jl", "ProgressMeter.next!") => PROGRESS,
    (:update_progress!, "lib/HomotopyContinuationCore/src/runtime/progress.jl", "ProgressMeter.update!") => PROGRESS,
    (:update_progress!, "lib/HomotopyContinuationCore/src/runtime/progress.jl", "ProgressMeter.finish!") => PROGRESS,
    (:update_many_progress!, "lib/HomotopyContinuationCore/src/runtime/progress.jl", "ProgressMeter.update!") => PROGRESS,
    (:support_mixed_volume, "lib/PolyhedralHomotopy/src/polyhedral.jl", ":self") => "MixedSubdivisions reports progress through ProgressMeter",
    (
        :support_mixed_volume, "lib/PolyhedralHomotopy/src/polyhedral.jl",
        "MixedSubdivisions.mixed_volume",
    ) => "MixedSubdivisions reports progress through ProgressMeter",
    (:polynomial_variable, "lib/StraightLinePrograms/src/expression.jl", "Base") => VARIABLE_NAME,
    (:variable_group_indices, "lib/HomotopyContinuationCore/src/core/system.jl", "Base") => VARIABLE_NAME,
    (:compute_angular_part!, "lib/PolyhedralHomotopy/src/binomial_system.jl", "Base") => "`setprecision` stores the precision in a ScopedValue",
    (:transport_workers, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.workers") => DISTRIBUTED_RPC,
    (:transport_channel, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.RemoteChannel") => DISTRIBUTED_RPC,
    (:transport_take!, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.take!") => DISTRIBUTED_RPC,
    (:transport_put!, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.put!") => DISTRIBUTED_RPC,
    (:transport_isready, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.isready") => DISTRIBUTED_RPC,
    (:transport_close, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.close") => DISTRIBUTED_RPC,
    (:transport_run, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.remotecall_wait") => DISTRIBUTED_RPC,
    (:transport_query, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Distributed.remotecall_fetch") => DISTRIBUTED_RPC,
    (:spawn_tracking, "lib/HomotopyContinuationCore/ext/DistributedExt/distributed_map.jl", "Base") => "`@sync`/`@async` task coordination over worker RPC calls",
    (
        :backend_supports_float64, "lib/HomotopyContinuationCore/ext/KernelAbstractionsExt/driver.jl",
        "KernelAbstractions.POCL.POCLKernels.supports_float64",
    ) => KERNEL_LAUNCH,
    (:launch_kernel!, "lib/HomotopyContinuationCore/ext/KernelAbstractionsExt/driver.jl", "KernelAbstractions.Kernel") => KERNEL_LAUNCH,
)

# Package boundaries that invoke a `FunctionWrapper` directly, derived from `EXEMPTIONS`
# so `test/quality/allocations.jl` uses the same single source of truth as JET.
const FUNCTION_WRAPPER_BOUNDARIES = Set(
    (fn, path) for ((fn, path, callee), reason) in EXEMPTIONS
        if reason == FUNCTION_WRAPPER && callee == "FunctionWrappers.FunctionWrapper"
)

# Functions in the allocation-free kernel files of
# `test/quality/strict_mode/strict_mode.jl` that are not kernels (allocating
# conveniences, constructors, setup, code generation, or cold diagnostics),
# grouped by `nameof(mod)` so downstream packages can include this file without
# importing every upstream package.
const CODE_GENERATION = "builds kernel expressions at module load or code generation"
const ALLOCATING = "allocating convenience that returns a new array"
const CONSTRUCTION = "constructor or setup helper that allocates workspace buffers"

const NOT_KERNELS = Dict(
    :HomotopyContinuationCore => Dict(
        :evaluate => ALLOCATING,
        :jacobian => ALLOCATING,
        :as_homotopy => "argument conversion for the allocating `evaluate` and `jacobian`",
        :evaluation_arguments => "argument conversion for the allocating `evaluate` and `jacobian`",
        :path_parameters => "argument conversion for the allocating `evaluate` and `jacobian`",
        :path_system => "argument conversion for `solve` and `as_homotopy` on a symbolic homotopy",
        :Homotopy => "the symbolic constructor builds its system through the dispatch exemptions",
        :ParameterHomotopy => CONSTRUCTION,
        :ExtendedPredictorWorkspace => CONSTRUCTION,
        :Predictor => CONSTRUCTION,
        :Valuation => CONSTRUCTION,
        :MatrixWorkspace => CONSTRUCTION,
        :make_matrix_workspace => CONSTRUCTION,
        :Jacobian => CONSTRUCTION,
        :ExtendedLinearWorkspace => CONSTRUCTION,
    ),
    :StraightLinePrograms => Dict(
        :cauchy_product_exprs => CODE_GENERATION,
        :expr_sum => CODE_GENERATION,
        :taylor_hyperbolic_stmts => CODE_GENERATION,
        :taylor_pow_recurrence_expr => CODE_GENERATION,
        :taylor_tangent_stmts => CODE_GENERATION,
        :run_dispatch => CODE_GENERATION,
        :Interpreter => CONSTRUCTION,
        :create_tape => CONSTRUCTION,
        :compile_exec_runs => CONSTRUCTION,
    ),
)
