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
const BOX = "RefValue{Any} box erases a factory or worker"
const CODEGEN = "builds a RuntimeGeneratedFunction from an expression and erases it behind a FunctionWrapper"
const PROGRESS = "ProgressMeter writes to `stdout`, an abstractly typed global, through untyped fields"
const VARIABLE_NAME = "names a user variable through its own `string`/`Symbol`"

const EXEMPTIONS = Dict(
    (:custom_evaluate!, "src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:custom_evaluate_and_jacobian!, "src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:custom_taylor!, "src/core/homotopy_evaluator.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:eval_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:eval_jac_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:taylor_compiled!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:evaluate_once!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:evaluate_and_jacobian_once!, "lib/StraightLinePrograms/src/lowering.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
    (:route_tracker, "src/solving/tracking_plan.jl", ":self") => BOX,
    (:stops_after, "src/solving/map_paths.jl", "FunctionWrappers.FunctionWrapper") => FUNCTION_WRAPPER,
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
    (:next_progress!, "src/solving/progress.jl", "ProgressMeter.next!") => PROGRESS,
    (:update_progress!, "src/solving/progress.jl", "ProgressMeter.update!") => PROGRESS,
    (:update_many_progress!, "src/solving/progress.jl", "ProgressMeter.update!") => PROGRESS,
    (:update_progress!, "src/solving/monodromy/solve.jl", "ProgressMeter.update!") => PROGRESS,
    (:update_progress!, "src/solving/monodromy/solve.jl", "ProgressMeter.finish!") => PROGRESS,
    (:support_mixed_volume, "src/solving/polyhedral.jl", ":self") => "MixedSubdivisions reports progress through ProgressMeter",
    (
        :support_mixed_volume, "src/solving/polyhedral.jl",
        "MixedSubdivisions.mixed_volume",
    ) => "MixedSubdivisions reports progress through ProgressMeter",
    (:polynomial_variable, "lib/StraightLinePrograms/src/expression.jl", "Base") => VARIABLE_NAME,
    (:variable_group_indices, "src/core/system.jl", "Base") => VARIABLE_NAME,
    (:compute_angular_part!, "src/solving/binomial_system.jl", "Base") => "`setprecision` stores the precision in a ScopedValue",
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
# grouped by the module whose sweep owns them.
const CODE_GENERATION = "builds kernel expressions at module load or code generation"
const ALLOCATING = "allocating convenience that returns a new array"
const CONSTRUCTION = "constructor or setup helper that allocates workspace buffers"

const NOT_KERNELS = Dict(
    HomotopyContinuation => Dict(
        :evaluate => ALLOCATING,
        :jacobian => ALLOCATING,
        :as_homotopy => "argument conversion for the allocating `evaluate` and `jacobian`",
        :evaluation_arguments => "argument conversion for the allocating `evaluate` and `jacobian`",
        :path_parameters => "argument conversion for the allocating `evaluate` and `jacobian`",
        :Homotopy => "the symbolic constructor builds its system through the dispatch exemptions",
        :MatrixWorkspace => CONSTRUCTION,
        :make_matrix_workspace => CONSTRUCTION,
        :Jacobian => CONSTRUCTION,
        :NewtonCorrector => CONSTRUCTION,
        :Predictor => CONSTRUCTION,
        :TrackerOptions => CONSTRUCTION,
        :TrackerConstants => CONSTRUCTION,
        :TrackerState => CONSTRUCTION,
        :Tracker => CONSTRUCTION,
        :Valuation => CONSTRUCTION,
        :start_jacobian_corank => "cold invalid-startvalue SVD rank diagnostic allocates a dense copy",
        :init! => "tracker/endgame `init!` calls `start_jacobian_corank` on invalid start values; pure `init!` methods are proved separately",
        :track! => "entry point calling `init!` (and `start_jacobian_corank` on invalid start values)",
    ),
    StraightLinePrograms => Dict(
        :cauchy_product_exprs => CODE_GENERATION,
        :expr_sum => CODE_GENERATION,
        :taylor_hyperbolic_stmts => CODE_GENERATION,
        :taylor_pow_recurrence_expr => CODE_GENERATION,
        :taylor_tangent_stmts => CODE_GENERATION,
        :operand_fields => CODE_GENERATION,
        :exec_variant => CODE_GENERATION,
        :compile_exec_instruction_branches => CODE_GENERATION,
        :execute_operands => CODE_GENERATION,
        :generate_execute_arms => CODE_GENERATION,
        :value_arm => CODE_GENERATION,
        :Interpreter => CONSTRUCTION,
        :create_tape => CONSTRUCTION,
        :compile_exec_instructions => CONSTRUCTION,
    ),
)

# Allocation-free tracking kernels that invoke `HomotopyEvaluator`. Because
# `HomotopyEvaluator` and `SystemEvaluator` are closed sum types whose `Custom`
# and `Kernels` arms reach `FunctionWrappers.reinit_wrapper`,
# raw `(:noalloc, :noboxing, :trim_compatible)` sees `FunctionWrappers` statically.
# Their zero-allocation property outside `FUNCTION_WRAPPER_BOUNDARIES` is proved in
# `test/quality/allocations.jl`, and their type stability outside `EXEMPTIONS` is
# proved by `test/quality/strict_mode/strict_mode.jl` and `test/quality/jet.jl`.
const EVALUATOR_BOUNDARY = "crosses HomotopyEvaluator sum type whose Custom/Kernels arms reach FunctionWrappers; proved zero-alloc outside FunctionWrappers in allocations.jl"

const EVALUATOR_BOUNDARY_KERNELS = Dict(
    HomotopyContinuation => Dict(
        :evaluate_residual! => EVALUATOR_BOUNDARY,
        :linearize! => EVALUATOR_BOUNDARY,
        :extended_prec_refinement_step! => EVALUATOR_BOUNDARY,
        :newton! => EVALUATOR_BOUNDARY,
        :init_newton! => EVALUATOR_BOUNDARY,
        :update! => "Predictor `update!` crosses HomotopyEvaluator; pure `WeightedNorm`/`Valuation` `update!` methods are proved separately",
        :use_extended_precision! => EVALUATOR_BOUNDARY,
        :update_precision! => EVALUATOR_BOUNDARY,
        :refine! => EVALUATOR_BOUNDARY,
        :refine_prediction! => EVALUATOR_BOUNDARY,
        :step! => EVALUATOR_BOUNDARY,
        :verify_endpoint_residual! => EVALUATOR_BOUNDARY,
        :verify_endpoint! => EVALUATOR_BOUNDARY,
        :accept_singular! => EVALUATOR_BOUNDARY,
        :predict_and_finalize! => EVALUATOR_BOUNDARY,
        :give_up! => EVALUATOR_BOUNDARY,
        :singular_endgame_step! => EVALUATOR_BOUNDARY,
        :tracking_stopped! => EVALUATOR_BOUNDARY,
        :classify_endpoint! => EVALUATOR_BOUNDARY,
        :classify_in_double_double! => EVALUATOR_BOUNDARY,
        :refine_in_double_double! => EVALUATOR_BOUNDARY,
        :jacobian_column! => EVALUATOR_BOUNDARY,
        :jacobian_cond! => EVALUATOR_BOUNDARY,
        :newton_step! => EVALUATOR_BOUNDARY,
        :converges_quadratically! => EVALUATOR_BOUNDARY,
    ),
)
