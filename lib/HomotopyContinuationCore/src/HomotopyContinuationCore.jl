"""
    HomotopyContinuationCore

Core numerical homotopy continuation engine: systems, homotopies, adaptive path
and endgame tracking, execution runtime, and isolated-solution solvers.
"""
module HomotopyContinuationCore

using LinearAlgebra: LinearAlgebra
using Random: Random
using Serialization: Serialization
using Printf: Printf
using ProgressMeter: ProgressMeter

using EnumX: @enumx
using Moshi.Data: @data
using Moshi.Match: @match

using MultivariatePolynomials: MultivariatePolynomials
import MultivariatePolynomials: coefficients, degree, differentiate, monomials

import FunctionWrappers: FunctionWrapper
using CommonSolve: CommonSolve, init, solve!

using PrecompileTools: @compile_workload

export solve, System
export CompositionSystem, compose
export FixedParameterSystem, FixedParameterHomotopy, fix_parameters
export @var, Expression, differentiate, subs
export expand, monomials, dense_poly, rand_poly
export coefficients, coeffs_as_dense_poly
export to_number, evaluate, jacobian
export CompileMode
export solutions, real_solutions, nsolutions
export results, multiplicity, Singularity
export is_success, is_singular, is_nonsingular, is_at_infinity, is_real, is_excess_solution
export return_code, PathCode
export is_failed
export TotalDegree, Result, PathResult
export Continuation, ParameterSweep, Monodromy
export excess_residual_tol
export path_results, npaths, failed, at_infinity
export recluster, clusters
export statistics
export solution, accuracy, residual, steps, accepted_steps, rejected_steps
export winding_number, condition_jacobian, last_path_point
export path_number, start_solution, valuation
export TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!
export path_iterator, path_info, PathInfo, PathStep, path_table
export ParameterHomotopy, Homotopy, expressions, equation_scales
export nvariables, nparameters, variables, parameters, variable_groups
export VariableGroup, Projective, Affine, projective_groups
export set_solution!, get_solution!
export orbit
export UniquePoints, search_in_radius, add_point!
export InfNorm, EuclideanNorm
export AffineSubspace, ExtrinsicDescription, IntrinsicDescription
export intrinsic, extrinsic, is_linear, dim, codim, ambient_dim, SubspaceCoords
export rand_subspace, rand_subspace!, translate, geodesic, geodesic_distance, coord_change
export IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, set_parameters!
export AffineChartHomotopy, on_affine_chart
export MonodromyResult, MonodromyCode, monodromy_permutations, trace
export trace_residual, base_point, trace_tol, incomplete_tol
export ReuseLoops, HeuristicDuplicates, MonodromyOptions
export independent_normal, weighted_normal
export slice
export ResultIterator, selection, select_paths, restrict, start_solutions
export total_degree_start_solutions
export trace_test, TraceTestCode
export system, subspace, degree, degrees
export newton, NewtonResult, NewtonCache, NewtonCode
export SerialExecutor, ThreadedExecutor, DistributedExecutor
export write_solutions, read_solutions, write_parameters, read_parameters

public TaylorVector
public evaluate!, evaluate_and_jacobian!, taylor!
public StraightLineHomotopy, SubspaceTracker
public SlicedSystem, chart, AffineChart
public MatrixWorkspace, updated!, factorize!, iterative_refinement!
public skeel_row_scaling!, apply_row_scaling!
public WeightedNorm, satisfies_triangle_inequality
public NoProgress, next_progress!, make_progress, make_progress_spinner
public TraceTestResult, trace_test_settings, trace_test_on_slice, slice_traces, pencil_points, PencilTranslate, arrived_points
public instruction_sequences
public init, solve!, foreach_path, replay_ntasks
public AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode
public AbstractDuplicateCheck, CertifiedDuplicates
public monodromy_certified_solutions, monodromy_certify_candidate
public monodromy_file_certified!, monodromy_certified_endpoint
public TrackerCode, EndgameCode, start_parameters!, target_parameters!
public AbstractSolutionResult, AbstractResult, AbstractHomotopy
public AbstractExecutor, DEFAULT_REAL_TOL
public RunSettings, executor, seed, show_progress, ntasks, worker_ids, batch_size
public is_nested, with_seed, without_progress, nested_run
public PathWork, WorkerPool, with_worker_state, map_paths, stops_after
public map_queue!, with_loop_trackers, path_worker, NoReport, StepReport, NoStop
public EndpointRtol, find_start_pair, rebase
public random_gamma, on_chart!, is_homogeneous, AbstractAlgorithm
public algorithm_tracker_options, algorithm_endgame_options
public FAST_TRACKER_OPTIONS, CONSERVATIVE_TRACKER_OPTIONS
public AbstractPathsAlgorithm, PathRoute, TrackingPlan, SolveCache
public worker_pool, solve_cache, start_points, early_stop_callback
public CommonOptions, EarlyStop, never_stop, to_early_stop, checked_excess_residual_tol
public ExcessCheckers, square_up
public ToricHomotopy, update_weights!, CoefficientHomotopy
public SystemEvaluator, HomotopyEvaluator, endgame_tracker
public CloneableSystem, as_system, full_subspace, seeded_chart, rebuild_sliced
public check_parameter_free, check_polynomial, check_square_or_overdetermined
public check_projective_determined, is_overdetermined
public cached_polyhedral_support
public local_ntasks, with_projective_groups, add_steps, step!, checked_seed, random_seed, wait_all

const MP = MultivariatePolynomials
const LA = LinearAlgebra

using DoubleDoubles: DoubleF64, ComplexDF64
using DenseNumericKernels: InfNorm, EuclideanNorm, WeightedNorm,
    satisfies_triangle_inequality,
    MatrixWorkspace, Jacobian, updated!, factorize!, iterative_refinement!,
    skeel_row_scaling!, apply_row_scaling!,
    fast_abs, nanmin,
    copy_df64!, residual!, refinement_step!, refinement_step_with_norm!,
    reflector!, reflectorApply!, ldiv_adj_upper!,
    frobenius_ldiv_diff_norm2!, inf_norm_matrix, scaled_inverse_inf_norm_est!
import DenseNumericKernels: init!, update!
using StraightLinePrograms: @var, Expression, subs, to_number,
    expand, is_polynomial,
    exponents_coefficients,
    dense_poly, rand_poly, coeffs_as_dense_poly,
    TaylorVector, InstructionSequence, CompileMode,
    FSVec, FSMat,
    stable_sort!, stable_sortperm, isgreater_than, insertion_sort!,
    is_variable, variable_array,
    unique_variable, map_subscripts, as_variables, as_expressions,
    divide_coefficients, expression_scale, has_real_coefficients,
    expression_degrees, weighted_degrees, variable_group_degrees, default_variables,
    rational_variables, effective_variables_excluding,
    vectors, taylor_op_pow_int, op_inv,
    SystemSpec, EvaluatorKernels, Evaluator, lower, EMPTY_PARAMS
# The systems and homotopies of the core add their own methods.
import StraightLinePrograms: evaluate, variables, evaluate!, evaluate_and_jacobian!,
    taylor!, taylor_pair!,
    nparameters, compile_mode, instruction_sequences, constant_param_derivative,
    evaluate_once!, evaluate_and_jacobian_once!, support_coefficients

include("utils.jl")

include("core/abstract_types.jl")
include("core/affine_subspace.jl")
include("core/total_degree_start_system.jl")
include("core/affine_chart_system.jl")
include("core/linear_rows_system.jl")
include("core/randomized_system.jl")
include("core/composed_system.jl")
include("core/bound_parameter_system.jl")
include("core/start_pair_system.jl")
include("core/system_evaluator.jl")
include("core/system.jl")
include("core/serialization.jl")
include("core/composition_system.jl")
include("core/fixed_parameter_system.jl")
include("core/sliced_system.jl")
include("core/straight_line_homotopy.jl")
include("core/linear_parameter_homotopy.jl")
include("core/subspace_homotopies.jl")
include("core/toric_homotopy.jl")
include("core/affine_chart.jl")
include("core/fixed_parameter_homotopy.jl")
include("core/homotopy_evaluator.jl")
include("core/system_evaluate.jl")
include("core/symbolic_homotopy.jl")

include("tracking/newton_corrector.jl")
include("tracking/newton.jl")
include("tracking/predictor.jl")
include("tracking/tracker.jl")
include("tracking/tracker_stepsize.jl")
include("tracking/path_info.jl")
include("tracking/path_info_api.jl")
include("tracking/valuation.jl")
include("tracking/endgame_tracker.jl")
include("runtime/group_actions.jl")
include("runtime/voronoi_tree.jl")
include("runtime/unique_points.jl")
include("runtime/executor.jl")
include("runtime/worker_state.jl")
include("runtime/path_result.jl")
include("runtime/progress.jl")
include("runtime/excess_solution.jl")
include("runtime/algorithm.jl")
include("runtime/map_paths.jl")
include("runtime/tracking_plan.jl")
include("runtime/result.jl")
include("runtime/solution_files.jl")
include("runtime/starts.jl")
include("runtime/track_paths.jl")
include("runtime/result_iterator.jl")
include("runtime/run_keywords.jl")

include("solvers/total_degree.jl")
include("solvers/solve.jl")
include("solvers/homotopy_solve.jl")
include("solvers/slice.jl")
include("solvers/multi_homogeneous.jl")
include("solvers/subspace_solve.jl")
include("solvers/sweep.jl")
include("solvers/monodromy.jl")
include("solvers/trace_test.jl")

include("precompile.jl")

end # module
