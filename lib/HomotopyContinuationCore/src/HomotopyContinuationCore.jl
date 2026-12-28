"""
    HomotopyContinuationCore

Core numerical homotopy continuation engine: systems, homotopies, adaptive path
and endgame tracking, execution runtime, and isolated-solution solvers.
"""
module HomotopyContinuationCore

using LinearAlgebra: LinearAlgebra
using libblastrampoline_jll: libblastrampoline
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
export @var, Expression, differentiate, subs
export evaluate, jacobian
export solutions, real_solutions, nsolutions
export results, multiplicity, Singularity
export is_success, is_singular, is_at_infinity, is_real
export return_code, PathCode
export TotalDegree, ProductStart, CartesianProductStarts, Result, PathResult
export Continuation, ParameterSweep
export path_results
export recluster, clusters
export statistics
export solution, accuracy, residual
export TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track
export ParameterHomotopy, Homotopy, expressions
export variables, parameters, variable_groups
export AffineSubspace
export dim, codim
export rand_subspace
export slice
export system, subspace, degree
export newton
export SerialExecutor, ThreadedExecutor, DistributedExecutor, GPUExecutor, GPUPrecision

public fix_parameters, CompileMode, NewtonCode
public path_number, start_solution, path_info
public is_excess_solution, is_failed
public expand, monomials, coefficients, degrees, nvariables, nparameters, npaths
public Projective, Affine, orbit, InfNorm, EuclideanNorm, SubspaceCoords
public CompositionSystem, FixedParameterSystem, FixedParameterHomotopy
public equation_scales, VariableGroup, projective_groups
public ResultIterator, selection, select_paths, restrict, start_solutions
public total_degree_start_solutions
public winding_number, accepted_steps, rejected_steps, last_path_point, valuation
public track!, path_iterator, PathInfo, PathStep
public IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, AffineChartHomotopy
public set_parameters!, NewtonResult, NewtonCache
public ExtrinsicDescription, IntrinsicDescription, intrinsic, extrinsic, is_linear
public ambient_dim, rand_subspace!, translate, geodesic, geodesic_distance, coord_change
public UniquePoints, add_point!, search_in_radius
public write_solutions, read_solutions, write_parameters, read_parameters
public evaluate!, evaluate_and_jacobian!, taylor!
public StraightLineHomotopy, SubspaceTracker, track_segment!
public sweep_subspace_paths, StopOnNonRegular, set_subspace!
public SlicedSystem, chart, AffineChart
public satisfies_triangle_inequality
public NoProgress, next_progress!, make_progress, update_progress!
public instruction_sequences
public init, solve!, foreach_path, foreach_path_view, replay_ntasks, PathView, fill_start!
public DigestProjection, CompactDigest32, CompactDigest64
public digest_point, find_digest_collisions!, merge_digests, merge_shards, verify_collisions!
public TrackerCode, EndgameCode
public TrackSeed, track_seed, current_point, endgame_steps, used_extended_precision
public update_path_result, residual_in_double_double, clone_homotopy
public AbstractSolutionResult, AbstractHomotopy
public AbstractExecutor, DEFAULT_REAL_TOL
public RunSettings, executor, seed, show_progress, ntasks, worker_ids, batch_size
public gpu_backend, gpu_precision, fallback_executor, workgroup_size, min_gpu_paths
public GPUPathStatus, GPUSLPData, GPULinearRows, GPUSubspaceData, GPUHomotopySpec,
    GPUUnsupportedSpec, GPUTrackingData, GPUTotalDegreeSpec, GPUStartTargetSpec,
    GPUParameterSpec, GPUParameterSweepSpec, GPUPolyhedralSpec, GPUMonodromyLoopSpec,
    GPUExtrinsicSubspaceSpec, GPUIntrinsicSubspaceSpec
public gpu_homotopy_spec, lower_tracking_plan, gpu_polyhedral_spec, gpu_monodromy_spec
public gpu_start_point, work_start_solution, fill_work_start!, is_gpu_backend,
    extract_endgame_tracker
public finish_gpu_batch!, finish_gpu_batch_view!, replay_paths_view
public pack_monodromy_wave, finish_gpu_monodromy_wave!
public has_early_stop
public newton_convergence_h, NewtonIterate, classify_newton_iterate, verify_newton, use_chord
public chord_rejected, accepted_ω, trust_region_step, accepted_step_size, rejected_step_size
public is_nested
public PathWork, WorkerPool, with_worker_state, map_paths, stops_after
public map_queue!, with_queue_workers, path_worker, work_modules
public random_gamma, on_chart!, is_homogeneous, AbstractAlgorithm
public algorithm_tracker_options, algorithm_endgame_options
public AbstractStartSystemAlgorithm, PathRoute, HomotopyRoute, route_homotopy
public TrackingPlan, SelectedPaths, plan_route, tracker_options, endgame_options, SolveCache, track_route!
public worker_pool, solve_cache, start_points, early_stop_callback
public CommonOptions, EarlyStop, checked_excess_residual_tol
public ExcessCheckers, square_up, chart_polynomial_system
public SystemEvaluator, homogenize_subspace
public CloneableSystem, as_system, full_subspace, linear_equations, rebuild_sliced
public check_parameter_free
public GroupActions, SystemLike
public check_option, compatible_projective_groups
public conditioned_chart, find_match, show_field, show_fields
public system_evaluator

const MP = MultivariatePolynomials
const LA = LinearAlgebra

using DoubleDoubles: DoubleF64, ComplexDF64, quick_two_sum, two_sum, two_diff, two_prod
using StraightLinePrograms: @var, Expression, subs,
    expand, is_polynomial,
    TaylorVector, InstructionSequence, JacobianAssignment,
    DeviceInstructionArgs, DeviceRun, compile_device_program, CompileMode,
    FSVec, FSMat,
    stable_sortperm, isgreater_than, insertion_sort!,
    is_variable,
    as_variables, as_expressions,
    divide_coefficients, expression_scale, has_real_coefficients,
    expression_degrees, weighted_degrees, variable_group_degrees, default_variables,
    vectors, taylor_op_pow_int, op_inv, in_fast_window,
    SystemSpec, EvaluatorKernels, Evaluator, lower, EMPTY_PARAMS
# The systems and homotopies of the core add their own methods.
import StraightLinePrograms: evaluate, variables, evaluate!, evaluate_and_jacobian!,
    taylor!, taylor_pair!,
    nparameters, compile_mode, instruction_sequences, constant_param_derivative,
    evaluate_once!, evaluate_and_jacobian_once!, support_coefficients

include("utils.jl")

include("primitives/norms.jl")
include("primitives/linear_algebra/workspace.jl")
include("primitives/linear_algebra/factorize.jl")
include("primitives/linear_algebra/solve.jl")
include("primitives/linear_algebra/scaling.jl")
include("primitives/linear_algebra/refinement.jl")
include("primitives/linear_algebra/condition.jl")
include("primitives/linear_algebra/jacobian.jl")
include("primitives/linear_algebra/extended.jl")

include("core/abstract_types.jl")
include("core/affine_subspace.jl")
include("core/total_degree_start_system.jl")
include("core/multi_homogeneous_start_system.jl")
include("core/affine_chart_system.jl")
include("core/linear_rows_system.jl")
include("core/randomized_system.jl")
include("core/composed_system.jl")
include("core/bound_parameter_system.jl")
include("core/system_evaluator.jl")
include("core/system.jl")
include("core/serialization.jl")
include("core/composition_system.jl")
include("core/fixed_parameter_system.jl")
include("core/sliced_system.jl")
include("core/straight_line_homotopy.jl")
include("core/linear_parameter_homotopy.jl")
include("core/subspace_homotopies.jl")
include("core/affine_chart.jl")
include("core/fixed_parameter_homotopy.jl")
include("core/homotopy_evaluator.jl")
include("core/system_evaluate.jl")
include("core/symbolic_homotopy.jl")

include("tracking/step_control.jl")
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
include("runtime/compact_digest.jl")
include("runtime/run_keywords.jl")

include("solvers/total_degree.jl")
include("solvers/product_start.jl")
include("solvers/solve.jl")
include("solvers/homotopy_solve.jl")
include("solvers/slice.jl")
include("solvers/multi_homogeneous.jl")
include("solvers/subspace_solve.jl")
include("solvers/sweep.jl")
include("runtime/gpu_interface.jl")
include("runtime/gpu_handoff.jl")

include("precompile.jl")

end # module
