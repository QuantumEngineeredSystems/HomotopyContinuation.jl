"""
    HomotopyContinuation

Numerical homotopy continuation for systems of polynomial and analytic equations.
Build a [`System`](@ref) from [`@var`](@ref) or [`@polyvar`](@ref) variables and
compute its isolated solutions with [`solve`](@ref).
"""
module HomotopyContinuation

using LinearAlgebra: LinearAlgebra
using Random: Random
using Serialization: Serialization
using Printf: Printf
using ProgressMeter: ProgressMeter
using SciMLPublic: @public

using EnumX: @enumx
using Moshi.Data: @data
using Moshi.Match: @match

using MultivariatePolynomials: MultivariatePolynomials
import MultivariatePolynomials: coefficients, degree, differentiate, monomials
using DynamicPolynomials: @polyvar
using MixedSubdivisions: MixedSubdivisions

import FunctionWrappers: FunctionWrapper
using CommonSolve: CommonSolve

using PrecompileTools: @compile_workload

"""
    @polyvar x y z[1:3]

Create the DynamicPolynomials variables `x`, `y` and the vector `z`, re-exported
from DynamicPolynomials. [`System`](@ref) accepts polynomials in these variables
as well as [`Expression`](@ref)s in [`@var`](@ref) variables.
"""
:(@polyvar)

export @polyvar, solve, System
export CompositionSystem, compose
export FixedParameterSystem, FixedParameterHomotopy, fix_parameters
export @var, @unique_var, Expression, differentiate, subs, num_den
export expand, to_dict, horner, monomials, dense_poly, rand_poly, is_polynomial
export coefficients, coeffs_as_dense_poly
export exponents_coefficients, poly_from_exponents_coefficients
export to_number, evaluate, jacobian
export CompileMode
export solutions, real_solutions, nsolutions, nreal, nsingular, nnonsingular, nat_infinity
export nexcess_solutions, nfailed
export nresults, results, multiplicity, Singularity
export is_success, is_singular, is_nonsingular, is_at_infinity, is_real, is_excess_solution
export return_code, PathResultCode
export is_failed
export TotalDegree, Polyhedral, Result, PathResult, mixed_volume
export Continuation, ParameterSweep, Monodromy
export excess_residual_tol
export path_results, seed, npaths, failed, at_infinity
export recluster, clusters, cluster_of
export statistics, ResultStatistics
export solution, accuracy, residual, steps, accepted_steps, rejected_steps
export winding_number, condition_jacobian, last_path_point
export path_number, start_solution, valuation
export TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!
export path_iterator, path_info, PathInfo, PathStep, path_table
export ParameterHomotopy, Homotopy, expressions, equation_scales
export nvariables, nparameters, variables, parameters, variable_groups
export set_solution!, get_solution!
export GroupActions, SymmetricGroup
export UniquePoints, search_in_radius, add_point!, multiplicities, unique_points
export satisfies_triangle_inequality, InfNorm, EuclideanNorm
export LinearSubspace, ExtrinsicDescription, IntrinsicDescription
export intrinsic, extrinsic, is_linear, dim, codim, ambient_dim, SubspaceCoords
export rand_subspace, rand_subspace!, translate, geodesic, geodesic_distance, coord_change
export IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, set_subspaces!, set_parameters!
export AffineChartHomotopy, on_affine_chart
export verify_solution_completeness, Completeness, TraceTest
export MonodromyResult, MonodromyCode, permutations, trace
export trace_residual, has_trace_test, base_point
export ReuseLoops, DuplicateCheck, MonodromyOptions
export independent_normal, weighted_normal
export slice
export ResultIterator, result_iterator, selection, select_paths, restrict, start_solutions
export total_degree_start_solutions
export trace_test, TraceTestResult, TraceTestCode
export system, linear_subspace, degree, degrees
export newton, NewtonResult, NewtonCache, NewtonReturnCode
export SerialExecutor, ThreadedExecutor, DistributedExecutor
export SemialgebraicSetsHCSolver
export write_solutions, read_solutions, write_parameters, read_parameters

@public TaylorVector, DoubleF64, ComplexDF64
@public evaluate!, evaluate_and_jacobian!, taylor!
@public StraightLineHomotopy, SubspaceTracker
@public SlicedSystem, chart
@public MatrixWorkspace, updated!, factorize!, iterative_refinement!
@public skeel_row_scaling!, apply_row_scaling!
@public inf_norm, inf_distance, euclidean_norm, euclidean_distance
@public WeightedNorm, weighted_norm, weighted_distance
@public NoProgress, next_progress!, make_progress, make_progress_spinner
@public InstructionSequence, Interpreter, execute!, instruction_sequences
@public foreach_path, replay_ntasks
@public AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode
@public monodromy_certified_solutions, monodromy_certify_candidate
@public monodromy_file_certified!, monodromy_certified_endpoint
@public TrackerCode, EndgameCode, start_parameters!, target_parameters!
@public AbstractSolutionResult, AbstractResult, AbstractHomotopy
@public AbstractExecutor, DEFAULT_REAL_TOL, chart
@public RunSettings, executor, show_progress, ntasks, worker_ids, batch_size
@public PathWork, WorkerPool, with_worker_state, map_paths, stops_after
@public map_queue!, with_loop_trackers, path_worker, NoReport, StepReport, NoStop
@public EndpointRtol, find_start_pair, rebase
@public random_gamma, on_chart!, is_homogeneous, AbstractAlgorithm
@public algorithm_tracker_options, algorithm_endgame_options

const MP = MultivariatePolynomials

using StraightLinePrograms: @var, @unique_var, Expression, subs, to_number,
    expand, num_den, horner, to_dict, is_polynomial,
    exponents_coefficients, poly_from_exponents_coefficients,
    dense_poly, rand_poly, coeffs_as_dense_poly,
    TaylorVector, InstructionSequence, Interpreter, execute!, CompileMode,
    DoubleF64, ComplexDF64, FSVec, FSMat,
    stable_sort!, stable_sortperm, isgreater_than, insertion_sort!,
    is_variable, variable_array,
    unique_variable, map_subscripts, as_variables, as_expressions,
    divide_coefficients, expression_scale, has_real_coefficients,
    expression_degrees, weighted_degrees, variable_group_degrees, default_variables,
    rational_variables, effective_variables_excluding,
    vectors, taylor_op_pow_int,
    SystemSpec, EvaluatorKernels, Evaluator, lower, EMPTY_PARAMS
# The systems and homotopies of the core add their own methods.
import StraightLinePrograms: evaluate, variables, evaluate!, evaluate_and_jacobian!, taylor!,
    nparameters, compile_mode, instruction_sequences,
    evaluate_once!, evaluate_and_jacobian_once!, support_coefficients

include("utils.jl")
include("primitives/norms.jl")
include("primitives/linear_algebra.jl")

include("core/abstract_types.jl")
include("solving/support.jl")
include("core/linear_subspace.jl")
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
include("tracking/path_info.jl")
include("tracking/path_info_api.jl")
include("tracking/valuation.jl")
include("tracking/endgame_tracker.jl")
include("solving/group_actions.jl")
include("solving/voronoi_tree.jl")
include("solving/unique_points.jl")
include("solving/executor.jl")
include("solving/worker_state.jl")
include("solving/binomial_system.jl")
include("solving/path_result.jl")
include("solving/progress.jl")
include("solving/excess_solution.jl")
include("solving/algorithm.jl")
include("solving/total_degree.jl")
include("solving/map_paths.jl")
include("solving/tracking_plan.jl")
include("solving/polyhedral.jl")
include("solving/result.jl")
include("solving/solution_files.jl")
include("solving/starts.jl")
include("solving/solve.jl")
include("solving/homotopy_solve.jl")
include("solving/slice.jl")
include("solving/multi_homogeneous.jl")
include("solving/subspace_solve.jl")
include("solving/track_paths.jl")
include("solving/sweep.jl")
include("solving/result_iterator.jl")
include("solving/monodromy.jl")
include("solving/trace_test.jl")
include("solving/run_keywords.jl")

include("precompile.jl")

end # module
