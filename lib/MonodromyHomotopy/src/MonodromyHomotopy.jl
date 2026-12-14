"""
    MonodromyHomotopy

Monodromy group-action path tracking and completeness verification for
parameterized polynomial systems and linear slices: [`Monodromy`](@ref),
[`MonodromyOptions`](@ref), [`MonodromyResult`](@ref), and [`trace_test`](@ref).
"""
module MonodromyHomotopy

using EnumX: @enumx
using LinearAlgebra: LinearAlgebra
using MultivariatePolynomials: degree
using PrecompileTools: @compile_workload
using ProgressMeter: ProgressMeter
using Random: Random

using DenseNumericKernels: InfNorm
using StraightLinePrograms: @var, Expression, FSMat, FSVec, TaylorVector,
    evaluate!, exponents_coefficients, is_polynomial, map_subscripts, nparameters,
    stable_sort!, subs, taylor!, unique_variable
using HomotopyContinuationCore:
    AbstractAlgorithm, AbstractExecutor, AbstractHomotopy, AbstractSolutionResult,
    AffineChart, AffineChartHomotopy, AffineChartSystem, AffineSubspace,
    CertifiedEndpoint, CloneableSystem, CommonOptions, CompositionSystem, Continuation,
    DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL, DEFAULT_MAX_ORBIT_SIZE,
    EndgameCode, EndgameOptions, EndgameTracker,
    ExtrinsicSubspaceHomotopy, FixedParameterSystem, GroupActions,
    IntrinsicSubspaceHomotopy, LinearRowsSystem, NewtonCache, NewtonCode, NoProgress,
    NoReport, ParameterHomotopy, PathCode, PathResult, PathWork, ProgressSpinner,
    Result, ResultIterator, RunSettings, SerialExecutor, Singularity, SlicedSystem,
    StartPairSystem, SubspaceCoords, System, SystemEvaluator, SystemLike,
    TrackerCode, TrackerOptions, UniquePoints, WorkerPool,
    accuracy, add_point!, algorithm_tracker_options,
    ambient_coordinates!, ambient_dim, as_group_actions, as_system,
    certified_endpoint, check_option, check_parameter_free, check_start_length,
    check_subspace_pair, checked_seed, clusters, codim, compatible_projective_groups,
    conditioned_chart, dim, endgame_tracker, executor,
    extrinsic, find_match, finish_regular_endpoint!, full_subspace, group_compatible_with_subspace,
    has_actions, intrinsic, intrinsic_coordinates!, is_nested, is_nonsingular,
    is_success, make_progress, make_progress_spinner, map_paths, map_queue!, newton,
    newton_cache, no_group_actions, nsolutions, nvariables, on_chart!,
    path_report, place_on_chart!, points_match,
    projective_groups, rand_subspace, random_affine_chart, random_gamma, random_seed,
    rebuild_sliced, recluster, residual, resolved_coords,
    results, resume_track!, seed, set_parameters!, show_fields, show_progress,
    solutions, start_points, start_solutions, steps,
    system_evaluator, target_parameters!, to_ambient, track!,
    translate, with_loop_trackers, with_projective_groups, with_seed, with_solution
import HomotopyContinuationCore:
    chart, path_results, path_worker, return_code, show_field, solution,
    solution_indices, solve, statistics, system

const LA = LinearAlgebra

include("monodromy.jl")
include("trace_test.jl")
include("precompile.jl")

export Monodromy, MonodromyResult, MonodromyCode, monodromy_permutations
export trace_residual, base_point, trace_tol, incomplete_tol
export ReuseLoops, HeuristicDuplicates, MonodromyOptions
export independent_normal, weighted_normal
export trace_test, TraceTestCode

public TraceTestResult, trace_test_settings, trace_test_on_slice, slice_traces
public pencil_points, PencilTranslate, arrived_points
public AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode
public AbstractDuplicateCheck, CertifiedDuplicates
public monodromy_certified_solutions, monodromy_certify_candidate
public monodromy_file_certified!, monodromy_certified_endpoint
public EndpointRtol, find_start_pair, rebase

end # module
