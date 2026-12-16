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

using StraightLinePrograms: @var, Expression, FSMat, FSVec, TaylorVector,
    evaluate!, evaluate_and_jacobian!, exponents_coefficients, is_polynomial,
    map_subscripts, nparameters, stable_sort!, subs, taylor!, unique_variable,
    variables
using HomotopyContinuationCore:
    AbstractAlgorithm, AbstractExecutor, AbstractSolutionResult,
    AffineChart, AffineChartHomotopy, AffineSubspace,
    CertifiedEndpoint, CloneableSystem, CommonOptions, CompositionSystem, Continuation,
    EndgameCode, EndgameOptions, EndgameTracker,
    FixedParameterSystem, GroupActions, InfNorm,
    NewtonCache, NoProgress,
    ParameterHomotopy, PathCode, PathResult, PathWork, ProgressSpinner,
    Result, ResultIterator, RunSettings, SerialExecutor, Singularity, SlicedSystem,
    StopOnNonRegular, SubspaceCoords, SubspaceTracker, System, SystemEvaluator, SystemLike,
    TrackSeed, Tracker, TrackerCode, TrackerOptions, UniquePoints, WorkerPool,
    accepted_steps, accuracy, add_point!, algorithm_tracker_options,
    ambient_dim, as_system,
    certified_endpoint, check_option, check_parameter_free,
    checked_seed, clusters, codim, compatible_projective_groups,
    conditioned_chart, current_point, dim, endgame_steps, executor, expressions,
    extrinsic, find_match, full_subspace,
    is_linear, is_nested, is_singular,
    is_success, make_progress_spinner, map_queue!, newton,
    nsolutions, nvariables, on_chart!, parameters,
    projective_groups, rand_subspace, random_gamma, random_seed,
    rebuild_sliced, rejected_steps, residual,
    results, seed, set_parameters!, set_subspace!, show_fields,
    solutions, start_points, start_solutions, steps, sweep_subspace_paths,
    system_evaluator, track!, track_seed, track_segment!,
    translate, update_path_result, used_extended_precision, with_queue_workers, with_seed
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
public pencil_points, PencilTranslate
public AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode
public AbstractDuplicateCheck, CertifiedDuplicates
public monodromy_certified_solutions, monodromy_certify_candidate
public monodromy_file_certified!, monodromy_certified_endpoint
public EndpointRtol, find_start_pair, rebase

end # module
