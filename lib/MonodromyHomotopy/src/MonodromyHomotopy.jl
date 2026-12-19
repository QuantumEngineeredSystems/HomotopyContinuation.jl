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
using Random: Random

using StraightLinePrograms: @var, Expression, FSMat, FSVec, TaylorVector,
    evaluate!, evaluate_and_jacobian!, exponents_coefficients, is_polynomial,
    map_subscripts, nparameters, stable_sort!, subs, taylor!, unique_variable,
    variables
using HomotopyContinuationCore:
    AbstractAlgorithm, AbstractExecutor, AbstractSolutionResult,
    AffineChart, AffineChartHomotopy, AffineSubspace,
    CloneableSystem, CommonOptions, CompositionSystem, Continuation,
    EndgameCode, EndgameOptions, EndgameTracker,
    FixedParameterSystem, GPUMonodromyLoopSpec, GPUPathStatus, GroupActions, InfNorm,
    NewtonCache, NoProgress,
    ParameterHomotopy, PathCode, PathResult, PathWork,
    Result, ResultIterator, RunSettings, SerialExecutor, Singularity, SlicedSystem,
    StopOnNonRegular, SubspaceCoords, SubspaceTracker, System, SystemEvaluator, SystemLike,
    ThreadedExecutor, TrackSeed, Tracker, TrackerCode, TrackerOptions, UniquePoints, WorkerPool,
    accepted_steps, accuracy, add_point!,
    ambient_dim, as_system,
    check_option, check_parameter_free,
    clusters, codim, compatible_projective_groups,
    conditioned_chart, current_point, dim, endgame_steps, executor, expressions,
    extrinsic, find_match, full_subspace, gpu_monodromy_spec, gpu_monodromy_wave_target,
    homogenize_subspace, is_nested, is_singular,
    is_success, make_progress, map_paths, map_queue!, newton,
    nsolutions, ntasks, nvariables, on_chart!, parameters,
    projective_groups, rand_subspace, random_gamma,
    rebuild_sliced, rejected_steps, residual,
    results, seed, set_parameters!, set_subspace!, show_fields, show_progress,
    solutions, start_points, start_solutions, sweep_subspace_paths,
    system_evaluator, track!, track_seed, track_segment!,
    translate, update_path_result, update_progress!, used_extended_precision,
    with_queue_workers, with_worker_state
import HomotopyContinuationCore:
    algorithm_endgame_options, algorithm_tracker_options,
    chart, finish_gpu_monodromy_wave!, gpu_homotopy_spec, pack_monodromy_wave,
    path_results, path_worker, return_code, show_field, solution,
    solve, statistics, system

const LA = LinearAlgebra

include("monodromy.jl")
include("monodromy/gpu.jl")
include("trace_test.jl")
include("precompile.jl")

export Monodromy, MonodromyOptions, MonodromyCode
export trace_test, TraceTestCode

public monodromy_permutations, trace_residual, base_point, trace_tol, incomplete_tol, ReuseLoops
public MonodromyResult, HeuristicDuplicates, independent_normal, weighted_normal
public TraceTestResult, trace_test_settings, trace_test_on_slice, slice_traces
public pencil_points, PencilTranslate, trace_step
public AbstractDuplicateCheck, AbstractDuplicateStore, DuplicateVerdict
public check_duplicate_check, duplicate_store, prepare_candidate, admit_candidate!
public prepare_cache, empty_candidates
public EndpointRtol, find_start_pair, rebase

end # module
