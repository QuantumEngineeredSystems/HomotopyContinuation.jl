"""
    NumericalAlgebraicGeometry

Witness sets of the solution sets of polynomial systems, computed with
HomotopyContinuationCore: [`Witness`](@ref) computes one for a given dimension,
[`Regeneration`](@ref) one for every dimension, and [`IrreducibleDecomposition`](@ref) the
numerical irreducible decomposition. [`membership`](@ref), `trace_test` and
`intersect` work on a [`WitnessSet`](@ref).
"""
module NumericalAlgebraicGeometry

using LinearAlgebra: LinearAlgebra as LA
using Random: Random
using EnumX: @enumx
using PrecompileTools: @compile_workload

using MonodromyHomotopy: Monodromy, MonodromyCode, MonodromyOptions,
    HeuristicDuplicates,
    MonodromyResult, monodromy_permutations, weighted_normal, trace_residual,
    TraceTestResult, TraceTestCode, trace_test_settings, trace_test_on_slice, slice_traces,
    pencil_points, PencilTranslate, trace_step, find_start_pair, rebase
import MonodromyHomotopy: trace_test, trace_tol, incomplete_tol
using HomotopyContinuationCore: HomotopyContinuationCore,
    System, CompositionSystem, FixedParameterSystem, SlicedSystem, variable_groups,
    expressions, nvariables, jacobian, newton, NewtonCache,
    AffineSubspace, SubspaceCoords, ExtrinsicDescription, IntrinsicDescription,
    extrinsic, intrinsic, is_linear,
    ambient_dim, rand_subspace, set_parameters!, slice,
    TotalDegree, Continuation,
    Result, PathResult, Singularity, results, nsolutions,
    is_failed, is_singular, path_results,
    last_path_point, accuracy, UniquePoints, add_point!, clusters, recluster,
    TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!,
    AbstractHomotopy, AffineChart, AffineChartHomotopy, ParameterHomotopy, SubspaceTracker, TrackerCode,
    SystemEvaluator, system_evaluator, evaluate!, evaluate_and_jacobian!,
    RunSettings, SerialExecutor, ThreadedExecutor, executor, ntasks,
    seed, show_progress, is_nested,
    AbstractAlgorithm, AbstractStartSystemAlgorithm, EarlyStop, early_stop_callback,
    PathWork, WorkerPool, map_paths,
    make_progress, NoProgress, next_progress!, random_gamma, on_chart!, is_homogeneous,
    chart, InfNorm, EuclideanNorm,
    as_system, check_option, check_parameter_free, full_subspace, linear_equations,
    rebuild_sliced
using StraightLinePrograms: CompileMode, Expression, evaluate, variables, nparameters,
    is_polynomial, num_den, stable_sort!, stable_sortperm, isgreater_than, variable,
    unique_variable, subs, FSVec, FSMat, EMPTY_PARAMS
import HomotopyContinuationCore: solve, system, subspace, solutions, solution,
    dim, codim, return_code, statistics, is_success, path_worker, algorithm_tracker_options,
    algorithm_endgame_options, stops_after
using MultivariatePolynomials: differentiate
import MultivariatePolynomials: degree

include("utils.jl")
include("witness_set.jl")
include("witness_data.jl")
include("regeneration.jl")
include("u_homotopy.jl")
include("membership.jl")
include("intersection.jl")
include("deflation.jl")
include("decomposition.jl")

solve(::SlicedSystem, ::Union{Witness, Regeneration, IrreducibleDecomposition}, ::RunSettings) =
    throw(
    ArgumentError(
        "witness-set algorithms slice the system themselves; pass `system(S)` " *
            "instead of a `SlicedSystem`.",
    ),
)

export Witness, Regeneration, IrreducibleDecomposition
export WitnessSet, move_slice, membership, MembershipCode
export deflate
export irreducibility, Irreducibility
export witness_set, decomposed_dims
export irreducible_components

public EquationSorting, deflations, inconclusive_points, unresolved_witness_sets,
    WitnessSetCode, DecompositionCode
public DeflationResult, MembershipResult, NumericalIrreducibleDecomposition, read_witness_data

include("precompile.jl")

end
