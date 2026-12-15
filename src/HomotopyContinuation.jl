"""
    HomotopyContinuation

Numerical homotopy continuation for systems of polynomial and analytic equations.
Build a [`System`](@ref) from [`@var`](@ref) or [`@polyvar`](@ref) variables and
compute its isolated solutions with [`solve`](@ref).
"""
module HomotopyContinuation

using CommonSolve: init, solve!
using DynamicPolynomials: @polyvar
using MultivariatePolynomials: coefficients, degree, differentiate, monomials
using PrecompileTools: @compile_workload
using StraightLinePrograms: @var, Expression, subs, to_number, expand,
    dense_poly, rand_poly, coeffs_as_dense_poly, TaylorVector, CompileMode,
    evaluate, variables, evaluate!, evaluate_and_jacobian!, taylor!,
    nparameters, instruction_sequences
using PolyhedralHomotopy: Polyhedral, mixed_volume
using MonodromyHomotopy:
    Monodromy, MonodromyResult, MonodromyCode, monodromy_permutations,
    trace_residual, base_point, trace_tol, incomplete_tol,
    ReuseLoops, HeuristicDuplicates, MonodromyOptions,
    independent_normal, weighted_normal,
    trace_test, TraceTestCode, TraceTestResult, trace_test_settings,
    trace_test_on_slice, slice_traces, pencil_points, PencilTranslate, arrived_points,
    AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode,
    AbstractDuplicateCheck, CertifiedDuplicates,
    monodromy_certified_solutions, monodromy_certify_candidate,
    monodromy_file_certified!, monodromy_certified_endpoint,
    EndpointRtol, find_start_pair, rebase
using HomotopyContinuationCore:
    solve, System, CompositionSystem, compose,
    FixedParameterSystem, FixedParameterHomotopy, fix_parameters,
    jacobian, solutions, real_solutions, nsolutions,
    results, multiplicity, Singularity,
    is_success, is_singular, is_nonsingular, is_at_infinity, is_real, is_excess_solution,
    return_code, PathCode, is_failed,
    TotalDegree, Result, PathResult,
    Continuation, ParameterSweep, excess_residual_tol,
    path_results, npaths, failed, at_infinity, recluster, clusters, statistics,
    solution, accuracy, residual, steps, accepted_steps, rejected_steps,
    winding_number, condition_jacobian, last_path_point,
    path_number, start_solution, valuation,
    TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!,
    path_iterator, path_info, PathInfo, PathStep, path_table,
    ParameterHomotopy, Homotopy, expressions, equation_scales,
    nvariables, parameters, variable_groups,
    VariableGroup, Projective, Affine, projective_groups,
    set_solution!, get_solution!, orbit,
    UniquePoints, search_in_radius, add_point!,
    AffineSubspace, ExtrinsicDescription, IntrinsicDescription,
    intrinsic, extrinsic, is_linear, dim, codim, ambient_dim, SubspaceCoords,
    rand_subspace, rand_subspace!, translate, geodesic, geodesic_distance, coord_change,
    IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, set_parameters!,
    AffineChartHomotopy, on_affine_chart,
    trace, slice,
    ResultIterator, selection, select_paths, restrict, start_solutions,
    total_degree_start_solutions,
    system, subspace, degrees,
    newton, NewtonResult, NewtonCache, NewtonCode,
    SerialExecutor, ThreadedExecutor, DistributedExecutor,
    write_solutions, read_solutions, write_parameters, read_parameters,
    StraightLineHomotopy, SubspaceTracker, SlicedSystem, chart, AffineChart,
    NoProgress, next_progress!, make_progress, make_progress_spinner,
    foreach_path, replay_ntasks,
    TrackerCode, EndgameCode, start_parameters!, target_parameters!,
    AbstractSolutionResult, AbstractResult, AbstractHomotopy,
    AbstractExecutor, DEFAULT_REAL_TOL,
    RunSettings, executor, seed, show_progress, ntasks, worker_ids, batch_size,
    is_nested, with_seed, without_progress, nested_run,
    PathWork, WorkerPool, with_worker_state, map_paths, stops_after,
    map_queue!, with_queue_workers, path_worker, NoReport, StepReport, NoStop,
    residual_in_double_double, TrackSeed, track_seed,
    random_gamma, on_chart!, is_homogeneous, AbstractAlgorithm,
    algorithm_tracker_options, algorithm_endgame_options,
    FAST_TRACKER_OPTIONS, CONSERVATIVE_TRACKER_OPTIONS,
    InfNorm, EuclideanNorm, WeightedNorm, satisfies_triangle_inequality,
    MatrixWorkspace, updated!, factorize!, iterative_refinement!,
    skeel_row_scaling!, apply_row_scaling!

"""
    @polyvar x y z[1:3]

Create the DynamicPolynomials variables `x`, `y` and the vector `z`, re-exported
from DynamicPolynomials. [`System`](@ref) accepts polynomials in these variables
as well as [`Expression`](@ref)s in [`@var`](@ref) variables.
"""
:(@polyvar)

"""
    SemialgebraicSetsHCSolver(alg = TotalDegree(); real_tol, compile, run...)

A `SemialgebraicSets.AbstractAlgebraicSolver` backed by homotopy continuation,
for use with `SemialgebraicSets.@set` and `algebraicset`. Load SemialgebraicSets
to make it available.

`alg` (a [`TotalDegree`](@ref) or [`Polyhedral`](@ref)) and the run keywords
`executor`, `seed` and `show_progress` are forwarded to [`solve`](@ref), with the
same defaults; the seed is drawn once, so every solve of one solver repeats it.
`compile` goes to [`System`](@ref), and `real_tol` to [`real_solutions`](@ref),
which is what selects the returned points.

With SemialgebraicSets loaded, [`solve`](@ref) also takes an algebraic set
directly and returns the full [`Result`](@ref).

```julia
using HomotopyContinuation, SemialgebraicSets
@polyvar x y
collect(SemialgebraicSets.@set x^2 == 1 && y^2 == 2 SemialgebraicSetsHCSolver())
```
"""
function SemialgebraicSetsHCSolver(args...; kwargs...)
    Base.@nospecialize args kwargs
    # The extension's zero-argument method is more specific than this `Vararg` one,
    # so it takes over once SemialgebraicSets is loaded.
    throw(
        ArgumentError(
            "`SemialgebraicSetsHCSolver` needs the SemialgebraicSets extension. " *
                "Run `using SemialgebraicSets`.",
        ),
    )
end

export @polyvar, solve, System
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
export TotalDegree, Polyhedral, Result, PathResult, mixed_volume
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
export SemialgebraicSetsHCSolver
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
public map_queue!, with_queue_workers, path_worker, NoReport, StepReport, NoStop
public residual_in_double_double, TrackSeed, track_seed
public EndpointRtol, find_start_pair, rebase
public random_gamma, on_chart!, is_homogeneous, AbstractAlgorithm
public algorithm_tracker_options, algorithm_endgame_options
public FAST_TRACKER_OPTIONS, CONSERVATIVE_TRACKER_OPTIONS

include("precompile.jl")

end # module
