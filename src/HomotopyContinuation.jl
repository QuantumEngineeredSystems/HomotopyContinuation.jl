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
using StraightLinePrograms: @var, Expression, subs, expand,
    dense_poly, rand_poly, coeffs_as_dense_poly, TaylorVector, CompileMode,
    evaluate, variable, variables, evaluate!, evaluate_and_jacobian!, taylor!,
    nparameters
using PolyhedralHomotopy: Polyhedral, mixed_volume
using MonodromyHomotopy:
    Monodromy, MonodromyResult, MonodromyCode, monodromy_permutations,
    trace_residual, base_point, trace_tol, incomplete_tol,
    ReuseLoops, HeuristicDuplicates, MonodromyOptions,
    independent_normal, weighted_normal,
    trace_test, TraceTestCode, TraceTestResult, EndpointRtol
using HomotopyContinuationCore:
    solve, System, CompositionSystem,
    FixedParameterSystem, FixedParameterHomotopy, fix_parameters,
    jacobian, solutions, real_solutions, nsolutions,
    results, multiplicity, Singularity,
    is_success, is_singular, is_at_infinity, is_real, is_excess_solution,
    return_code, PathCode, is_failed,
    TotalDegree, ProductStart, CartesianProductStarts, Result, PathResult,
    PathView, foreach_path_view, fill_start!,
    DigestProjection, CompactDigest32, CompactDigest64,
    digest_point, find_digest_collisions!, merge_digests, merge_shards, verify_collisions!,
    Continuation, ParameterSweep,
    path_results, npaths, recluster, clusters, statistics,
    solution, accuracy, residual, accepted_steps, rejected_steps,
    winding_number, last_path_point,
    path_number, start_solution, valuation,
    TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!,
    path_iterator, path_info, PathInfo, PathStep,
    ParameterHomotopy, Homotopy, expressions, equation_scales,
    nvariables, parameters, variable_groups,
    VariableGroup, Projective, Affine,
    orbit,
    UniquePoints, search_in_radius, add_point!,
    AffineSubspace, ExtrinsicDescription, IntrinsicDescription,
    intrinsic, extrinsic, is_linear, dim, codim, ambient_dim, SubspaceCoords,
    rand_subspace, rand_subspace!, translate, geodesic, geodesic_distance, coord_change,
    IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, set_parameters!,
    AffineChartHomotopy,
    slice,
    ResultIterator, selection, select_paths, restrict, start_solutions,
    total_degree_start_solutions,
    system, subspace, degrees,
    newton, NewtonResult, NewtonCache, NewtonCode,
    SerialExecutor, ThreadedExecutor, DistributedExecutor, GPUExecutor, GPUPrecision,
    write_solutions, read_solutions, write_parameters, read_parameters,
    StraightLineHomotopy, SubspaceTracker, SlicedSystem, chart, AffineChart,
    TrackerCode, EndgameCode,
    AbstractSolutionResult, AbstractHomotopy,
    AbstractExecutor, DEFAULT_REAL_TOL,
    RunSettings, executor, seed, show_progress, batch_size,
    gpu_backend, gpu_precision, fallback_executor, workgroup_size, min_gpu_paths,
    residual_in_double_double, clone_homotopy, TrackSeed, track_seed,
    on_chart!, is_homogeneous, AbstractAlgorithm,
    AbstractStartSystemAlgorithm,
    InfNorm, EuclideanNorm, satisfies_triangle_inequality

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
collect(
    SemialgebraicSets.@set x^2 == 1 && y^2 == 2 HomotopyContinuation.SemialgebraicSetsHCSolver()
)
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
export @var, Expression, differentiate, subs
export evaluate, jacobian
export solutions, real_solutions, nsolutions
export results, multiplicity, Singularity
export is_success, is_singular, is_at_infinity, is_real
export return_code, PathCode
export TotalDegree, ProductStart, CartesianProductStarts, Polyhedral, Result, PathResult,
    mixed_volume
export Continuation, ParameterSweep, Monodromy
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
export MonodromyOptions, MonodromyCode
export slice
export trace_test, TraceTestCode
export system, subspace, degree
export newton
export SerialExecutor, ThreadedExecutor, DistributedExecutor, GPUExecutor, GPUPrecision

public SemialgebraicSetsHCSolver
public fix_parameters, CompileMode, NewtonCode, variable
public path_number, start_solution, path_info
public is_excess_solution, is_failed
public expand, monomials, coefficients, degrees, nvariables, nparameters, npaths
public Projective, Affine, orbit, InfNorm, EuclideanNorm, SubspaceCoords
public monodromy_permutations, trace_residual, base_point, trace_tol, incomplete_tol, ReuseLoops
public AbstractAlgorithm, AbstractStartSystemAlgorithm, AbstractExecutor
public RunSettings, executor, seed, show_progress, DEFAULT_REAL_TOL
public batch_size, gpu_backend, gpu_precision, fallback_executor, workgroup_size, min_gpu_paths
public init, solve!
public AbstractHomotopy, clone_homotopy, residual_in_double_double
public TaylorVector, evaluate!, evaluate_and_jacobian!, taylor!
public satisfies_triangle_inequality, AbstractSolutionResult
public StraightLineHomotopy, SubspaceTracker, SlicedSystem
public AffineChart, chart, on_chart!, is_homogeneous
public TrackerCode, EndgameCode, TrackSeed, track_seed
public TraceTestResult, EndpointRtol
public CompositionSystem, FixedParameterSystem, FixedParameterHomotopy
public equation_scales, VariableGroup
public dense_poly, rand_poly, coeffs_as_dense_poly
public ResultIterator, selection, select_paths, restrict, start_solutions
public PathView, foreach_path_view, fill_start!
public DigestProjection, CompactDigest32, CompactDigest64
public digest_point, find_digest_collisions!, merge_digests, merge_shards, verify_collisions!
public total_degree_start_solutions
public winding_number, accepted_steps, rejected_steps, last_path_point, valuation
public track!, path_iterator, PathInfo, PathStep
public IntrinsicSubspaceHomotopy, ExtrinsicSubspaceHomotopy, AffineChartHomotopy
public set_parameters!, NewtonResult, NewtonCache
public ExtrinsicDescription, IntrinsicDescription, intrinsic, extrinsic, is_linear
public ambient_dim, rand_subspace!, translate, geodesic, geodesic_distance, coord_change
public UniquePoints, add_point!, search_in_radius
public write_solutions, read_solutions, write_parameters, read_parameters
public MonodromyResult, HeuristicDuplicates, independent_normal, weighted_normal

include("precompile.jl")

end # module
