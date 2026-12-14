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

using DenseNumericKernels: InfNorm, EuclideanNorm
using PolyhedralHomotopy: Polyhedral
using MonodromyHomotopy: Monodromy, MonodromyCode, MonodromyOptions,
    HeuristicDuplicates, CertifiedDuplicates,
    MonodromyResult, monodromy_permutations, weighted_normal, trace_residual,
    TraceTestResult, TraceTestCode, trace_test_settings, trace_test_on_slice, slice_traces,
    pencil_points, PencilTranslate, arrived_points, find_start_pair, rebase
import MonodromyHomotopy: trace_test, trace_tol, incomplete_tol
using HomotopyContinuationCore: HomotopyContinuationCore,
    System, CompositionSystem, FixedParameterSystem, SlicedSystem, variable_groups,
    expressions, nvariables, jacobian, newton,
    AffineSubspace, SubspaceCoords, ExtrinsicDescription, IntrinsicDescription, extrinsic, is_linear,
    ambient_dim, rand_subspace, set_parameters!, slice,
    TotalDegree, Continuation,
    Result, PathResult, Singularity, results, nsolutions,
    is_failed, is_nonsingular, is_singular, path_results,
    last_path_point, accuracy, UniquePoints, add_point!, clusters,
    TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!,
    AbstractHomotopy, AffineChart, AffineChartHomotopy, StraightLineHomotopy, SubspaceTracker, TrackerCode,
    RunSettings, SerialExecutor, executor, seed, show_progress, is_nested, with_seed, without_progress, nested_run,
    AbstractAlgorithm, AbstractResult,
    PathWork, WorkerPool, map_paths, NoReport, StepReport, NoStop,
    make_progress, NoProgress, next_progress!, random_gamma, on_chart!, is_homogeneous,
    chart
using StraightLinePrograms: CompileMode, Expression, evaluate, variables, nparameters,
    is_polynomial, num_den, stable_sort!, stable_sortperm, isgreater_than, variable, subs
import HomotopyContinuationCore: solve, system, subspace, solutions, solution,
    dim, codim, return_code, statistics, is_success, path_worker, algorithm_tracker_options,
    algorithm_endgame_options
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

# The run keywords enter here for the problems this package owns, as in
# HomotopyContinuationCore for systems and homotopies.
function solve(problem::Union{WitnessSet, AbstractVector{<:WitnessSet}}, args...; run...)
    any(a -> a isa RunSettings, args) && throw(MethodError(solve, (problem, args...)))
    return solve(problem, args..., RunSettings(; run...))
end

solve(::SlicedSystem, ::Union{Witness, Regeneration, IrreducibleDecomposition}, ::RunSettings) =
    throw(
    ArgumentError(
        "witness-set algorithms slice the system themselves; pass `system(S)` " *
            "instead of a `SlicedSystem`.",
    ),
)

export Witness, Regeneration, IrreducibleDecomposition, EquationSorting
export WitnessSet, move_slice, membership, MembershipCode, WitnessSetCode
export deflate, DeflationResult, deflations, is_regular
public MembershipResult, read_witness_data
export inconclusive_points
export irreducibility, Irreducibility
export NumericalIrreducibleDecomposition, witness_set, decomposed_dims
export irreducible_components, unresolved_witness_sets, DecompositionCode

include("precompile.jl")

end
