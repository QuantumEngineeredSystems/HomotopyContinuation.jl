"""
    NumericalAlgebraicGeometry

Witness sets of the solution sets of polynomial systems, computed with
HomotopyContinuation: [`Witness`](@ref) computes one for a given dimension,
[`Regeneration`](@ref) one for every dimension, and [`Decomposition`](@ref) the
numerical irreducible decomposition. [`membership`](@ref), `trace_test` and
`intersect` work on a [`WitnessSet`](@ref).
"""
module NumericalAlgebraicGeometry

using LinearAlgebra: LinearAlgebra as LA
using Random: Random
import MultivariatePolynomials as MP
using EnumX: @enumx

using HomotopyContinuation: HomotopyContinuation,
    System, CompositionSystem, FixedParameterSystem, SlicedSystem, variable_groups,
    expressions, nvariables, jacobian,
    LinearSubspace, ExtrinsicDescription, IntrinsicDescription, extrinsic, is_linear,
    ambient_dim, rand_subspace, translate, set_subspaces!, slice,
    TotalDegree, Polyhedral, Continuation, Monodromy, MonodromyCode, MonodromyOptions,
    MonodromyResult, permutations, weighted_normal, trace_residual,
    TraceTestCode, TraceTestResult,
    Result, PathResult, Singularity, solution, results, nresults, nsolutions,
    path_results, recluster, statistics, is_success, is_failed, is_nonsingular,
    last_path_point, UniquePoints, add_point!, unique_points,
    TrackerOptions, EndgameOptions, Tracker, EndgameTracker, track, track!,
    AbstractHomotopy, AffineChartHomotopy, StraightLineHomotopy, SubspaceTracker, TrackerCode,
    RunSettings, executor, show_progress, AbstractAlgorithm, AbstractResult,
    PathWork, WorkerPool, map_paths, NoReport, StepReport, NoStop,
    make_progress, NoProgress, next_progress!, random_gamma, on_chart!, is_homogeneous,
    find_start_pair, rebase, chart, inf_distance, euclidean_norm
using StraightLinePrograms: CompileMode, Expression, evaluate, variables, nparameters,
    is_polynomial, num_den, stable_sort!, stable_sortperm, isgreater_than, variable,
    as_variables
import HomotopyContinuation: solve, trace_test, system, linear_subspace, solutions,
    degrees, dim, codim, return_code, seed, path_worker, algorithm_tracker_options,
    algorithm_endgame_options
import MultivariatePolynomials: degree

include("utils.jl")
include("witness_set.jl")
include("regeneration.jl")
include("u_homotopy.jl")
include("membership.jl")
include("intersection.jl")
include("decomposition.jl")

# The run keywords enter here for the problems this package owns, as in
# HomotopyContinuation for systems and homotopies.
function solve(problem::Union{WitnessSet, AbstractVector{<:WitnessSet}}, args...; run...)
    any(a -> a isa RunSettings, args) && throw(MethodError(solve, (problem, args...)))
    return solve(problem, args..., RunSettings(; run...))
end

solve(::SlicedSystem, ::Union{Witness, Regeneration, Decomposition}, ::RunSettings) =
    throw(
    ArgumentError(
        "witness-set algorithms slice the system themselves; pass `system(S)` " *
            "instead of a `SlicedSystem`.",
    ),
)

export Witness, Membership, Regeneration, Intersection, Decomposition, EquationSorting
export WitnessSet, membership, MembershipCode, WitnessSetCode
export undecided_points, undecided_queries, nlost_paths
export irreducibility, Irreducibility
export NumericalIrreducibleDecomposition, ncomponents, witness_sets
export irreducible_components, unresolved_witness_sets, unresolved_degree, DecompositionCode

end
