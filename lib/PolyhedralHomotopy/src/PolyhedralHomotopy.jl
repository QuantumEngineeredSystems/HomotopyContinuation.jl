"""
    PolyhedralHomotopy

Polyhedral (BKK-optimal) homotopy continuation using mixed subdivisions:
[`Polyhedral`](@ref) start systems, binomial start-system solving, and
[`mixed_volume`](@ref) computation built on [`HomotopyContinuationCore`](@ref).
"""
module PolyhedralHomotopy

using LinearAlgebra: LinearAlgebra
using Random: Random
using MixedSubdivisions: MixedSubdivisions
using PrecompileTools: @compile_workload

using DoubleDoubles: DoubleF64
using DenseNumericKernels: fast_abs, init!
using StraightLinePrograms: @var, EvaluatorKernels, FSMat, SystemSpec, compile_mode,
    lower, stable_sort!, support_coefficients
using HomotopyContinuationCore:
    AbstractExecutor, AbstractPathsAlgorithm, AffineChart, CloneableSystem,
    CoefficientHomotopy, CommonOptions, EarlyStop, EndgameCode, EndgameOptions,
    EndgameTracker, ExcessCheckers, HomotopyEvaluator, PathResult, PathRoute,
    RunSettings, SerialExecutor, SolveCache,
    System, SystemEvaluator, ToricHomotopy, Tracker, TrackerCode, TrackerOptions,
    TrackingPlan, WorkerPool,
    add_steps, as_system, cached_polyhedral_support, check_parameter_free, check_polynomial,
    check_projective_determined, check_square_or_overdetermined,
    checked_excess_residual_tol, checked_seed, endgame_tracker, executor, full_subspace,
    is_overdetermined, local_ntasks, never_stop,
    nvariables, projective_groups, random_seed,
    rebuild_sliced, seed, seeded_chart, solve, square_up, step!, to_early_stop,
    update_weights!, wait_all, with_projective_groups
import HomotopyContinuationCore:
    early_stop_callback, excess_residual_tol, npaths, path_worker,
    solve_cache, start_points, worker_pool

const LA = LinearAlgebra

include("support.jl")
include("binomial_system.jl")
include("polyhedral.jl")
include("precompile.jl")

export Polyhedral, mixed_volume

end # module
