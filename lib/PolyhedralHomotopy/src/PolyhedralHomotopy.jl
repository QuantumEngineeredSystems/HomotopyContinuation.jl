"""
    PolyhedralHomotopy

Polyhedral (BKK-optimal) homotopy continuation using mixed subdivisions:
[`Polyhedral`](@ref) start systems, binomial start-system solving, and
[`mixed_volume`](@ref) computation built on [`HomotopyContinuationCore`](@ref).
"""
module PolyhedralHomotopy

using Base.Checked: checked_add, checked_mul, checked_sub
using LinearAlgebra: LinearAlgebra
using Random: Random
using MixedSubdivisions: MixedSubdivisions
using PrecompileTools: @compile_workload

using DoubleDoubles: ComplexDF64, DoubleF64
using StraightLinePrograms: @var, Evaluator, EvaluatorKernels, FSMat, FSVec,
    SystemSpec, TaylorVector, compile_mode, lower, nparameters, op_inv,
    stable_sort!, support_coefficients
import StraightLinePrograms: evaluate!, evaluate_and_jacobian!, taylor!
using HomotopyContinuationCore:
    AbstractExecutor, AbstractHomotopy, AbstractStartSystemAlgorithm, CloneableSystem,
    CommonOptions, EarlyStop, EndgameOptions,
    EndgameTracker, ExcessCheckers, GPUUnsupportedSpec, ParameterHomotopy, PathResult, PathRoute,
    RunSettings, SerialExecutor, SolveCache,
    System, SystemEvaluator, TrackSeed, Tracker, TrackerCode, TrackerOptions,
    TrackingPlan, WorkerPool,
    accepted_steps, chart_polynomial_system, checked_excess_residual_tol,
    current_point, endgame_options, executor, gpu_polyhedral_spec, ntasks, nvariables,
    plan_route, rejected_steps, seed, solve, square_up, track!, track_seed, tracker_options,
    update_path_result
import HomotopyContinuationCore:
    algorithm_endgame_options, algorithm_tracker_options,
    early_stop_callback, extract_endgame_tracker, gpu_start_point,
    lower_tracking_plan, npaths, path_worker,
    residual_in_double_double, solve_cache, start_points, track_route!, worker_pool

const LA = LinearAlgebra

include("toric_homotopy.jl")
include("binomial_system.jl")
include("polyhedral.jl")
include("gpu.jl")
include("precompile.jl")

export Polyhedral, mixed_volume

end # module
