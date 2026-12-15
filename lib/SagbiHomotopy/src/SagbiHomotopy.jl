"""
    SagbiHomotopy

SAGBI homotopies for solving horizontally parameterized polynomial systems on
projective and multiprojective varieties admitting toric degenerations.

Construct a [`SagbiSystem`](@ref) from linear coefficient matrices (or linear
equations) and basis polynomials, detect or verify SAGBI weights with
[`detect_sagbi_weight`](@ref) and [`is_sagbi_basis`](@ref), and solve with
`solve(S, Sagbi())`.
"""
module SagbiHomotopy

using EnumX: @enumx
using LinearAlgebra: LinearAlgebra as LA
using PrecompileTools: @compile_workload
using Random: Random

using PolyhedralHomotopy: Polyhedral
using HomotopyContinuationCore: HomotopyContinuationCore,
    Continuation, Result, Singularity, Homotopy,
    TrackerOptions, EndgameOptions, RunSettings, DEFAULT_REAL_TOL,
    AbstractAlgorithm, AbstractResult, AbstractExecutor, SerialExecutor,
    AbstractHomotopy, UniquePoints, add_point!, results, solution,
    random_gamma, seed, nested_run, with_seed,
    expressions, jacobian
using DoubleDoubles: ComplexDF64
using StraightLinePrograms: StraightLinePrograms,
    @var, @unique_var, Expression, evaluate, expand,
    exponents_coefficients, as_variables,
    FSVec, FSMat, TaylorVector, CompileMode,
    SystemSpec, EvaluatorKernels, Evaluator, lower, taylor_pair!
import MultivariatePolynomials: coefficients
import StraightLinePrograms: variables, evaluate!, evaluate_and_jacobian!, taylor!
import HomotopyContinuationCore: System, solve, solutions, nsolutions, return_code,
    nvariables, algorithm_tracker_options, algorithm_endgame_options, clone_homotopy

include("integer_linalg.jl")
include("weights.jl")
include("toric_ideal.jl")
include("sagbi_detection.jl")
include("system.jl")
include("degree.jl")
include("shared_homotopy.jl")
include("homotopy.jl")
include("grassmannian.jl")

export SagbiSystem, Sagbi, SagbiResult, SagbiCode
export SagbiWeightResult, SagbiWeightCode
export basis, nblocks, equations, homotopy_result, base_locus_solutions, weight
export weighted_degree, initial_form, is_monomial_initial, leading_monomial, weight_deformation
export is_sagbi_basis, detect_sagbi_weight
export map_degree, monomial_map_degree
export detect_horizontal_structure, grassmannian_sagbi

public column_hnf, integer_kernel_basis, lattice_index, toric_ideal_generators

include("precompile.jl")

end
