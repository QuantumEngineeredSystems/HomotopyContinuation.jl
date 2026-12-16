"""
    StraightLinePrograms

Symbolic [`Expression`](@ref)s and [`@var`](@ref) variables, their canonical form and
calculus, and their lowering to a straight-line program, an
[`InstructionSequence`](@ref). An [`Interpreter`](@ref) runs a program over any number
type; an `Evaluator` runs it as interpreted or generated kernels for values, Jacobians
and Taylor coefficients. It knows nothing of homotopies, tracking or solving.
"""
module StraightLinePrograms

using LinearAlgebra: LinearAlgebra
using Random: Random
using Serialization: Serialization
using DoubleDoubles: ComplexDF64
using EnumX: @enumx
using Moshi.Data: @data, isa_variant, variant_getfield
using Moshi.Derive: @derive
using Moshi.Match: @match
using MultivariatePolynomials: MultivariatePolynomials
import MultivariatePolynomials: coefficients, degree, differentiate, monomials
import FunctionWrappers: FunctionWrapper
using FixedSizeArrays: FixedSizeArrays
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, @RuntimeGeneratedFunction

RuntimeGeneratedFunctions.init(@__MODULE__)

const MP = MultivariatePolynomials

const FSVec{T} = FixedSizeArrays.FixedSizeVectorDefault{T}
const FSMat{T} = FixedSizeArrays.FixedSizeMatrixDefault{T}

@doc """
    FSVec{T}

Vector whose length is fixed at construction, the runtime-sized buffer of every kernel.
A `FixedSizeVectorDefault{T}` from FixedSizeArrays.
""" FSVec

@doc """
    FSMat{T}

Matrix whose size is fixed at construction, the runtime-sized buffer of every kernel.
A `FixedSizeMatrixDefault{T}` from FixedSizeArrays.
""" FSMat

include("sorting.jl")
include("operations.jl")
include("taylor_exprs.jl")
include("taylor.jl")
include("exact_constant.jl")
include("instruction_sequence.jl")

include("sexpr.jl")
include("expression.jl")
include("symbolic_utils.jl")
include("cse.jl")
include("tape_compiler.jl")

include("expression_compiler.jl")
include("polynomial_compiler.jl")
include("interpreter.jl")
include("inplace_interpreter.jl")
include("codegen.jl")
include("polynomial_input.jl")
include("lowering.jl")

export @var, @unique_var, Expression, variables, evaluate, subs, to_number
export expand, num_den, horner, to_dict, is_polynomial
export exponents_coefficients, poly_from_exponents_coefficients
export dense_poly, rand_poly, coeffs_as_dense_poly
export TaylorVector, InstructionSequence, Interpreter, execute!, CompileMode

public FSVec, FSMat, stable_sort!, stable_sortperm, isgreater_than
public insertion_sort!
public is_variable, variable, variable_array, unique_variable, map_subscripts
public as_variables, as_expressions, default_variables
public divide_coefficients, expression_scale, has_real_coefficients
public expression_degrees, weighted_degrees, variable_group_degrees
public support_coefficients, vectors, taylor_op_pow_int, op_inv, op_sqr, in_fast_window
public SystemSpec, EvaluatorKernels, Evaluator, lower, EMPTY_PARAMS
public evaluate!, evaluate_and_jacobian!, taylor!, taylor_pair!, nparameters
public evaluate_once!, evaluate_and_jacobian_once!, compile_mode, instruction_sequences
public constant_param_derivative
public tape_constant
public AbstractTapeBackend, InPlaceInterpreter, execute_jacobian!
public tape_length, tape, reset_tape!, check_tape_backend
public tape_set!, tape_constant!, tape_zero!, tape_apply!

end # module
