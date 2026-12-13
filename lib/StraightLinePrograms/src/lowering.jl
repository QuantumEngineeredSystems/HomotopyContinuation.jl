# `EvaluatorKernels` are immutable and shared by every worker; each `Evaluator`
# built from them owns its tapes.

"""
    CompileMode.INTERPRETED
    CompileMode.COMPILED
    CompileMode.COMPILED_ALL

Evaluation backend of a [`System`](@ref) or [`Homotopy`](@ref), chosen with the
`compile` keyword. `INTERPRETED`, the default, runs a tape interpreter and
generates no code, so the first evaluation starts at once. `COMPILED` generates
Julia code for the value and the Jacobian and interprets the Taylor
coefficients; `COMPILED_ALL` also generates the Taylor kernels. The compiled
modes pay a compilation pause per system for faster evaluation, which pays off
when one system is solved many times. All modes evaluate the same function.
"""
@enumx CompileMode::Int8 begin
    INTERPRETED
    COMPILED
    COMPILED_ALL
end

"""
    EMPTY_PARAMS

The empty parameter vector, passed to a kernel of a program without parameters.
"""
const EMPTY_PARAMS = FSVec{ComplexF64}(ComplexF64[])

"""
    evaluate!(u, E::Evaluator, x, p) -> nothing

Write the values of the program of `E` at the variables `x` and parameters `p` into `u`.
`x` may hold `ComplexDF64` entries.
"""
function evaluate! end

"""
    evaluate_and_jacobian!(u, U, E::Evaluator, x, p) -> nothing

Write the values of the program of `E` at `x` and `p` into `u` and their Jacobian in
`x` into `U`.
"""
function evaluate_and_jacobian! end

"""
    taylor!(u, Val(K), E::Evaluator, tx, p) -> nothing

Write into `u` the coefficient of `s^K` of the program of `E` along the series `tx`
of the variables, for `K = 1, 2, 3`. `p` is a parameter vector or a
[`TaylorVector`](@ref) of parameter series.
"""
function taylor! end

"""
    taylor_pair!(u_prev, u_curr, Val(K), E::Evaluator, tx, p) -> nothing

Write into `u_prev` and `u_curr` the coefficients of `s^(K - 1)` and `s^K` of the
program of `E` along the series `tx` of the variables, for `K = 2, 3`. `p` is a
parameter vector or a [`TaylorVector`](@ref) of parameter series.
"""
function taylor_pair! end

"""
    nparameters(x) -> Int

The number of parameters of `x`.
"""
function nparameters end

# Every FunctionWrapper signature passes raw `isbitstype` pointers and integer strides so
# crossing the `@cfunction` pointer incurs zero struct boxing or GC-frame copies.
# A generated evaluation kernel returns whether every divisor stayed in the window
# of `windowed_op_inv`; when one did not, the interpreter recomputes the outputs.
const SysEvalFW = FunctionWrapper{
    Bool, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysEvalJacFW = FunctionWrapper{
    Bool, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
        Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysTaylor1FW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylor2FW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysTaylor3FW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysTaylor1ParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Int,
    },
}
const SysTaylor2ParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylor3ParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylorPair2FW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
        Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysTaylorPair3FW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
        Ptr{ComplexF64}, Ptr{ComplexF64},
    },
}
const SysTaylorPair2ParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
        Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylorPair3ParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
        Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylor2AffineParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylor3AffineParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Int, Ptr{ComplexF64}, Int, Ptr{ComplexF64},
    },
}
const SysTaylor1ScalarXParamFW = FunctionWrapper{
    Nothing, Tuple{
        Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, Int,
    },
}

"""
    SystemSpec(exprs, variables, parameters)
    SystemSpec(support::Vector{Matrix{Int32}})

The two straight-line programs of a map, one for its values and one for its values
and Jacobian, with its size and parameter count. Built from expressions in
`variables` and `parameters`, or from the supports of polynomials whose coefficients
are the parameters, one per column of a support. [`lower`](@ref) turns it into kernels.
"""
struct SystemSpec
    eval_sequence::InstructionSequence
    jacobian_sequence::InstructionSequence
    size::Tuple{Int, Int}
    nparameters::Int
end

function SystemSpec(
        exprs::AbstractVector{Expression}, variables::AbstractVector{Expression},
        parameters::AbstractVector{Expression},
    )::SystemSpec
    return SystemSpec(
        build_instruction_sequence_from_expressions(exprs, variables, parameters, false),
        build_instruction_sequence_from_expressions(exprs, variables, parameters, true),
        (length(exprs), length(variables)), length(parameters),
    )
end

# The coefficients of the support monomials are the parameters, one per column.
function SystemSpec(support::Vector{Matrix{Int32}})::SystemSpec
    nvars = isempty(support) ? 0 : size(first(support), 1)
    all(A -> size(A, 1) == nvars, support) || throw(
        ArgumentError("all support matrices must have the same number of rows (variables)"),
    )
    return SystemSpec(
        build_support_instruction_sequence(support, false),
        build_support_instruction_sequence(support, true),
        (length(support), nvars),
        support_parameter_count(support),
    )
end

const TaylorKernels = Tuple{
    SysTaylor1FW, SysTaylor2FW, SysTaylor3FW,
    SysTaylor1ParamFW, SysTaylor2ParamFW, SysTaylor3ParamFW,
    SysTaylorPair2FW, SysTaylorPair3FW,
    SysTaylorPair2ParamFW, SysTaylorPair3ParamFW,
    SysTaylor2AffineParamFW, SysTaylor3AffineParamFW,
    SysTaylor1ScalarXParamFW,
}

"""
    EvaluatorKernels

The kernels [`lower`](@ref) builds from a [`SystemSpec`](@ref): the executable
instructions and, in the compiled modes, the generated code. Immutable and shared by
every [`Evaluator`](@ref) built from it.
"""
mutable struct EvaluatorKernels
    const spec::SystemSpec
    const taylor_sequence::InstructionSequence
    const mode::CompileMode.T
    const eval_runs::Vector{ExecRunT}
    const jacobian_runs::Vector{ExecRunT}
    const evaluate::SysEvalFW
    const jacobian::SysEvalJacFW
    const taylor::TaylorKernels
    const compiled_tape_length::Int
    const eval_has_inv::Bool
    const jac_has_inv::Bool
    const constant_param_derivative::Bool
end

Base.size(kernels::EvaluatorKernels)::Tuple{Int, Int} = kernels.spec.size
nparameters(kernels::EvaluatorKernels)::Int = kernels.spec.nparameters
"""
    constant_param_derivative(x) -> Bool

Whether the first directional parameter derivative of the polynomial program `x`
(`taylor!(u, Val(1), E, x, tp)`) depends only on the first-order parameter perturbations
`tp₁`, and neither on `x` nor on the base parameter values `tp₀`.
"""
constant_param_derivative(kernels::EvaluatorKernels)::Bool =
    kernels.constant_param_derivative
"""
    compile_mode(kernels::EvaluatorKernels) -> CompileMode.T

The backend `kernels` were lowered for.
"""
compile_mode(kernels::EvaluatorKernels)::CompileMode.T = kernels.mode
"""
    instruction_sequences(kernels::EvaluatorKernels) -> (; evaluate, jacobian)

The two programs `kernels` were lowered from. They are shared and must not be mutated.
"""
instruction_sequences(
    kernels::EvaluatorKernels,
)::@NamedTuple{evaluate::InstructionSequence, jacobian::InstructionSequence} =
    (evaluate = kernels.spec.eval_sequence, jacobian = kernels.spec.jacobian_sequence)

@noinline function uncompiled_kernel!(::Vararg{Any})::Nothing
    throw(ArgumentError("this kernel is interpreted and has no compiled form"))
end

"""
    lower(spec::SystemSpec, mode::CompileMode.T) -> EvaluatorKernels

The kernels of `spec` for the backend `mode`. The compiled modes generate code here,
once per program.
"""
function lower(spec::SystemSpec, mode::CompileMode.T)::EvaluatorKernels
    has_params = !iszero(spec.nparameters)
    evaluate, jacobian = mode == CompileMode.INTERPRETED ?
        (SysEvalFW(uncompiled_kernel!), SysEvalJacFW(uncompiled_kernel!)) :
        compiled_evaluation_kernels(spec.eval_sequence, spec.jacobian_sequence)
    taylor, tape_len = mode == CompileMode.COMPILED_ALL ?
        compiled_taylor_kernels(spec.eval_sequence, has_params) :
        (uncompiled_taylor_kernels(), 0)
    taylor_seq = (mode == CompileMode.COMPILED_ALL && !has_params) ?
        spec.eval_sequence : unaliased_taylor_sequence(spec.eval_sequence)
    return EvaluatorKernels(
        spec, taylor_seq, mode,
        compile_exec_runs(spec.eval_sequence.instructions),
        compile_exec_runs(spec.jacobian_sequence.instructions),
        evaluate, jacobian, taylor, tape_len,
        any(inverts, spec.eval_sequence.instructions),
        any(inverts, spec.jacobian_sequence.instructions),
        has_constant_param_derivative(spec.eval_sequence),
    )
end

# A generated kernel captures no tape, so `lower` builds it once and every
# evaluator of the system shares it. Only the kernels reachable for `has_params`
# are generated; unreachable slots hold `uncompiled_kernel!`.
function compiled_taylor_kernels(
        seq_eval::InstructionSequence, has_params::Bool,
    )::Tuple{TaylorKernels, Int}
    if has_params
        _f1p = @RuntimeGeneratedFunction(
            instruction_sequence_to_taylor_1_param_expr(seq_eval),
        )
        e2p, e3p, len_p = instruction_sequence_to_taylor_23_exprs(
            seq_eval, TAYLOR_SLOT_FULL, TAYLOR_SLOT_FULL, false, 3.0,
            (:u_ptr, :tx_ptr, :_txs, :tp_ptr, :_tps, :tape_ptr),
        )
        _f2p = @RuntimeGeneratedFunction(e2p)
        _f3p = @RuntimeGeneratedFunction(e3p)
        ep2p, ep3p, len_pp = instruction_sequence_to_taylor_23_exprs(
            seq_eval, TAYLOR_SLOT_FULL, TAYLOR_SLOT_FULL, true, 5.0,
            (:u_prev_ptr, :u_curr_ptr, :tx_ptr, :_txs, :tp_ptr, :_tps, :tape_ptr),
        )
        _fp2p = @RuntimeGeneratedFunction(ep2p)
        _fp3p = @RuntimeGeneratedFunction(ep3p)
        e2ap, e3ap, len_ap = instruction_sequence_to_taylor_23_exprs(
            seq_eval, TAYLOR_SLOT_FULL, TAYLOR_SLOT_AFFINE, false, 2.0,
            (:u_ptr, :tx_ptr, :_txs, :tp_ptr, :_tps, :tape_ptr),
        )
        _f2ap = @RuntimeGeneratedFunction(e2ap)
        _f3ap = @RuntimeGeneratedFunction(e3ap)
        _f1sxp = @RuntimeGeneratedFunction(
            instruction_sequence_to_taylor_scalar_x_param_expr(seq_eval, Val(1)),
        )
        return (
            (
                SysTaylor1FW(uncompiled_kernel!),
                SysTaylor2FW(uncompiled_kernel!),
                SysTaylor3FW(uncompiled_kernel!),
                SysTaylor1ParamFW(_f1p),
                SysTaylor2ParamFW(_f2p),
                SysTaylor3ParamFW(_f3p),
                SysTaylorPair2FW(uncompiled_kernel!),
                SysTaylorPair3FW(uncompiled_kernel!),
                SysTaylorPair2ParamFW(_fp2p),
                SysTaylorPair3ParamFW(_fp3p),
                SysTaylor2AffineParamFW(_f2ap),
                SysTaylor3AffineParamFW(_f3ap),
                SysTaylor1ScalarXParamFW(_f1sxp),
            ),
            max(len_p, len_pp, len_ap),
        )
    else
        _f1 = @RuntimeGeneratedFunction(instruction_sequence_to_taylor_1_expr(seq_eval))
        e2, e3, len_np = instruction_sequence_to_taylor_23_exprs(
            seq_eval, TAYLOR_SLOT_FULL, TAYLOR_SLOT_SCALAR, false, 1.0,
            (:u_ptr, :tx_ptr, :_txs, :p_ptr, :tape_ptr),
        )
        _f2 = @RuntimeGeneratedFunction(e2)
        _f3 = @RuntimeGeneratedFunction(e3)
        ep2, ep3, len_npp = instruction_sequence_to_taylor_23_exprs(
            seq_eval, TAYLOR_SLOT_FULL, TAYLOR_SLOT_SCALAR, true, 4.0,
            (:u_prev_ptr, :u_curr_ptr, :tx_ptr, :_txs, :p_ptr, :tape_ptr),
        )
        _fp2 = @RuntimeGeneratedFunction(ep2)
        _fp3 = @RuntimeGeneratedFunction(ep3)
        return (
            (
                SysTaylor1FW(_f1),
                SysTaylor2FW(_f2),
                SysTaylor3FW(_f3),
                SysTaylor1ParamFW(uncompiled_kernel!),
                SysTaylor2ParamFW(uncompiled_kernel!),
                SysTaylor3ParamFW(uncompiled_kernel!),
                SysTaylorPair2FW(_fp2),
                SysTaylorPair3FW(_fp3),
                SysTaylorPair2ParamFW(uncompiled_kernel!),
                SysTaylorPair3ParamFW(uncompiled_kernel!),
                SysTaylor2AffineParamFW(uncompiled_kernel!),
                SysTaylor3AffineParamFW(uncompiled_kernel!),
                SysTaylor1ScalarXParamFW(uncompiled_kernel!),
            ),
            max(len_np, len_npp),
        )
    end
end

function compiled_evaluation_kernels(
        seq_eval::InstructionSequence, seq_jac::InstructionSequence,
    )
    eval_fn = @RuntimeGeneratedFunction(instruction_sequence_to_eval_expr(seq_eval))
    jac_fn = @RuntimeGeneratedFunction(instruction_sequence_to_jac_expr(seq_jac))
    return (SysEvalFW(eval_fn), SysEvalJacFW(jac_fn))
end

uncompiled_taylor_kernels()::TaylorKernels = (
    SysTaylor1FW(uncompiled_kernel!), SysTaylor2FW(uncompiled_kernel!),
    SysTaylor3FW(uncompiled_kernel!), SysTaylor1ParamFW(uncompiled_kernel!),
    SysTaylor2ParamFW(uncompiled_kernel!), SysTaylor3ParamFW(uncompiled_kernel!),
    SysTaylorPair2FW(uncompiled_kernel!), SysTaylorPair3FW(uncompiled_kernel!),
    SysTaylorPair2ParamFW(uncompiled_kernel!), SysTaylorPair3ParamFW(uncompiled_kernel!),
    SysTaylor2AffineParamFW(uncompiled_kernel!),
    SysTaylor3AffineParamFW(uncompiled_kernel!),
    SysTaylor1ScalarXParamFW(uncompiled_kernel!),
)

@noinline function execute_eval_fw!(
        u::AbstractVector, interp::Interpreter, x::AbstractVector, p::AbstractVector,
    )::Nothing
    if isempty(interp.sequence.parameters_range)
        load_inputs!(interp, x)
    else
        load_inputs!(interp, x, p)
    end
    execute_eval!(u, interp)
    return nothing
end

@noinline function execute_jac_fw!(
        u::AbstractVector, U::AbstractMatrix, interp::Interpreter,
        x::AbstractVector, p::AbstractVector,
    )::Nothing
    if isempty(interp.sequence.parameters_range)
        load_inputs!(interp, x)
    else
        load_inputs!(interp, x, p)
    end
    execute_jac!(u, U, interp)
    return nothing
end

"""
    evaluate_once!(u, kernels::EvaluatorKernels, x, p) -> nothing

[`evaluate!`](@ref) without an [`Evaluator`](@ref): builds the one tape it needs,
for a single evaluation.
"""
@noinline throw_slp_dim_mismatch() =
    throw(DimensionMismatch("buffer dimensions do not match program dimensions"))

@inline function check_eval_dims(
        u::AbstractVector, spec::SystemSpec, x::AbstractVector, p::AbstractVector,
    )::Nothing
    m, n = spec.size
    (length(u) >= m && length(x) >= n && length(p) >= spec.nparameters) ||
        throw_slp_dim_mismatch()
    return nothing
end

@inline function check_jac_dims(
        u::AbstractVector, U::AbstractMatrix, spec::SystemSpec,
        x::AbstractVector, p::AbstractVector,
    )::Nothing
    m, n = spec.size
    (
        length(u) >= m && size(U, 1) >= m && size(U, 2) >= n &&
            length(x) >= n && length(p) >= spec.nparameters
    ) || throw_slp_dim_mismatch()
    return nothing
end

@inline function check_taylor_dims(
        u::FSVec{ComplexF64}, spec::SystemSpec, x_len::Int, p_len::Int,
    )::Nothing
    m, n = spec.size
    (length(u) >= m && x_len >= n && p_len >= spec.nparameters) ||
        throw_slp_dim_mismatch()
    return nothing
end

@inline function check_taylor_pair_dims(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
        spec::SystemSpec, x_len::Int, p_len::Int,
    )::Nothing
    m, n = spec.size
    (
        length(u_prev) >= m && length(u_curr) >= m &&
            x_len >= n && p_len >= spec.nparameters
    ) || throw_slp_dim_mismatch()
    return nothing
end

function evaluate_once!(
        u::FSVec{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_eval_dims(u, kernels.spec, x, p)
    if kernels.mode == CompileMode.INTERPRETED
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.eval_sequence, kernels.eval_runs,
        )
        execute_eval_fw!(u, interp, x, p)
    elseif !(GC.@preserve u x p kernels.evaluate(pointer(u.mem), pointer(x.mem), pointer(p.mem)))
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.eval_sequence, kernels.eval_runs,
        )
        execute_eval_fw!(u, interp, x, p)
    end
    return nothing
end

"""
    evaluate_and_jacobian_once!(u, U, kernels::EvaluatorKernels, x, p) -> nothing

[`evaluate_and_jacobian!`](@ref) without an [`Evaluator`](@ref): builds the one tape
it needs, for a single evaluation.
"""
function evaluate_and_jacobian_once!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_jac_dims(u, U, kernels.spec, x, p)
    if kernels.mode == CompileMode.INTERPRETED
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.jacobian_sequence,
            kernels.jacobian_runs,
        )
        execute_jac_fw!(u, U, interp, x, p)
    elseif !(
            GC.@preserve u U x p kernels.jacobian(
                pointer(u.mem), pointer(U.mem), size(U, 1), pointer(x.mem), pointer(p.mem),
            )
        )
        interp = Interpreter(
            Vector{ComplexF64}, kernels.spec.jacobian_sequence,
            kernels.jacobian_runs,
        )
        execute_jac_fw!(u, U, interp, x, p)
    end
    return nothing
end

mutable struct IncrementalTaylorInterpreter
    const interpreter::Interpreter{Vector{TruncatedTaylorSeries{4, ComplexF64}}}
    order::Int
    affine_params::Bool
end

"""
    Evaluator(kernels::EvaluatorKernels)

The mutable evaluation state of a lowered program: one tape per number type, owned
by one task. Runs the generated kernels of `kernels` where its mode compiled them and
the interpreter otherwise, also when a compiled kernel leaves the window of its
divisors.
"""
mutable struct Evaluator
    const kernels::EvaluatorKernels
    const interp_f64::Interpreter{Vector{ComplexF64}}
    const interp_jac::Interpreter{Vector{ComplexF64}}
    const interp_df64::Interpreter{Vector{ComplexDF64}}
    const interp_taylor::IncrementalTaylorInterpreter
    const compiled_tape::Memory{ComplexF64}
    const has_params::Bool
end

function Evaluator(kernels::EvaluatorKernels)::Evaluator
    spec = kernels.spec
    seq = spec.eval_sequence
    runs = kernels.eval_runs
    has_params = !iszero(spec.nparameters)
    need_f64 = kernels.mode == CompileMode.INTERPRETED || kernels.eval_has_inv
    need_jac = kernels.mode == CompileMode.INTERPRETED || kernels.jac_has_inv
    need_taylor = kernels.mode != CompileMode.COMPILED_ALL || has_params
    interp_f64 = need_f64 ?
        Interpreter(Vector{ComplexF64}, seq, runs) :
        Interpreter{Vector{ComplexF64}}(seq, runs, ComplexF64[])
    interp_jac = need_jac ?
        Interpreter(Vector{ComplexF64}, spec.jacobian_sequence, kernels.jacobian_runs) :
        Interpreter{Vector{ComplexF64}}(
            spec.jacobian_sequence, kernels.jacobian_runs, ComplexF64[],
        )
    taylor_interp = need_taylor ?
        Interpreter(
            Vector{TruncatedTaylorSeries{4, ComplexF64}}, kernels.taylor_sequence, runs,
        ) :
        Interpreter{Vector{TruncatedTaylorSeries{4, ComplexF64}}}(
            kernels.taylor_sequence, runs, TruncatedTaylorSeries{4, ComplexF64}[],
        )
    tlen = kernels.mode == CompileMode.COMPILED_ALL ? kernels.compiled_tape_length : 0
    compiled_tape = Memory{ComplexF64}(undef, tlen)
    if tlen > 0
        @inbounds compiled_tape[1] = ComplexF64(NaN, NaN)
    end
    return Evaluator(
        kernels,
        interp_f64,
        interp_jac,
        Interpreter(Vector{ComplexDF64}, seq, runs),
        IncrementalTaylorInterpreter(taylor_interp, -1, false),
        compiled_tape,
        has_params,
    )
end

Base.size(E::Evaluator)::Tuple{Int, Int} = size(E.kernels)
nparameters(E::Evaluator)::Int = nparameters(E.kernels)
constant_param_derivative(E::Evaluator)::Bool = constant_param_derivative(E.kernels)
EvaluatorKernels(E::Evaluator)::EvaluatorKernels = E.kernels

@inline tape_pointer(tape::Memory{ComplexF64})::Ptr{ComplexF64} =
    isempty(tape) ? Ptr{ComplexF64}(C_NULL) : pointer(tape)

@noinline function eval_compiled!(
        u::FSVec{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Bool
    check_eval_dims(u, kernels.spec, x, p)
    return GC.@preserve u x p kernels.evaluate(
        pointer(u.mem), pointer(x.mem), pointer(p.mem),
    )
end

@noinline function eval_jac_compiled!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Bool
    check_jac_dims(u, U, kernels.spec, x, p)
    return GC.@preserve u U x p kernels.jacobian(
        pointer(u.mem), pointer(U.mem), size(U, 1), pointer(x.mem), pointer(p.mem),
    )
end

@noinline function execute_eval_evaluator!(
        u::FSVec{ComplexF64}, E::Evaluator, x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_eval_dims(u, E.kernels.spec, x, p)
    execute_eval_fw!(u, E.interp_f64, x, p)
    return nothing
end

@noinline function execute_eval_df64_evaluator!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, E::Evaluator,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_eval_dims(u, E.kernels.spec, x, p)
    execute_eval_fw!(u, E.interp_df64, x, p)
    return nothing
end

@noinline function execute_jac_evaluator!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, E::Evaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_jac_dims(u, U, E.kernels.spec, x, p)
    execute_jac_fw!(u, U, E.interp_jac, x, p)
    return nothing
end

@noinline function execute_taylor_evaluator!(
        u::FSVec{ComplexF64}, v::Val{1}, E::Evaluator,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64}, is_aff::Bool,
    )::Nothing
    check_taylor_dims(u, E.kernels.spec, length(x), length(tp))
    inc = E.interp_taylor
    inc.order = execute_taylor!(
        u, v, inc.interpreter, inc.order, inc.affine_params, x, tp,
    )
    inc.affine_params = is_aff
    return nothing
end

@noinline function execute_taylor_evaluator!(
        u::FSVec{ComplexF64}, v::Val{K}, E::Evaluator,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
        is_aff::Bool,
    )::Nothing where {K, N}
    check_taylor_dims(u, E.kernels.spec, length(tx), length(p))
    inc = E.interp_taylor
    inc.order = execute_taylor!(
        u, v, inc.interpreter, inc.order, inc.affine_params, tx, p,
    )
    inc.affine_params = is_aff
    return nothing
end

@noinline function execute_taylor_pair_evaluator!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K}, E::Evaluator,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Nothing where {K, N}
    check_taylor_pair_dims(u_prev, u_curr, E.kernels.spec, length(tx), length(p))
    inc = E.interp_taylor
    inc.order = execute_taylor_pair!(
        u_prev, u_curr, v, inc.interpreter, inc.order, inc.affine_params, tx, p,
    )
    inc.affine_params = false
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexF64}, E::Evaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    (E.kernels.mode != CompileMode.INTERPRETED && eval_compiled!(u, E.kernels, x, p)) ||
        execute_eval_evaluator!(u, E, x, p)
    return nothing
end

@inline function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, E::Evaluator,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    execute_eval_df64_evaluator!(u, E, x, p)
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, E::Evaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    (E.kernels.mode != CompileMode.INTERPRETED && eval_jac_compiled!(u, U, E.kernels, x, p)) ||
        execute_jac_evaluator!(u, U, E, x, p)
    return nothing
end

@noinline function taylor_compiled!(
        u::FSVec{ComplexF64}, ::Val{1}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    check_taylor_dims(u, kernels.spec, length(x), length(tp))
    GC.@preserve u x tp kernels.taylor[13](
        pointer(u.mem), pointer(x.mem), pointer(tp.data.mem), size(tp.data, 1),
    )
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, E::Evaluator,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    if !E.has_params
        check_taylor_dims(u, E.kernels.spec, length(x), 0)
        fill!(u, zero(ComplexF64))
    elseif E.kernels.mode == CompileMode.COMPILED_ALL
        taylor_compiled!(u, v, E.kernels, x, tp)
    else
        execute_taylor_evaluator!(u, v, E, x, tp, true)
    end
    return nothing
end

@noinline function taylor_compiled!(
        u::FSVec{ComplexF64}, ::Val{1}, kernels::EvaluatorKernels,
        tx::TaylorVector{2, ComplexF64}, p::FSVec{ComplexF64},
        ::Memory{ComplexF64},
    )::Nothing
    check_taylor_dims(u, kernels.spec, length(tx), length(p))
    GC.@preserve u tx p kernels.taylor[1](
        pointer(u.mem), pointer(tx.data.mem), size(tx.data, 1), pointer(p.mem),
    )
    return nothing
end

@noinline function taylor_compiled!(
        u::FSVec{ComplexF64}, ::Val{1}, kernels::EvaluatorKernels,
        tx::TaylorVector{2, ComplexF64}, tp::TaylorVector{2, ComplexF64},
        ::Memory{ComplexF64},
    )::Nothing
    check_taylor_dims(u, kernels.spec, length(tx), length(tp))
    GC.@preserve u tx tp kernels.taylor[4](
        pointer(u.mem), pointer(tx.data.mem), size(tx.data, 1),
        pointer(tp.data.mem), size(tp.data, 1),
    )
    return nothing
end

for (K, N, idx, pidx) in ((2, 3, 2, 5), (3, 4, 3, 6))
    @eval begin
        @noinline function taylor_compiled!(
                u::FSVec{ComplexF64}, ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
                tape::Memory{ComplexF64},
            )::Nothing
            check_taylor_dims(u, kernels.spec, length(tx), length(p))
            GC.@preserve u tx p tape kernels.taylor[$idx](
                pointer(u.mem), pointer(tx.data.mem), size(tx.data, 1),
                pointer(p.mem), tape_pointer(tape),
            )
            return nothing
        end

        @noinline function taylor_compiled!(
                u::FSVec{ComplexF64}, ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
                tape::Memory{ComplexF64},
            )::Nothing
            check_taylor_dims(u, kernels.spec, length(tx), length(tp))
            GC.@preserve u tx tp tape kernels.taylor[$pidx](
                pointer(u.mem), pointer(tx.data.mem), size(tx.data, 1),
                pointer(tp.data.mem), size(tp.data, 1), tape_pointer(tape),
            )
            return nothing
        end
    end
end

for (K, N) in ((1, 2), (2, 3), (3, 4))
    is_aff = N == 2
    @eval begin
        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            if E.kernels.mode == CompileMode.COMPILED_ALL && !E.has_params
                taylor_compiled!(u, v, E.kernels, tx, p, E.compiled_tape)
            else
                execute_taylor_evaluator!(u, v, E, tx, p, false)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            if E.kernels.mode == CompileMode.COMPILED_ALL
                if E.has_params
                    taylor_compiled!(u, v, E.kernels, tx, tp, E.compiled_tape)
                else
                    taylor_compiled!(u, v, E.kernels, tx, EMPTY_PARAMS, E.compiled_tape)
                end
            elseif E.has_params
                execute_taylor_evaluator!(u, v, E, tx, tp, $is_aff)
            else
                execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
            end
            return nothing
        end
    end
end

for (K, N, apidx) in ((2, 3, 11), (3, 4, 12))
    @eval begin
        @noinline function taylor_compiled!(
                u::FSVec{ComplexF64}, ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{2, ComplexF64},
                tape::Memory{ComplexF64},
            )::Nothing
            check_taylor_dims(u, kernels.spec, length(tx), length(tp))
            GC.@preserve u tx tp tape kernels.taylor[$apidx](
                pointer(u.mem), pointer(tx.data.mem), size(tx.data, 1),
                pointer(tp.data.mem), size(tp.data, 1), tape_pointer(tape),
            )
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{2, ComplexF64},
            )::Nothing
            if E.kernels.mode == CompileMode.COMPILED_ALL
                if E.has_params
                    taylor_compiled!(u, v, E.kernels, tx, tp, E.compiled_tape)
                else
                    taylor_compiled!(u, v, E.kernels, tx, EMPTY_PARAMS, E.compiled_tape)
                end
            elseif E.has_params
                execute_taylor_evaluator!(u, v, E, tx, tp, true)
            else
                execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
            end
            return nothing
        end
    end
end

for (K, N, idx, pidx) in ((2, 3, 7, 9), (3, 4, 8, 10))
    @eval begin
        @noinline function taylor_compiled!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
                ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
                tape::Memory{ComplexF64},
            )::Nothing
            check_taylor_pair_dims(u_prev, u_curr, kernels.spec, length(tx), length(p))
            GC.@preserve u_prev u_curr tx p tape kernels.taylor[$idx](
                pointer(u_prev.mem), pointer(u_curr.mem),
                pointer(tx.data.mem), size(tx.data, 1),
                pointer(p.mem), tape_pointer(tape),
            )
            return nothing
        end

        @noinline function taylor_compiled!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
                ::Val{$K}, kernels::EvaluatorKernels,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
                tape::Memory{ComplexF64},
            )::Nothing
            check_taylor_pair_dims(u_prev, u_curr, kernels.spec, length(tx), length(tp))
            GC.@preserve u_prev u_curr tx tp tape kernels.taylor[$pidx](
                pointer(u_prev.mem), pointer(u_curr.mem),
                pointer(tx.data.mem), size(tx.data, 1),
                pointer(tp.data.mem), size(tp.data, 1), tape_pointer(tape),
            )
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
                v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            if E.kernels.mode == CompileMode.COMPILED_ALL && !E.has_params
                taylor_compiled!(u_prev, u_curr, v, E.kernels, tx, p, E.compiled_tape)
            else
                execute_taylor_pair_evaluator!(u_prev, u_curr, v, E, tx, p)
            end
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
                v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            if E.kernels.mode == CompileMode.COMPILED_ALL
                if E.has_params
                    taylor_compiled!(u_prev, u_curr, v, E.kernels, tx, tp, E.compiled_tape)
                else
                    taylor_compiled!(
                        u_prev, u_curr, v, E.kernels, tx, EMPTY_PARAMS, E.compiled_tape,
                    )
                end
            elseif E.has_params
                execute_taylor_pair_evaluator!(u_prev, u_curr, v, E, tx, tp)
            else
                execute_taylor_pair_evaluator!(u_prev, u_curr, v, E, tx, EMPTY_PARAMS)
            end
            return nothing
        end
    end
end

# Shared kernels hold generated code, so only the spec and the mode ship and the
# far side lowers them again.
function Serialization.serialize(
        s::Serialization.AbstractSerializer, kernels::EvaluatorKernels,
    )
    Serialization.serialize_type(s, EvaluatorKernels)
    Serialization.serialize(s, kernels.spec)
    Serialization.serialize(s, kernels.mode)
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{EvaluatorKernels},
    )::EvaluatorKernels
    spec = Serialization.deserialize(s)::SystemSpec
    mode = Serialization.deserialize(s)::CompileMode.T
    return lower(spec, mode)
end
