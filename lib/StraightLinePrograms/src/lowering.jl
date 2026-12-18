# `EvaluatorKernels` are immutable and shared by every worker; each `Evaluator`
# built from them owns its tapes.

"""
    CompileMode.INTERPRETED
    CompileMode.COMPILED
    CompileMode.COMPILED_ALL

Evaluation backend selected when lowering a [`SystemSpec`](@ref) with [`lower`](@ref).
`INTERPRETED`, the default, runs a tape interpreter and generates no code, so the first
evaluation starts at once. `COMPILED` generates Julia code for the value and the Jacobian
and interprets the Taylor coefficients; `COMPILED_ALL` also generates the Taylor kernels.
The compiled modes pay a compilation pause per program for faster evaluation, which pays
off when one program is evaluated many times. All modes evaluate the same function.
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
    from_support::Bool
end

function SystemSpec(
        exprs::AbstractVector{Expression}, variables::AbstractVector{Expression},
        parameters::AbstractVector{Expression},
    )::SystemSpec
    return SystemSpec(
        build_instruction_sequence_from_expressions(exprs, variables, parameters, false),
        build_instruction_sequence_from_expressions(exprs, variables, parameters, true),
        (length(exprs), length(variables)), length(parameters), false,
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
        true,
    )
end

const TaylorKernels = Tuple{
    SysTaylor1FW, SysTaylor2FW, SysTaylor3FW,
    SysTaylor2ParamFW, SysTaylor3ParamFW,
    SysTaylorPair2FW, SysTaylorPair3FW,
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
    const eval_compiled::Bool
    const jac_compiled::Bool
    const taylor_compiled::Bool
    const eval_has_inv::Bool
    const jac_has_inv::Bool
    const constant_param_derivative::Bool
    const has_affine_param_taylor::Bool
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
    want_eval = mode != CompileMode.INTERPRETED
    eval_compiled = want_eval && Codegen.within_codegen_limit(spec.eval_sequence, false)
    jac_compiled = want_eval && Codegen.within_codegen_limit(spec.jacobian_sequence, true)
    taylor_compiled = mode == CompileMode.COMPILED_ALL &&
        Codegen.within_codegen_limit(spec.eval_sequence, false)
    has_affine_param_taylor = taylor_compiled && has_params && !spec.from_support
    evaluate, jacobian = compiled_evaluation_kernels(
        spec.eval_sequence, spec.jacobian_sequence, eval_compiled, jac_compiled,
    )
    taylor, tape_len = taylor_compiled ?
        compiled_taylor_kernels(spec.eval_sequence, has_params, spec.from_support) :
        (uncompiled_taylor_kernels(), 0)
    taylor_seq = unaliased_taylor_sequence(spec.eval_sequence)
    return EvaluatorKernels(
        spec, taylor_seq, mode,
        compile_exec_runs(spec.eval_sequence.instructions),
        compile_exec_runs(spec.jacobian_sequence.instructions),
        evaluate, jacobian, taylor, tape_len,
        eval_compiled, jac_compiled, taylor_compiled,
        any(Codegen.inverts, spec.eval_sequence.instructions),
        any(Codegen.inverts, spec.jacobian_sequence.instructions),
        Codegen.has_constant_param_derivative(spec.eval_sequence),
        has_affine_param_taylor,
    )
end

# A generated kernel captures no tape, so `lower` builds it once and every
# evaluator of the system shares it. Only the kernels reachable for `has_params`
# and `from_support` are generated; unreachable slots hold `uncompiled_kernel!`.
function compiled_taylor_kernels(
        seq_eval::InstructionSequence, has_params::Bool, from_support::Bool = false,
    )::Tuple{TaylorKernels, Int}
    if has_params
        e2p, e3p, len_p = Codegen.instruction_sequence_to_taylor_23_exprs(
            seq_eval, Codegen.TAYLOR_SLOT_FULL, Codegen.TAYLOR_SLOT_FULL, false, 3.0,
            (:u_ptr, :tx_ptr, :_txs, :tp_ptr, :_tps, :tape_ptr),
        )
        _f2p = @RuntimeGeneratedFunction(e2p)
        _f3p = @RuntimeGeneratedFunction(e3p)
        if from_support
            f2ap_fw = SysTaylor2AffineParamFW(uncompiled_kernel!)
            f3ap_fw = SysTaylor3AffineParamFW(uncompiled_kernel!)
            len_ap = 0
        else
            e2ap, e3ap, len_ap = Codegen.instruction_sequence_to_taylor_23_exprs(
                seq_eval, Codegen.TAYLOR_SLOT_FULL, Codegen.TAYLOR_SLOT_AFFINE, false, 2.0,
                (:u_ptr, :tx_ptr, :_txs, :tp_ptr, :_tps, :tape_ptr),
            )
            _f2ap = @RuntimeGeneratedFunction(e2ap)
            _f3ap = @RuntimeGeneratedFunction(e3ap)
            f2ap_fw = SysTaylor2AffineParamFW(_f2ap)
            f3ap_fw = SysTaylor3AffineParamFW(_f3ap)
        end
        _f1sxp = @RuntimeGeneratedFunction(
            Codegen.instruction_sequence_to_taylor_scalar_x_param_expr(seq_eval, Val(1)),
        )
        return (
            (
                SysTaylor1FW(uncompiled_kernel!),
                SysTaylor2FW(uncompiled_kernel!),
                SysTaylor3FW(uncompiled_kernel!),
                SysTaylor2ParamFW(_f2p),
                SysTaylor3ParamFW(_f3p),
                SysTaylorPair2FW(uncompiled_kernel!),
                SysTaylorPair3FW(uncompiled_kernel!),
                f2ap_fw,
                f3ap_fw,
                SysTaylor1ScalarXParamFW(_f1sxp),
            ),
            max(len_p, len_ap),
        )
    else
        _f1 = @RuntimeGeneratedFunction(Codegen.instruction_sequence_to_taylor_1_expr(seq_eval))
        e2, e3, len_np = Codegen.instruction_sequence_to_taylor_23_exprs(
            seq_eval, Codegen.TAYLOR_SLOT_FULL, Codegen.TAYLOR_SLOT_SCALAR, false, 1.0,
            (:u_ptr, :tx_ptr, :_txs, :p_ptr, :tape_ptr),
        )
        _f2 = @RuntimeGeneratedFunction(e2)
        _f3 = @RuntimeGeneratedFunction(e3)
        ep2, ep3, len_npp = Codegen.instruction_sequence_to_taylor_23_exprs(
            seq_eval, Codegen.TAYLOR_SLOT_FULL, Codegen.TAYLOR_SLOT_SCALAR, true, 4.0,
            (:u_prev_ptr, :u_curr_ptr, :tx_ptr, :_txs, :p_ptr, :tape_ptr),
        )
        _fp2 = @RuntimeGeneratedFunction(ep2)
        _fp3 = @RuntimeGeneratedFunction(ep3)
        return (
            (
                SysTaylor1FW(_f1),
                SysTaylor2FW(_f2),
                SysTaylor3FW(_f3),
                SysTaylor2ParamFW(uncompiled_kernel!),
                SysTaylor3ParamFW(uncompiled_kernel!),
                SysTaylorPair2FW(_fp2),
                SysTaylorPair3FW(_fp3),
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
        eval_compiled::Bool, jac_compiled::Bool,
    )
    eval_fw = if eval_compiled
        eval_fn = @RuntimeGeneratedFunction(Codegen.instruction_sequence_to_eval_expr(seq_eval))
        SysEvalFW(eval_fn)
    else
        SysEvalFW(uncompiled_kernel!)
    end
    jac_fw = if jac_compiled
        jac_fn = @RuntimeGeneratedFunction(Codegen.instruction_sequence_to_jac_expr(seq_jac))
        SysEvalJacFW(jac_fn)
    else
        SysEvalJacFW(uncompiled_kernel!)
    end
    return (eval_fw, jac_fw)
end

uncompiled_taylor_kernels()::TaylorKernels = (
    SysTaylor1FW(uncompiled_kernel!), SysTaylor2FW(uncompiled_kernel!),
    SysTaylor3FW(uncompiled_kernel!), SysTaylor2ParamFW(uncompiled_kernel!),
    SysTaylor3ParamFW(uncompiled_kernel!), SysTaylorPair2FW(uncompiled_kernel!),
    SysTaylorPair3FW(uncompiled_kernel!), SysTaylor2AffineParamFW(uncompiled_kernel!),
    SysTaylor3AffineParamFW(uncompiled_kernel!), SysTaylor1ScalarXParamFW(uncompiled_kernel!),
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
        u::FSVec{T}, spec::SystemSpec, x_len::Int, p_len::Int,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    m, n = spec.size
    (length(u) >= m && x_len >= n && p_len >= spec.nparameters) ||
        throw_slp_dim_mismatch()
    return nothing
end

@inline function check_taylor_pair_dims(
        u_prev::FSVec{T}, u_curr::FSVec{T},
        spec::SystemSpec, x_len::Int, p_len::Int,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    m, n = spec.size
    (
        length(u_prev) >= m && length(u_curr) >= m &&
            x_len >= n && p_len >= spec.nparameters
    ) || throw_slp_dim_mismatch()
    return nothing
end

"""
    evaluate_once!(u, kernels::EvaluatorKernels, x, p) -> nothing

[`evaluate!`](@ref) without an [`Evaluator`](@ref): builds the one tape it needs,
for a single evaluation.
"""
function evaluate_once!(
        u::FSVec{ComplexF64}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    check_eval_dims(u, kernels.spec, x, p)
    if !kernels.eval_compiled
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
    if !kernels.jac_compiled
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

mutable struct IncrementalTaylorInterpreter{T}
    const interpreter::Interpreter{Vector{TruncatedTaylorSeries{4, T}}}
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
    const interp_jac_df64::Interpreter{Vector{ComplexDF64}}
    const interp_taylor::IncrementalTaylorInterpreter{ComplexF64}
    const interp_taylor_df64::IncrementalTaylorInterpreter{ComplexDF64}
    const compiled_tape::Memory{ComplexF64}
    const has_params::Bool
end

function Evaluator(kernels::EvaluatorKernels)::Evaluator
    spec = kernels.spec
    seq = spec.eval_sequence
    runs = kernels.eval_runs
    has_params = !iszero(spec.nparameters)
    need_f64 = !kernels.eval_compiled || kernels.eval_has_inv
    need_jac = !kernels.jac_compiled || kernels.jac_has_inv
    need_taylor = !kernels.taylor_compiled || has_params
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
    taylor_interp_df64 = Interpreter(
        Vector{TruncatedTaylorSeries{4, ComplexDF64}}, kernels.taylor_sequence, runs,
    )
    tlen = kernels.taylor_compiled ? kernels.compiled_tape_length : 0
    compiled_tape = Memory{ComplexF64}(undef, tlen)
    if tlen > 0
        @inbounds compiled_tape[1] = ComplexF64(NaN, NaN)
    end
    return Evaluator(
        kernels,
        interp_f64,
        interp_jac,
        Interpreter(Vector{ComplexDF64}, seq, runs),
        Interpreter(Vector{ComplexDF64}, spec.jacobian_sequence, kernels.jacobian_runs),
        IncrementalTaylorInterpreter(taylor_interp, -1, false),
        IncrementalTaylorInterpreter(taylor_interp_df64, -1, false),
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
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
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

@noinline function execute_jac_df64_evaluator!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
        U::Union{FSMat{ComplexF64}, FSMat{ComplexDF64}}, E::Evaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    check_jac_dims(u, U, E.kernels.spec, x, p)
    execute_jac_fw!(u, U, E.interp_jac_df64, x, p)
    return nothing
end

@inline taylor_interpreter(E::Evaluator, ::Type{ComplexF64}) = E.interp_taylor
@inline taylor_interpreter(E::Evaluator, ::Type{ComplexDF64}) = E.interp_taylor_df64

@noinline function execute_taylor_evaluator!(
        u::FSVec{T}, v::Val{1}, E::Evaluator,
        x::FSVec{T}, tp::TaylorVector{2, P}, is_aff::Bool,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    check_taylor_dims(u, E.kernels.spec, length(x), length(tp))
    inc = taylor_interpreter(E, T)
    inc.order = execute_taylor!(
        u, v, inc.interpreter, inc.order, inc.affine_params, x, tp,
    )
    inc.affine_params = is_aff
    return nothing
end

@noinline function execute_taylor_evaluator!(
        u::FSVec{T}, v::Val{K}, E::Evaluator,
        tx::TaylorVector{N, T},
        p::Union{FSVec{P}, TaylorVector{<:Any, P}},
        is_aff::Bool,
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    check_taylor_dims(u, E.kernels.spec, length(tx), length(p))
    inc = taylor_interpreter(E, T)
    inc.order = execute_taylor!(
        u, v, inc.interpreter, inc.order, inc.affine_params, tx, p,
    )
    inc.affine_params = is_aff
    return nothing
end

@noinline function execute_taylor_pair_evaluator!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, v::Val{K}, E::Evaluator,
        tx::TaylorVector{N, T},
        p::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    check_taylor_pair_dims(u_prev, u_curr, E.kernels.spec, length(tx), length(p))
    inc = taylor_interpreter(E, T)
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
    (E.kernels.eval_compiled && eval_compiled!(u, E.kernels, x, p)) ||
        execute_eval_evaluator!(u, E, x, p)
    return nothing
end

@inline function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, E::Evaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    execute_eval_df64_evaluator!(u, E, x, p)
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, E::Evaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    (E.kernels.jac_compiled && eval_jac_compiled!(u, U, E.kernels, x, p)) ||
        execute_jac_evaluator!(u, U, E, x, p)
    return nothing
end

# Double-double Jacobians and Taylor series are always interpreted so compiled modes pay
# no double-double code-generation cost.
@inline function evaluate_and_jacobian!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
        U::Union{FSMat{ComplexF64}, FSMat{ComplexDF64}}, E::Evaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    execute_jac_df64_evaluator!(u, U, E, x, p)
    return nothing
end

@noinline function taylor_compiled!(
        u::FSVec{ComplexF64}, ::Val{1}, kernels::EvaluatorKernels,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    check_taylor_dims(u, kernels.spec, length(x), length(tp))
    GC.@preserve u x tp kernels.taylor[10](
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
    elseif E.kernels.taylor_compiled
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

for (K, N, idx, pidx) in ((2, 3, 2, 4), (3, 4, 3, 5))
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

@inline function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, E::Evaluator,
        tx::TaylorVector{2, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    if E.kernels.taylor_compiled && !E.has_params
        taylor_compiled!(u, v, E.kernels, tx, p, E.compiled_tape)
    else
        execute_taylor_evaluator!(u, v, E, tx, p, false)
    end
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, E::Evaluator,
        tx::TaylorVector{2, ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    if E.has_params
        execute_taylor_evaluator!(u, v, E, tx, tp, true)
    elseif E.kernels.taylor_compiled
        taylor_compiled!(u, v, E.kernels, tx, EMPTY_PARAMS, E.compiled_tape)
    else
        execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
    end
    return nothing
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            if E.kernels.taylor_compiled && !E.has_params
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
            if E.kernels.taylor_compiled
                if E.has_params
                    taylor_compiled!(u, v, E.kernels, tx, tp, E.compiled_tape)
                else
                    taylor_compiled!(u, v, E.kernels, tx, EMPTY_PARAMS, E.compiled_tape)
                end
            elseif E.has_params
                execute_taylor_evaluator!(u, v, E, tx, tp, false)
            else
                execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
            end
            return nothing
        end
    end
end

for (K, N, apidx) in ((2, 3, 8), (3, 4, 9))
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
            if E.kernels.taylor_compiled
                if E.has_params
                    if E.kernels.has_affine_param_taylor
                        taylor_compiled!(u, v, E.kernels, tx, tp, E.compiled_tape)
                    else
                        execute_taylor_evaluator!(u, v, E, tx, tp, true)
                    end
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

for (K, N, idx) in ((2, 3, 6), (3, 4, 7))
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

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64},
                v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            if E.kernels.taylor_compiled && !E.has_params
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
            if E.kernels.taylor_compiled
                if E.has_params
                    check_taylor_pair_dims(u_prev, u_curr, E.kernels.spec, length(tx), length(tp))
                    taylor!(
                        u_prev, Val($(K - 1)), E,
                        TaylorVector{$K, ComplexF64}(tx.data),
                        TaylorVector{$K, ComplexF64}(tp.data),
                    )
                    taylor!(u_curr, v, E, tx, tp)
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

# Double-double Taylor evaluation always uses the incremental double-double interpreter.
@inline function taylor!(
        u::FSVec{ComplexDF64}, v::Val{1}, E::Evaluator,
        x::FSVec{ComplexDF64}, tp::TaylorVector{2, P},
    )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
    if !E.has_params
        check_taylor_dims(u, E.kernels.spec, length(x), 0)
        fill!(u, zero(ComplexDF64))
    else
        execute_taylor_evaluator!(u, v, E, x, tp, true)
    end
    return nothing
end

for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval begin
        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            execute_taylor_evaluator!(u, v, E, tx, p, false)
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{2, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            if E.has_params
                execute_taylor_evaluator!(u, v, E, tx, tp, true)
            else
                execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
            end
            return nothing
        end
    end
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{$N, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            if E.has_params
                execute_taylor_evaluator!(u, v, E, tx, tp, false)
            else
                execute_taylor_evaluator!(u, v, E, tx, EMPTY_PARAMS, false)
            end
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexDF64}, u_curr::FSVec{ComplexDF64},
                v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            execute_taylor_pair_evaluator!(u_prev, u_curr, v, E, tx, p)
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexDF64}, u_curr::FSVec{ComplexDF64},
                v::Val{$K}, E::Evaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{$N, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            if E.has_params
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
    Serialization.serialize_cycle_header(s, kernels) && return nothing
    Serialization.serialize(s, kernels.spec)
    Serialization.serialize(s, kernels.mode)
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{EvaluatorKernels},
    )::EvaluatorKernels
    spec = Serialization.deserialize(s)::SystemSpec
    mode = Serialization.deserialize(s)::CompileMode.T
    kernels = lower(spec, mode)
    Serialization.deserialize_cycle(s, kernels)
    return kernels
end
