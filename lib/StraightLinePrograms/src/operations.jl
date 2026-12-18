function nested_ifs(cond_body::Vector{Tuple{Expr, Expr}}, elsebranch::Expr)::Expr
    expr = elsebranch
    for i in length(cond_body):-1:1
        cond, body = cond_body[i]
        expr = Expr(i == 1 ? :if : :elseif, cond, body, expr)
    end
    return expr
end

# Rows are `(opcode, arity, immediate)`; `immediate` names the literal-integer input or is
# `0`. `OpType`, `ExecRun` and every dispatch switch follow the row order.
const INSTRUCTION_SET = (
    (:OP_STOP, 0, 0),
    (:OP_CB, 1, 0),
    (:OP_COS, 1, 0),
    (:OP_INV, 1, 0),
    (:OP_NEG, 1, 0),
    (:OP_SIN, 1, 0),
    (:OP_SQR, 1, 0),
    (:OP_SQRT, 1, 0),
    (:OP_IDENTITY, 1, 0),
    (:OP_ADD, 2, 0),
    (:OP_MUL, 2, 0),
    (:OP_SUB, 2, 0),
    (:OP_POW_INT, 2, 2),
    (:OP_ADD3, 3, 0),
    (:OP_MUL3, 3, 0),
    (:OP_MULADD, 3, 0),
    (:OP_MULSUB, 3, 0),
    (:OP_SUBMUL, 3, 0),
    (:OP_ADD4, 4, 0),
    (:OP_MUL4, 4, 0),
    (:OP_MULMULADD, 4, 0),
    (:OP_MULMULSUB, 4, 0),
    (:OP_ACOS, 1, 0),
    (:OP_ASIN, 1, 0),
    (:OP_ATAN, 1, 0),
    (:OP_COSH, 1, 0),
    (:OP_EXP, 1, 0),
    (:OP_LOG, 1, 0), # principal branch
    (:OP_SINH, 1, 0),
    (:OP_TAN, 1, 0),
    (:OP_TANH, 1, 0),
    (:OP_POW, 2, 0), # non-integer exponent, read from the tape
)

@eval @enumx OpType::Int8 begin
    $(map(first, INSTRUCTION_SET)...)
end

const OP_ARITY = map(row -> row[2], INSTRUCTION_SET)
const OP_IMMEDIATE_INPUT = map(row -> row[3], INSTRUCTION_SET)
const OP_CALL = map(row -> Symbol(lowercase(String(row[1]))), INSTRUCTION_SET)

@inline op_index(op::OpType.T) = Int(op) + 1

@inline arity(op::OpType.T)::Int = @inbounds OP_ARITY[op_index(op)]
@inline op_call(op::OpType.T)::Symbol = @inbounds OP_CALL[op_index(op)]

@inline function should_use_index_not_reference(op::OpType.T, index::Int)::Bool
    return @inbounds OP_IMMEDIATE_INPUT[op_index(op)] == index
end

@inline op_stop() = nothing

@inline op_cb(x) = x * x * x
@inline function op_cb(z::Complex)
    x, y = reim(z)
    re_z² = (x + y) * (x - y)
    im_z² = (x + x) * y
    return Complex(re_z² * x - im_z² * y, re_z² * y + im_z² * x)
end

@inline op_cos(x) = cos(x)
@inline op_identity(x) = identity(x)
"""
    op_inv(x)

Reciprocal of `x`, using the windowed `ComplexF64` inverse when `abs2(x)` lies in
`[2^-996, 2^996)` and `inv(x)` otherwise.
"""
@inline op_inv(x) = inv(x)
# The in-window inverse `conj(z) / abs2(z)` forms `abs2(z)`, which overflows or flushes
# to subnormals outside this window. Inside it no NaN or Inf arises and the result is
# within two ulps in norm. The window [2^-996, 2^996) is one unsigned compare on the
# bits of `abs2(z)`, which also rejects NaN and Inf.
const FAST_WINDOW_LOW = reinterpret(UInt64, 0x1p-996)
const FAST_WINDOW_SPAN = reinterpret(UInt64, 0x1p996) - FAST_WINDOW_LOW

"""
    in_fast_window(d::Float64) -> Bool

Return `true` when `d` lies in `[2^-996, 2^996)`, where `conj(z) / abs2(z)` neither
overflows nor flushes to subnormals and `d` is finite and non-`NaN`.
"""
@inline in_fast_window(d::Float64)::Bool =
    reinterpret(UInt64, d) - FAST_WINDOW_LOW < FAST_WINDOW_SPAN
@inline inverse_in_window(z::ComplexF64, d::Float64)::ComplexF64 =
    Complex(real(z) / d, -imag(z) / d)
@inline function op_inv(z::ComplexF64)
    d = abs2(z)
    in_fast_window(d) || return inv(z)
    return inverse_in_window(z, d)
end

@inline op_neg(x) = -x
@inline op_sin(x) = sin(x)

"""
    op_sqr(x)

Square of `x`, using `(x + y)(x - y) + 2xy i` for complex numbers. Also passed as the
operation tag to [`tape_apply!`](@ref) for backends that provide a dedicated squaring
operation.
"""
@inline op_sqr(x) = x * x
@inline function op_sqr(z::Complex)
    x, y = reim(z)
    return Complex((x + y) * (x - y), (x + x) * y)
end

@inline op_sqrt(x) = sqrt(x)

@inline op_add(a, b) = a + b
@inline op_mul(a, b) = a * b
@inline op_sub(a, b) = a - b

@inline function op_pow_int_pos(x, p::Integer)
    p == 1 && return x
    p == 2 && return x * x
    p == 3 && return x * x * x
    t = trailing_zeros(p) + 1
    p >>= t
    while (t -= 1) > 0
        x = x * x
    end
    y = x
    while p > 0
        t = trailing_zeros(p) + 1
        p >>= t
        while (t -= 1) >= 0
            x = x * x
        end
        y *= x
    end
    return y
end

@inline function op_pow_int(x, p::Integer)
    p == 0 && return one(x)
    return p > 0 ? op_pow_int_pos(x, p) : op_inv(op_pow_int_pos(x, -p))
end

# Generated kernels take the in-window inverse unconditionally and fold the window
# test of every inverse into one flag, so that no branch splits the straight-line
# kernel. A kernel that reports an inverse outside the window is rerun by the
# interpreter. No fast-math flags are used, because a NaN or Inf from an operand outside
# the window would be LLVM poison there and would make the flag itself undefined.
@inline function windowed_op_inv(z::ComplexF64, ok::Bool)
    d = abs2(z)
    return (inverse_in_window(z, d), ok & in_fast_window(d))
end

@inline op_add3(x, y, z) = x + y + z
@inline op_mul3(x, y, z) = x * y * z
@inline op_muladd(x, y, z) = x * y + z
@inline op_muladd(x::T, y::T, z::T) where {T <: AbstractFloat} = muladd(x, y, z)
@inline op_mulsub(x, y, z) = x * y - z
@inline op_submul(x, y, z) = z - x * y

@inline op_add4(a, b, c, d) = a + b + c + d
@inline op_mul4(a, b, c, d) = a * b * c * d
@inline op_mulmuladd(a, b, c, d) = a * b + c * d
@inline op_mulmulsub(a, b, c, d) = a * b - c * d

@inline op_acos(x) = acos(x)
@inline op_asin(x) = asin(x)
@inline op_atan(x) = atan(x)
@inline op_cosh(x) = cosh(x)
@inline op_exp(x) = exp(x)
@inline op_log(x) = log(x)
@inline op_sinh(x) = sinh(x)
@inline op_tan(x) = tan(x)
@inline op_tanh(x) = tanh(x)
@inline op_pow(x, r) = x^r
