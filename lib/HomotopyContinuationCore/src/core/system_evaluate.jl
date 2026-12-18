const EvaluableSystem = Union{SystemEvaluator, CloneableSystem, AbstractSystem}

# A bare `AbstractSystem` is evaluated directly: wrapping it in a `SystemEvaluator` per
# call costs more than the evaluation.
evaluation_target(S::SystemEvaluator)::SystemEvaluator = S
evaluation_target(F::CloneableSystem)::SystemEvaluator = system_evaluator(F)
evaluation_target(F::AbstractSystem) = F

evaluate_once!(u::FSVec{ComplexF64}, F::System, x::FSVec{ComplexF64}, p::FSVec{ComplexF64})::Nothing =
    evaluate_once!(u, F.kernels, x, p)
evaluate_once!(
    u::FSVec{ComplexF64}, F::FixedParameterSystem, x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
)::Nothing = evaluate_once!(u, F.system, x, FSVec{ComplexF64}(F.parameters))
function evaluate_once!(
        u::FSVec{ComplexF64}, S::SlicedSystem, x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate_once!(u, S.system, x, p)
    m = size(S.system)[1]
    E = extrinsic(S.subspace)
    k = size(E.A, 1)
    n = size(E.A, 2)
    @inbounds for i in 1:k
        u[m + i] = -E.b[i]
    end
    @inbounds for j in 1:n
        xj = x[j]
        for i in 1:k
            u[m + i] = muladd(E.A[i, j], xj, u[m + i])
        end
    end
    isempty(S.chart) || evaluate_chart_rows!(u, S.chart, x, m + k)
    return nothing
end
evaluate_once!(u::FSVec{ComplexF64}, F::EvaluableSystem, x::FSVec{ComplexF64}, p::FSVec{ComplexF64})::Nothing =
    evaluate!(u, evaluation_target(F), x, p)

evaluate_and_jacobian_once!(
    u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::System,
    x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
)::Nothing = evaluate_and_jacobian_once!(u, U, F.kernels, x, p)
evaluate_and_jacobian_once!(
    u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::FixedParameterSystem,
    x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
)::Nothing = evaluate_and_jacobian_once!(u, U, F.system, x, FSVec{ComplexF64}(F.parameters))
function evaluate_and_jacobian_once!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::SlicedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian_once!(u, U, S.system, x, p)
    m = size(S.system)[1]
    E = extrinsic(S.subspace)
    k = size(E.A, 1)
    n = size(E.A, 2)
    @inbounds for i in 1:k
        u[m + i] = -E.b[i]
    end
    @inbounds for j in 1:n
        xj = x[j]
        for i in 1:k
            a = E.A[i, j]
            u[m + i] = muladd(a, xj, u[m + i])
            U[m + i, j] = a
        end
    end
    if !isempty(S.chart)
        evaluate_chart_rows!(u, S.chart, x, m + k)
        chart_jacobian_rows!(U, S.chart, m + k, n)
    end
    return nothing
end
evaluate_and_jacobian_once!(
    u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::EvaluableSystem,
    x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
)::Nothing = evaluate_and_jacobian!(u, U, evaluation_target(F), x, p)

function evaluation_arguments(
        S::EvaluableSystem, x::AbstractVector{<:Number}, p::AbstractVector{<:Number},
    )::Tuple{FSVec{ComplexF64}, FSVec{ComplexF64}}
    n = size(S)[2]
    length(x) == n || throw(
        ArgumentError(
            string("the system has ", n, " variables but got ", length(x), " values"),
        ),
    )
    np = nparameters(S)
    length(p) == np || throw(
        ArgumentError(
            string("the system has ", np, " parameters but got ", length(p), " values"),
        ),
    )
    xs = FSVec{ComplexF64}(undef, n)
    ps = FSVec{ComplexF64}(undef, np)
    copyto!(xs, x)
    copyto!(ps, p)
    return xs, ps
end

"""
    evaluate(F, x, p = ComplexF64[])

Value of the system `F` at the point `x` with parameters `p`, a
`Vector{ComplexF64}` even for real input; call `real.` on it when a real answer
is wanted.

`F` may be a [`System`](@ref), a [`CompositionSystem`](@ref), a
[`FixedParameterSystem`](@ref) or an `AbstractSystem`. A `System` evaluates the
equations [`expressions`](@ref) reports, which are normalized: an equation whose
coefficients are far from unit scale was divided by that scale, and
[`equation_scales`](@ref) records the factors.

A system holds no evaluation buffers, so concurrent calls on the same `F` are
safe. Each call builds the buffer it needs; `solve` and its executors build
theirs once per task.
"""
function evaluate(
        F::EvaluableSystem, x::AbstractVector{<:Number},
        p::AbstractVector{<:Number} = ComplexF64[],
    )::Vector{ComplexF64}
    xs, ps = evaluation_arguments(F, x, p)
    u = FSVec{ComplexF64}(undef, size(F)[1])
    evaluate_once!(u, F, xs, ps)
    return collect(u)
end

"""
    jacobian(F, x, p = ComplexF64[])

Jacobian of the system `F` at the point `x` with parameters `p`. Always complex;
call `real.` on the result when a real answer is wanted.
"""
function jacobian(
        F::EvaluableSystem, x::AbstractVector{<:Number},
        p::AbstractVector{<:Number} = ComplexF64[],
    )::Matrix{ComplexF64}
    xs, ps = evaluation_arguments(F, x, p)
    m, n = size(F)
    u = FSVec{ComplexF64}(undef, m)
    U = FSMat{ComplexF64}(undef, m, n)
    evaluate_and_jacobian_once!(u, U, F, xs, ps)
    return collect(U)
end

(F::Union{CloneableSystem, AbstractSystem})(x::AbstractVector{<:Number}) = evaluate(F, x)

# `FixedParameterSystem` is left out: it has no parameters left to pass.
(F::Union{System, CompositionSystem, AbstractSystem})(
    x::AbstractVector{<:Number}, p::AbstractVector{<:Number},
) = evaluate(F, x, p)

"""
    is_real(F) -> Bool

Whether `F` maps real points to real values, i.e. whether its coefficients are real.

Exact for a [`System`](@ref), decided from the coefficients themselves. Any other
system is decided by evaluating at one fixed generic real point, and so is correct
with probability one; the answer for a given `F` is always the same.
"""
is_real(F::System)::Bool = has_real_coefficients(expressions(F))

function is_real(F::EvaluableSystem)::Bool
    S = evaluation_target(F)
    m, n = size(F)
    rng = Random.Xoshiro(0x7265616c)
    u = FSVec{ComplexF64}(undef, m)
    x = FSVec{ComplexF64}(randn(rng, n))
    p = FSVec{ComplexF64}(randn(rng, nparameters(F)))
    evaluate!(u, S, x, p)
    return all(z -> iszero(imag(z)), u)
end
