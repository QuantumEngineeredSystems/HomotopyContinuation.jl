# `A` is stored transposed so the inner loop runs over the contiguous index.
"""
    LinearRowsSystem{S} <: AbstractSystem

Wrapper appending dense linear equations `A * x - b` to a system `S` for affine slicing.
"""
struct LinearRowsSystem{S} <: AbstractSystem
    system::S
    Aᵗ::FSMat{ComplexF64}
    b::FSVec{ComplexF64}
    # empty unless the problem has projective groups
    chart::AffineChart
end

function LinearRowsSystem(
        system::S, L::AffineSubspace,
        chart::AffineChart = AffineChart(),
    )::LinearRowsSystem{S} where {S}
    E = extrinsic(convert(AffineSubspace{ComplexF64}, L))
    n = size(system)[2]
    size(E.A, 2) == n || throw(
        ArgumentError(
            "The subspace lives in dimension $(size(E.A, 2)), but the system has " *
                "$n variables.",
        ),
    )
    isempty(chart) || chart.nvars == n || throw(
        ArgumentError("The chart lives in $(chart.nvars) variables, expected $n."),
    )
    return LinearRowsSystem(
        system,
        FSMat{ComplexF64}(collect(transpose(E.A))),
        FSVec{ComplexF64}(copy(E.b)),
        chart,
    )
end

LinearRowsSystem(
    system::S, L::AffineSubspace, chart::AbstractVector{<:Number},
) where {S} = LinearRowsSystem(system, L, AffineChart(chart))

clone_system(S::LinearRowsSystem)::LinearRowsSystem = LinearRowsSystem(
    system_evaluator(S.system), copy(S.Aᵗ), copy(S.b), copy(S.chart),
)

nlinear(S::LinearRowsSystem)::Int = size(S.Aᵗ, 2)

function Base.size(S::LinearRowsSystem)::Tuple{Int, Int}
    m, n = size(S.system)
    return (m + nlinear(S) + length(S.chart), n)
end

nparameters(S::LinearRowsSystem)::Int = nparameters(S.system)

# The accumulator follows the input precision; only the store rounds.
@inline function sliced_rows!(
        u::FSVec{U}, S::LinearRowsSystem, x::FSVec{X}, m::Int,
    )::Nothing where {U <: Complex, X <: Complex}
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for i in 1:k
        acc = -X(S.b[i])
        for j in 1:n
            acc = muladd(S.Aᵗ[j, i], x[j], acc)
        end
        u[m + i] = U(acc)
    end
    isempty(S.chart) || evaluate_chart_rows!(u, S.chart, x, m + k)
    return nothing
end

function evaluate!(
        u::FSVec{T}, S::LinearRowsSystem,
        x::FSVec{X}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, X <: Union{T, ComplexDF64}}
    evaluate!(u, S.system, x, p)
    sliced_rows!(u, S, x, size(S.system)[1])
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{T}, U::FSMat{T}, S::LinearRowsSystem,
        x::FSVec{T}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    evaluate_and_jacobian!(u, U, S.system, x, p)
    m = size(S.system)[1]
    sliced_rows!(u, S, x, m)
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for j in 1:n, i in 1:k
        U[m + i, j] = T(S.Aᵗ[j, i])
    end
    isempty(S.chart) || chart_jacobian_rows!(U, S.chart, m + k, n)
    return nothing
end

# The order-K coefficient of `A x(t) − b` is `A x_K`, not zero; a straight-line
# homotopy reads it with a nonzero top row.
@inline function sliced_taylor_rows!(
        u::FSVec{T}, S::LinearRowsSystem, tx::TaylorVector{N, T},
        ::Val{K},
    )::Nothing where {N, K, T <: Union{ComplexF64, ComplexDF64}}
    x_K = vectors(tx)[K + 1]
    m = size(S.system)[1]
    k = nlinear(S)
    n = size(S.Aᵗ, 1)
    @inbounds for i in 1:k
        acc = zero(T)
        for j in 1:n
            acc = muladd(T(S.Aᵗ[j, i]), x_K[j], acc)
        end
        u[m + i] = acc
    end
    isempty(S.chart) || chart_taylor_rows!(u, S.chart, tx, Val(K), m + k)
    return nothing
end

function taylor!(
        u::FSVec{T}, v::Val{1}, S::LinearRowsSystem,
        x::FSVec{T}, tp::TaylorVector{2, P},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    taylor!(u, v, S.system, x, tp)
    m = size(S.system)[1]
    k = nlinear(S)
    @inbounds for i in 1:k
        u[m + i] = zero(T)
    end
    isempty(S.chart) || zero_chart_rows!(u, S.chart, m + k)
    return nothing
end

function taylor!(
        u::FSVec{T}, v::Val{K}, S::LinearRowsSystem,
        tx::TaylorVector{N, T}, p::FSVec{P},
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    taylor!(u, v, S.system, tx, p)
    sliced_taylor_rows!(u, S, tx, v)
    return nothing
end

function taylor!(
        u::FSVec{T}, v::Val{K}, S::LinearRowsSystem,
        tx::TaylorVector{N, T}, tp::TaylorVector{M, P},
    )::Nothing where {K, N, M, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    taylor!(u, v, S.system, tx, tp)
    sliced_taylor_rows!(u, S, tx, v)
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, v::Val{K},
        S::LinearRowsSystem, tx::TaylorVector{N, T},
        p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}}
    taylor_pair!(u_prev, u_curr, v, S.system, tx, p)
    sliced_taylor_rows!(u_prev, S, tx, Val(K - 1))
    sliced_taylor_rows!(u_curr, S, tx, v)
    return nothing
end
