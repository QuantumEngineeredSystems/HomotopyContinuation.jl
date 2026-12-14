struct AffineChartSystem{S} <: AbstractSystem
    system::S
    chart::Vector{ComplexF64}
end

Base.size(F::AffineChartSystem)::Tuple{Int, Int} = (size(F.system)[1] + 1, size(F.system)[2])
clone_system(F::AffineChartSystem)::AffineChartSystem =
    AffineChartSystem(system_evaluator(F.system), copy(F.chart))
nparameters(F::AffineChartSystem)::Int = nparameters(F.system)

"""
    on_chart!(x::AbstractVector{ComplexF64}, chart::Vector{ComplexF64}) -> nothing

Rescale the projective representative `x` in place onto the affine chart
`chart ⋅ x = 1`, i.e. divide it by `sum(chart .* x)`. Throws an `ArgumentError`
when that sum is zero.
"""
function on_chart!(x::AbstractVector{ComplexF64}, chart::Vector{ComplexF64})::Nothing
    λ = zero(ComplexF64)
    @inbounds for i in eachindex(chart)
        λ += chart[i] * x[i]
    end
    # Guard v'x = 0 rather than scale by inv(0); the plain `inv` keeps `@fastmath` from
    # swallowing the non-finite result.
    iszero(λ) && throw(
        ArgumentError(
            "point cannot be placed on the affine chart: it is orthogonal to the chart normal (v'x = 0)",
        ),
    )
    λ⁻¹ = inv(λ)
    @inbounds for i in eachindex(chart)
        x[i] *= λ⁻¹
    end
    return nothing
end

@inline function evaluate_chart(chart::Vector{ComplexF64}, x::AbstractVector)
    out = zero(promote_type(ComplexF64, eltype(x)))
    @inbounds for i in eachindex(chart)
        out += chart[i] * x[i]
    end
    return out - 1.0
end

function evaluate!(
        u::FSVec{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    u[size(F.system)[1] + 1] = evaluate_chart(F.chart, x)
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    u[size(F.system)[1] + 1] = ComplexF64(evaluate_chart(F.chart, x))
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, F::AffineChartSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    u[size(F.system)[1] + 1] = evaluate_chart(F.chart, x)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    # The interpreter writes only the first m rows; the chart row follows.
    evaluate_and_jacobian!(u, U, F.system, x, p)
    m = size(F.system)[1]
    u[m + 1] = evaluate_chart(F.chart, x)
    n = size(F.system)[2]
    @inbounds for j in 1:n
        U[m + 1, j] = F.chart[j]
    end
    return nothing
end

# The order-K coefficient of the affine row `v'x - 1` is `v'x_K`, not zero.
@inline function chart_taylor_row(
        chart::Vector{ComplexF64}, tx::TaylorVector{N, ComplexF64}, ::Val{K},
    )::ComplexF64 where {N, K}
    x_K = vectors(tx)[K + 1]
    acc = zero(ComplexF64)
    @inbounds for j in eachindex(chart)
        acc = muladd(chart[j], x_K[j], acc)
    end
    return acc
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    taylor!(u, v, F.system, x, tp)
    u[size(F.system)[1] + 1] = zero(ComplexF64)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, F::AffineChartSystem,
        tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor!(u, v, F.system, tx, p)
    u[size(F.system)[1] + 1] = chart_taylor_row(F.chart, tx, v)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, F::AffineChartSystem,
        tx::TaylorVector{N, ComplexF64}, tp::TaylorVector{M, ComplexF64},
    )::Nothing where {K, N, M}
    taylor!(u, v, F.system, tx, tp)
    u[size(F.system)[1] + 1] = chart_taylor_row(F.chart, tx, v)
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K},
        F::AffineChartSystem, tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor_pair!(u_prev, u_curr, v, F.system, tx, p)
    m = size(F.system)[1]
    u_prev[m + 1] = chart_taylor_row(F.chart, tx, Val(K - 1))
    u_curr[m + 1] = chart_taylor_row(F.chart, tx, v)
    return nothing
end
