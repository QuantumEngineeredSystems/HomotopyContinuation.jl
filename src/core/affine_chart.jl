"""
    AffineChartHomotopy(H::AbstractHomotopy, chart::Vector{ComplexF64})

The homotopy `[H(x, t); chart'x - 1]` for a homotopy `H(x, t)` homogeneous in
`x`: it tracks the representatives of projective points on the affine chart
`{x | chart'x = 1}`, appending that equation as a last row. `chart` has one
entry per variable of `H`; [`on_affine_chart`](@ref) draws a random one.
[`solve`](@ref) rescales start points onto the chart.
"""
struct AffineChartHomotopy{H <: AbstractHomotopy} <: AbstractHomotopy
    homotopy::H
    chart::Vector{ComplexF64}
end

Base.size(H::AffineChartHomotopy) = (size(H.homotopy)[1] + 1, size(H.homotopy)[2])

clone_homotopy(H::AffineChartHomotopy)::AffineChartHomotopy =
    AffineChartHomotopy(clone_homotopy(H.homotopy), copy(H.chart))

"""
    on_affine_chart(F::System; seed)
    on_affine_chart(H::AbstractHomotopy; seed)
    on_affine_chart(H::AbstractHomotopy, chart)

Construct an `AffineChartSystem` (resp. `AffineChartHomotopy`) on a randomly
generated chart `v`, or on the given `chart`. Each entry of `v` is drawn
independently from a normal distribution, from `seed`, an integer in
`0:typemax(UInt32)` drawn from the system's entropy when not given.
"""
on_affine_chart(F::System; seed::Integer = random_seed()) = AffineChartSystem(
    system_evaluator(F), random_chart(checked_seed(seed), nvariables(F)),
)
on_affine_chart(H::AbstractHomotopy; seed::Integer = random_seed()) =
    AffineChartHomotopy(H, random_chart(checked_seed(seed), size(H)[2]))
on_affine_chart(H::AbstractHomotopy, chart::Vector{ComplexF64}) =
    AffineChartHomotopy(H, chart)

random_chart(seed::UInt32, n::Int)::Vector{ComplexF64} =
    randn(Random.MersenneTwister(seed), ComplexF64, n)

function on_chart!(x::AbstractVector{ComplexF64}, H::AffineChartHomotopy)::Nothing
    on_chart!(x, H.chart)
    return nothing
end

# The chart row of `[H(x, t); chart'x - 1]` for an inner homotopy that writes only its
# own rows. `HomotopyEvaluator` reuses these for its affine-chart variant.
@inline function evaluate_on_chart!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, inner, chart::Vector{ComplexF64},
        x::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, t::ComplexF64,
    )::Nothing
    evaluate!(u, inner, x, t)
    u[size(inner)[1] + 1] = eltype(u)(evaluate_chart(chart, x))
    return nothing
end

@inline function evaluate_and_jacobian_on_chart!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, inner, chart::Vector{ComplexF64},
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate_and_jacobian!(u, U, inner, x, t)
    m, n = size(inner)
    u[m + 1] = evaluate_chart(chart, x)
    @inbounds for j in 1:n
        U[m + 1, j] = chart[j]
    end
    return nothing
end

# Zero here: a homotopy is the outermost wrapper and the predictor zeroes the
# highest-order row of `tx` before each call.
@inline function taylor_on_chart!(
        u::FSVec{ComplexF64}, v::Val, inner,
        tx::Union{FSVec{ComplexF64}, TaylorVector}, t::ComplexF64,
    )::Nothing
    taylor!(u, v, inner, tx, t)
    u[size(inner)[1] + 1] = zero(ComplexF64)
    return nothing
end

evaluate!(
    u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::AffineChartHomotopy,
    x::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, t::ComplexF64,
)::Nothing = evaluate_on_chart!(u, H.homotopy, H.chart, x, t)

evaluate_and_jacobian!(
    u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
    H::AffineChartHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
)::Nothing = evaluate_and_jacobian_on_chart!(u, U, H.homotopy, H.chart, x, t)

taylor!(
    u::FSVec{ComplexF64}, ::Val{1}, H::AffineChartHomotopy,
    x::FSVec{ComplexF64}, t::ComplexF64,
)::Nothing = taylor_on_chart!(u, Val(1), H.homotopy, x, t)

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, H::AffineChartHomotopy,
        tx::TaylorVector{N, ComplexF64}, t::ComplexF64,
    )::Nothing where {K, N}
    return taylor_on_chart!(u, v, H.homotopy, tx, t)
end

# Without these passthroughs retargeting falls through to the `AbstractHomotopy` no-op
# and leaves the inner homotopy on stale subspaces.
set_parameters!(
    H::AffineChartHomotopy{<:SubspaceHomotopy},
    ends::Pair{<:AffineSubspace, <:AffineSubspace},
)::Nothing = set_parameters!(H.homotopy, ends)
start_parameters!(
    H::AffineChartHomotopy{<:SubspaceHomotopy}, p::AffineSubspace,
)::Nothing = start_parameters!(H.homotopy, p)
target_parameters!(
    H::AffineChartHomotopy{<:SubspaceHomotopy}, q::AffineSubspace,
)::Nothing = target_parameters!(H.homotopy, q)

set_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy},
    ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:Number}},
)::Nothing = set_parameters!(H.homotopy, ends)
start_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy}, p::AbstractVector{<:Number},
)::Nothing = start_parameters!(H.homotopy, p)
target_parameters!(
    H::AffineChartHomotopy{ParameterHomotopy}, q::AbstractVector{<:Number},
)::Nothing = target_parameters!(H.homotopy, q)
