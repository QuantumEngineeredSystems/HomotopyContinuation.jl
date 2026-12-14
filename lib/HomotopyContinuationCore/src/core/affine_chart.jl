"""
    AffineChartHomotopy(H::AbstractHomotopy, chart)

The homotopy `[H(x, t); chart(x) - 1]` for a homotopy `H(x, t)` homogeneous in one
or more projective variable groups: it tracks representatives on the affine chart(s)
appended as trailing rows. `chart` may be a `Vector{ComplexF64}` (one entry per
variable of `H`) or an [`AffineChart`](@ref); [`on_affine_chart`](@ref) draws a
random one. [`solve`](@ref) rescales start points onto the chart.
"""
struct AffineChartHomotopy{H <: AbstractHomotopy} <: AbstractHomotopy
    homotopy::H
    chart::AffineChart
end

AffineChartHomotopy(H::HType, chart::AbstractVector{<:Number}) where {HType <: AbstractHomotopy} =
    AffineChartHomotopy{HType}(H, AffineChart(chart))

Base.size(H::AffineChartHomotopy) =
    (size(H.homotopy)[1] + length(H.chart), size(H.homotopy)[2])

clone_homotopy(H::AffineChartHomotopy)::AffineChartHomotopy =
    AffineChartHomotopy(clone_homotopy(H.homotopy), copy(H.chart))

"""
    on_affine_chart(F::System; seed)
    on_affine_chart(H::AbstractHomotopy; seed)
    on_affine_chart(H::AbstractHomotopy, chart)

Construct an `AffineChartSystem` (resp. `AffineChartHomotopy`) on a randomly
generated chart, or on the given `chart`. Each entry is drawn independently from a
normal distribution, from `seed`, an integer in `0:typemax(UInt32)` drawn from the
system's entropy when not given.
"""
function on_affine_chart(F::System; seed::Integer = random_seed())
    groups = projective_groups(F)
    rng = Random.MersenneTwister(checked_seed(seed))
    chart = isempty(groups) ? AffineChart(randn(rng, ComplexF64, nvariables(F))) :
        random_affine_chart(rng, groups, nvariables(F))
    return AffineChartSystem(system_evaluator(F), chart)
end
on_affine_chart(H::AbstractHomotopy; seed::Integer = random_seed()) =
    AffineChartHomotopy(
    H, AffineChart(randn(Random.MersenneTwister(checked_seed(seed)), ComplexF64, size(H)[2])),
)
on_affine_chart(H::AbstractHomotopy, chart::AffineChart) = AffineChartHomotopy(H, chart)
on_affine_chart(H::AbstractHomotopy, chart::AbstractVector{<:Number}) =
    AffineChartHomotopy(H, AffineChart(chart))

function on_chart!(x::AbstractVector{ComplexF64}, H::AffineChartHomotopy)::Nothing
    on_chart!(x, H.chart)
    return nothing
end

# The chart rows of `[H(x, t); chart(x) - 1]` for an inner homotopy that writes only its
# own rows. `HomotopyEvaluator` reuses these for its affine-chart variant.
@inline function evaluate_on_chart!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, inner, chart::AffineChart,
        x::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, t::ComplexF64,
    )::Nothing
    evaluate!(u, inner, x, t)
    evaluate_chart_rows!(u, chart, x, size(inner)[1])
    return nothing
end

@inline function evaluate_and_jacobian_on_chart!(
        u::FSVec{T}, U::FSMat{T}, inner, chart::AffineChart,
        x::FSVec{T}, t::ComplexF64,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    evaluate_and_jacobian!(u, U, inner, x, t)
    m, n = size(inner)
    evaluate_chart_rows!(u, chart, x, m)
    chart_jacobian_rows!(U, chart, m, n)
    return nothing
end

# Zero here: a homotopy is the outermost wrapper and the predictor zeroes the
# highest-order row of `tx` before each call.
@inline function taylor_on_chart!(
        u::FSVec{T}, v::Val, inner, chart::AffineChart,
        tx::Union{FSVec{T}, TaylorVector}, t::ComplexF64,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    taylor!(u, v, inner, tx, t)
    zero_chart_rows!(u, chart, size(inner)[1])
    return nothing
end

evaluate!(
    u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::AffineChartHomotopy,
    x::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, t::ComplexF64,
)::Nothing = evaluate_on_chart!(u, H.homotopy, H.chart, x, t)

function evaluate_and_jacobian!(
        u::FSVec{T}, U::FSMat{T},
        H::AffineChartHomotopy, x::FSVec{T}, t::ComplexF64,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    return evaluate_and_jacobian_on_chart!(u, U, H.homotopy, H.chart, x, t)
end

function taylor!(
        u::FSVec{T}, ::Val{1}, H::AffineChartHomotopy,
        x::FSVec{T}, t::ComplexF64,
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    return taylor_on_chart!(u, Val(1), H.homotopy, H.chart, x, t)
end

function taylor!(
        u::FSVec{T}, v::Val{K}, H::AffineChartHomotopy,
        tx::TaylorVector{N, T}, t::ComplexF64,
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}}
    return taylor_on_chart!(u, v, H.homotopy, H.chart, tx, t)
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
