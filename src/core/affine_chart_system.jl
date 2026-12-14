"""
    AffineChart

One or more linear affine charts `c_k ⋅ x[g_k] = 1`, one per projective variable
group `g_k`, fixing representatives of points in a projective or product-projective
ambient space. An empty `AffineChart()` represents no charts.
"""
struct AffineChart
    groups::Vector{Vector{Int}}
    normals::Vector{Vector{ComplexF64}}
    nvars::Int

    function AffineChart(
            groups::Vector{Vector{Int}},
            normals::Vector{Vector{ComplexF64}},
            nvars::Int,
        )
        length(groups) == length(normals) || throw(
            ArgumentError(
                "An `AffineChart` needs one normal vector per group, got " *
                    "$(length(groups)) group(s) and $(length(normals)) normal(s).",
            ),
        )
        for (k, (g, c)) in enumerate(zip(groups, normals))
            length(g) == length(c) || throw(
                ArgumentError(
                    "Chart row $k has $(length(c)) entries, expected $(length(g)) for its group.",
                ),
            )
            for i in g
                1 <= i <= nvars || throw(
                    ArgumentError("Group index $i is out of range 1:$nvars."),
                )
            end
        end
        return new(groups, normals, nvars)
    end
end

AffineChart() = AffineChart(Vector{Int}[], Vector{ComplexF64}[], 0)

function AffineChart(normal::AbstractVector{<:Number})::AffineChart
    isempty(normal) && return AffineChart()
    n = length(normal)
    return AffineChart([collect(1:n)], [Vector{ComplexF64}(normal)], n)
end

Base.isempty(c::AffineChart)::Bool = isempty(c.groups)
Base.length(c::AffineChart)::Int = length(c.groups)
Base.:(==)(a::AffineChart, b::AffineChart)::Bool =
    a.nvars == b.nvars && a.groups == b.groups && a.normals == b.normals
Base.copy(c::AffineChart)::AffineChart =
    AffineChart([copy(g) for g in c.groups], [copy(v) for v in c.normals], c.nvars)

function Base.show(io::IO, c::AffineChart)
    if isempty(c)
        print(io, "AffineChart()")
    else
        print(io, "AffineChart(", length(c), " chart(s) in ", c.nvars, " variables)")
    end
    return nothing
end

function chart_equations(c::AffineChart, vars::AbstractVector)::Vector{Expression}
    return Expression[
        sum(normal[l] * vars[group[l]] for l in eachindex(group, normal)) - 1
            for (group, normal) in zip(c.groups, c.normals)
    ]
end

struct AffineChartSystem{S} <: AbstractSystem
    system::S
    chart::AffineChart
end

AffineChartSystem(system::S, chart::AbstractVector{<:Number}) where {S} =
    AffineChartSystem{S}(system, AffineChart(chart))

Base.size(F::AffineChartSystem)::Tuple{Int, Int} =
    (size(F.system)[1] + length(F.chart), size(F.system)[2])
clone_system(F::AffineChartSystem)::AffineChartSystem =
    AffineChartSystem(system_evaluator(F.system), copy(F.chart))
nparameters(F::AffineChartSystem)::Int = nparameters(F.system)

"""
    on_chart!(x::AbstractVector{ComplexF64}, chart) -> nothing

Rescale the projective representative `x` in place onto `chart`. For a single-group
chart `Vector{ComplexF64}`, divide `x` by `sum(chart .* x)`. For an
[`AffineChart`](@ref), rescale each projective group independently onto its own
chart equation while leaving affine coordinates untouched. Throws an `ArgumentError`
when a chart dot product is zero.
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

function on_chart!(x::AbstractVector{ComplexF64}, chart::AffineChart)::Nothing
    @inbounds for k in eachindex(chart.groups, chart.normals)
        g = chart.groups[k]
        c = chart.normals[k]
        λ = zero(ComplexF64)
        for l in eachindex(g, c)
            λ += c[l] * x[g[l]]
        end
        iszero(λ) && throw(
            ArgumentError(
                "point cannot be placed on the affine chart: it is orthogonal to the chart normal (v'x = 0)",
            ),
        )
        λ⁻¹ = inv(λ)
        for l in eachindex(g)
            x[g[l]] *= λ⁻¹
        end
    end
    return nothing
end

function chart_nonorthogonal(x::AbstractVector, chart::AffineChart)::Bool
    @inbounds for k in eachindex(chart.groups, chart.normals)
        g = chart.groups[k]
        c = chart.normals[k]
        λ = zero(ComplexF64)
        for l in eachindex(g, c)
            λ += c[l] * x[g[l]]
        end
        iszero(λ) && return false
    end
    return true
end

@inline function evaluate_chart_row(
        g::Vector{Int}, c::Vector{ComplexF64}, x::AbstractVector,
    )
    out = zero(promote_type(ComplexF64, eltype(x)))
    @inbounds for l in eachindex(g, c)
        out += c[l] * x[g[l]]
    end
    return out - 1.0
end

function evaluate(c::AffineChart, x::AbstractVector{<:Number})::Vector{ComplexF64}
    isempty(c) && return ComplexF64[]
    length(x) == c.nvars || throw(
        ArgumentError("Chart expects $(c.nvars) coordinates, got $(length(x))."),
    )
    out = Vector{ComplexF64}(undef, length(c))
    @inbounds for k in eachindex(c.groups, c.normals)
        out[k] = evaluate_chart_row(c.groups[k], c.normals[k], x)
    end
    return out
end

@inline function evaluate_chart_rows!(
        u::FSVec{U}, chart::AffineChart, x::FSVec{X}, offset::Int,
    )::Nothing where {U <: Complex, X <: Complex}
    @inbounds for k in eachindex(chart.groups, chart.normals)
        u[offset + k] = U(evaluate_chart_row(chart.groups[k], chart.normals[k], x))
    end
    return nothing
end

@inline function chart_jacobian_rows!(
        U::FSMat{ComplexF64}, chart::AffineChart, offset::Int, n::Int,
    )::Nothing
    @inbounds for k in eachindex(chart.groups, chart.normals)
        row = offset + k
        for j in 1:n
            U[row, j] = zero(ComplexF64)
        end
        g = chart.groups[k]
        c = chart.normals[k]
        for l in eachindex(g, c)
            U[row, g[l]] = c[l]
        end
    end
    return nothing
end

@inline function zero_chart_rows!(
        u::FSVec{ComplexF64}, chart::AffineChart, offset::Int,
    )::Nothing
    @inbounds for k in eachindex(chart.groups)
        u[offset + k] = zero(ComplexF64)
    end
    return nothing
end

# The order-K coefficient of the affine row `c'x[g] - 1` is `c'x_K[g]`, not zero.
@inline function chart_taylor_rows!(
        u::FSVec{ComplexF64}, chart::AffineChart,
        tx::TaylorVector{N, ComplexF64}, ::Val{K}, offset::Int,
    )::Nothing where {N, K}
    x_K = vectors(tx)[K + 1]
    @inbounds for k in eachindex(chart.groups, chart.normals)
        g = chart.groups[k]
        c = chart.normals[k]
        acc = zero(ComplexF64)
        for l in eachindex(g, c)
            acc = muladd(c[l], x_K[g[l]], acc)
        end
        u[offset + k] = acc
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    evaluate_chart_rows!(u, F.chart, x, size(F.system)[1])
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    evaluate_chart_rows!(u, F.chart, x, size(F.system)[1])
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, F::AffineChartSystem,
        x::FSVec{ComplexDF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(u, F.system, x, p)
    evaluate_chart_rows!(u, F.chart, x, size(F.system)[1])
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    # The interpreter writes only the first m rows; the chart rows follow.
    evaluate_and_jacobian!(u, U, F.system, x, p)
    m, n = size(F.system)
    evaluate_chart_rows!(u, F.chart, x, m)
    chart_jacobian_rows!(U, F.chart, m, n)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, F::AffineChartSystem,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    taylor!(u, v, F.system, x, tp)
    zero_chart_rows!(u, F.chart, size(F.system)[1])
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, F::AffineChartSystem,
        tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor!(u, v, F.system, tx, p)
    chart_taylor_rows!(u, F.chart, tx, v, size(F.system)[1])
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, F::AffineChartSystem,
        tx::TaylorVector{N, ComplexF64}, tp::TaylorVector{M, ComplexF64},
    )::Nothing where {K, N, M}
    taylor!(u, v, F.system, tx, tp)
    chart_taylor_rows!(u, F.chart, tx, v, size(F.system)[1])
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K},
        F::AffineChartSystem, tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor_pair!(u_prev, u_curr, v, F.system, tx, p)
    m = size(F.system)[1]
    chart_taylor_rows!(u_prev, F.chart, tx, Val(K - 1), m)
    chart_taylor_rows!(u_curr, F.chart, tx, v, m)
    return nothing
end
