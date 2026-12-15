@inline function fast_abs(z::Complex{T}) where {T <: AbstractFloat}
    d = abs2(z)
    return d < zero(T) ? T(NaN) : sqrt(d)
end
fast_abs(z::Complex) = sqrt(abs2(z))
fast_abs(x::Real) = abs(x)

nanmin(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))

"""
    InfNorm()

The infinity norm, as a value that can be passed wherever a `distance` is taken
(`clusters`, `UniquePoints`, `Monodromy`). This is the
default everywhere.

`N = InfNorm()` is callable: `N(x)` is the norm ``\\max_i |x_i|`` and `N(x, y)`
the distance ``\\max_i |x_i - y_i|``. It uses `abs2` for speed and falls back
to `abs` when the largest squared modulus overflows or underflows. A NaN entry
gives NaN, and vectors of different lengths throw a `DimensionMismatch`.
"""
struct InfNorm end

"""
    EuclideanNorm()

The Euclidean norm, as a value that can be passed wherever a `distance` is
taken (`clusters`, `UniquePoints`, `Monodromy`).

`N = EuclideanNorm()` is callable: `N(x)` is the norm
``\\sqrt{\\sum_i |x_i|^2}`` and `N(x, y)` the distance
``\\sqrt{\\sum_i |x_i - y_i|^2}``, both without overflow or underflow in the
squared moduli. A NaN entry gives NaN.
"""
struct EuclideanNorm end

# Squared moduli overflow above ~1.3e154 and underflow below ~1.5e-154, so such a
# sum takes the rescaled second pass. NaN fails both tests and propagates.
@inline sumsq_out_of_range(s::Real) = s < floatmin(s) || isinf(s)

@inline function euclidean_reduction(entry::F, indices, ::Type{T}) where {F, T}
    s = zero(T)
    @inbounds @simd for i in indices
        s += abs2(entry(i))
    end
    sumsq_out_of_range(s) && return scaled_euclidean_reduction(entry, indices, T)
    return sqrt(s)
end

@noinline function scaled_euclidean_reduction(entry::F, indices, ::Type{T}) where {F, T}
    m = zero(T)
    @inbounds for i in indices
        m = max(m, abs(entry(i)))
    end
    (iszero(m) || !isfinite(m)) && return m
    s = zero(m)
    @inbounds for i in indices
        s += abs2(entry(i) / m)
    end
    return m * sqrt(s)
end

@inline (::EuclideanNorm)(x::AbstractVector) =
    euclidean_reduction(i -> @inbounds(x[i]), eachindex(x), float(real(eltype(x))))

@inline (::EuclideanNorm)(x::AbstractVector, y::AbstractVector) = euclidean_reduction(
    i -> @inbounds(x[i] - y[i]), eachindex(x, y),
    float(real(promote_type(eltype(x), eltype(y)))),
)

Base.@kwdef struct WeightedNormOptions
    scale_min::Float64 = 1.0e-4
    scale_abs_min::Float64 = 1.0e-6
    scale_max::Float64 = exp2(511)
end

"""
    WeightedNorm(n::Integer)
    WeightedNorm(weights::AbstractVector{<:Real})

The weighted infinity norm with positive, finite `weights`, all one for
`WeightedNorm(n)`. It can be passed wherever a `distance` is taken, and it
satisfies the triangle inequality.

`N::WeightedNorm` is callable: `N(x)` is the norm
``\\max_i |x_i / w_i|`` and `N(x, y)` the distance
``\\max_i |(x_i - y_i) / w_i|``. Vectors whose length differs from the number
of weights throw a `DimensionMismatch`. The tracker adapts the weights of its own
`WeightedNorm` along a path, so one `WeightedNorm` belongs to one worker.
"""
struct WeightedNorm
    weights::FSVec{Float64}
    inv_weights::FSVec{Float64}
    options::WeightedNormOptions
end

WeightedNorm(n::Integer) = WeightedNorm(
    FSVec{Float64}(ones(n)), FSVec{Float64}(ones(n)), WeightedNormOptions(),
)
@inline valid_inv_weight(inv_w::Float64)::Bool =
    inv_w >= floatmin(Float64) && isfinite(inv_w)

function WeightedNorm(weights::AbstractVector{<:Real})
    all(w -> isfinite(w) && w > 0, weights) ||
        throw(ArgumentError("the weights of a `WeightedNorm` must be positive and finite"))
    w_vec = collect(Float64, weights)
    inv_w_vec = similar(w_vec)
    all_inv_finite = true
    @inbounds for i in eachindex(w_vec)
        inv_wi = inv(w_vec[i])
        inv_w_vec[i] = inv_wi
        all_inv_finite &= valid_inv_weight(inv_wi)
    end
    if !all_inv_finite && !isempty(inv_w_vec)
        @inbounds inv_w_vec[1] = Inf
    end
    return WeightedNorm(
        FSVec{Float64}(w_vec), FSVec{Float64}(inv_w_vec), WeightedNormOptions(),
    )
end

Base.length(w::WeightedNorm) = length(w.weights)

# The IEEE `max` propagates NaN where `@fastmath max` would drop it.
@inline function inf_reduction(entry::F, n::Int, ::Type{T}) where {F, T}
    n == 0 && return zero(T)
    dmax = abs2(entry(1))
    for i in 2:n
        dmax = max(dmax, abs2(entry(i)))
    end
    if sumsq_out_of_range(dmax)
        dmax = abs(entry(1))
        for i in 2:n
            dmax = max(dmax, abs(entry(i)))
        end
        return dmax
    end
    return sqrt(dmax)
end

@noinline throw_length_mismatch(n::Int, m::Int) =
    throw(DimensionMismatch(lazy"expected length $n, got length $m"))

@inline function (::InfNorm)(x::AbstractVector)
    Base.require_one_based_indexing(x)
    return inf_reduction(i -> @inbounds(x[i]), length(x), float(real(eltype(x))))
end

@inline function (::InfNorm)(x::AbstractVector, y::AbstractVector)
    Base.require_one_based_indexing(x, y)
    n = length(x)
    length(y) == n || throw_length_mismatch(n, length(y))
    return inf_reduction(
        i -> @inbounds(x[i] - y[i]), n, float(real(promote_type(eltype(x), eltype(y)))),
    )
end

@inline function weighted_inf_reduction(
        fast_entry::F1, exact_entry::F2, n::Int, ::Type{T},
    ) where {F1, F2, T}
    n == 0 && return zero(T)
    dmax = abs2(fast_entry(1))
    for i in 2:n
        dmax = max(dmax, abs2(fast_entry(i)))
    end
    if sumsq_out_of_range(dmax)
        dmax = abs(exact_entry(1))
        for i in 2:n
            dmax = max(dmax, abs(exact_entry(i)))
        end
        return dmax
    end
    return sqrt(dmax)
end

@noinline function weighted_inf_fallback_1(
        xmem::Memory{ComplexF64}, wmem::Memory{Float64}, n::Int,
    )::Float64
    @inbounds begin
        dmax = abs(xmem[1] / wmem[1])
        for i in 2:n
            dmax = max(dmax, abs(xmem[i] / wmem[i]))
        end
        return dmax
    end
end

@noinline function weighted_inf_fallback_2(
        xmem::Memory{ComplexF64}, ymem::Memory{ComplexF64}, wmem::Memory{Float64}, n::Int,
    )::Float64
    @inbounds begin
        dmax = abs((xmem[1] - ymem[1]) / wmem[1])
        for i in 2:n
            dmax = max(dmax, abs((xmem[i] - ymem[i]) / wmem[i]))
        end
        return dmax
    end
end

@inline function (w::WeightedNorm)(x::FSVec{ComplexF64})::Float64
    n = length(x)
    wmem = w.weights.mem
    iwmem = w.inv_weights.mem
    length(wmem) == n || throw_length_mismatch(n, length(wmem))
    n == 0 && return 0.0
    xmem = x.mem
    @inbounds begin
        iw1 = iwmem[1]
        isfinite(iw1) || return weighted_inf_fallback_1(xmem, wmem, n)
        dmax = abs2(xmem[1] * iw1)
        for i in 2:n
            dmax = max(dmax, abs2(xmem[i] * iwmem[i]))
        end
        sumsq_out_of_range(dmax) && return weighted_inf_fallback_1(xmem, wmem, n)
        return sqrt(dmax)
    end
end

@inline function (w::WeightedNorm)(
        x::FSVec{ComplexF64}, y::FSVec{ComplexF64},
    )::Float64
    n = length(x)
    wmem = w.weights.mem
    iwmem = w.inv_weights.mem
    length(y) == n || throw_length_mismatch(n, length(y))
    length(wmem) == n || throw_length_mismatch(n, length(wmem))
    n == 0 && return 0.0
    xmem = x.mem
    ymem = y.mem
    @inbounds begin
        iw1 = iwmem[1]
        isfinite(iw1) || return weighted_inf_fallback_2(xmem, ymem, wmem, n)
        dmax = abs2((xmem[1] - ymem[1]) * iw1)
        for i in 2:n
            dmax = max(dmax, abs2((xmem[i] - ymem[i]) * iwmem[i]))
        end
        sumsq_out_of_range(dmax) && return weighted_inf_fallback_2(xmem, ymem, wmem, n)
        return sqrt(dmax)
    end
end

@inline function (w::WeightedNorm)(x::AbstractVector)
    Base.require_one_based_indexing(x)
    n = length(x)
    weights = w.weights
    inv_weights = w.inv_weights
    length(weights) == n || throw_length_mismatch(n, length(weights))
    T = float(real(eltype(x)))
    n == 0 && return zero(T)
    if !isfinite(@inbounds(inv_weights[1]))
        return inf_reduction(i -> @inbounds(x[i] / weights[i]), n, T)
    end
    return weighted_inf_reduction(
        i -> @inbounds(x[i] * inv_weights[i]),
        i -> @inbounds(x[i] / weights[i]),
        n,
        T,
    )
end

@inline function (w::WeightedNorm)(x::AbstractVector, y::AbstractVector)
    Base.require_one_based_indexing(x, y)
    n = length(x)
    weights = w.weights
    inv_weights = w.inv_weights
    length(y) == n || throw_length_mismatch(n, length(y))
    length(weights) == n || throw_length_mismatch(n, length(weights))
    T = float(real(promote_type(eltype(x), eltype(y))))
    n == 0 && return zero(T)
    if !isfinite(@inbounds(inv_weights[1]))
        return inf_reduction(i -> @inbounds((x[i] - y[i]) / weights[i]), n, T)
    end
    return weighted_inf_reduction(
        i -> @inbounds((x[i] - y[i]) * inv_weights[i]),
        i -> @inbounds((x[i] - y[i]) / weights[i]),
        n,
        T,
    )
end

function init!(w::WeightedNorm, x::AbstractVector)
    opts = w.options
    point_norm = InfNorm()(x)
    weights = w.weights
    inv_weights = w.inv_weights
    all_inv_finite = true
    for i in eachindex(x)
        @inbounds wᵢ = fast_abs(x[i])
        if wᵢ < opts.scale_min * point_norm
            wᵢ = opts.scale_min * point_norm
        elseif wᵢ > opts.scale_max * point_norm
            wᵢ = opts.scale_max * point_norm
        end
        w_new = max(wᵢ, opts.scale_abs_min)
        inv_w = inv(w_new)
        @inbounds weights[i] = w_new
        @inbounds inv_weights[i] = inv_w
        all_inv_finite &= valid_inv_weight(inv_w)
    end
    if !all_inv_finite && !isempty(inv_weights)
        @inbounds inv_weights[1] = Inf
    end
    return w
end

function update!(w::WeightedNorm, x::AbstractVector)
    opts = w.options
    norm_x = w(x)
    weights = w.weights
    inv_weights = w.inv_weights
    all_inv_finite = true
    for i in eachindex(x)
        @inbounds wᵢ = (fast_abs(x[i]) + weights[i]) * 0.5
        if wᵢ < opts.scale_min * norm_x
            wᵢ = opts.scale_min * norm_x
        elseif wᵢ > opts.scale_max * norm_x
            wᵢ = opts.scale_max * norm_x
        end
        if isfinite(wᵢ)
            w_new = max(wᵢ, opts.scale_abs_min)
            inv_w = inv(w_new)
            @inbounds weights[i] = w_new
            @inbounds inv_weights[i] = inv_w
            all_inv_finite &= valid_inv_weight(inv_w)
        else
            all_inv_finite &= valid_inv_weight(@inbounds(inv_weights[i]))
        end
    end
    if !all_inv_finite && !isempty(inv_weights)
        @inbounds inv_weights[1] = Inf
    end
    return w
end

"""
    satisfies_triangle_inequality(distance) -> Bool

Return `true` when `distance` is a metric satisfying the triangle inequality so
spatial-tree searches can prune subtrees safely. Defaults to `false`; `InfNorm`,
`EuclideanNorm`, and `WeightedNorm` return `true`.
"""
satisfies_triangle_inequality(_)::Bool = false
satisfies_triangle_inequality(::InfNorm)::Bool = true
satisfies_triangle_inequality(::EuclideanNorm)::Bool = true
satisfies_triangle_inequality(::WeightedNorm)::Bool = true
