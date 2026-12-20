struct ComposedSystem{S} <: AbstractSystem
    g::S
    f::S
    f_scale::FSVec{Float64}
    has_unit_scale::Bool
    x0::FSVec{ComplexF64}
    p0::FSVec{ComplexF64}
    f_u::FSVec{ComplexF64}
    f_ū::FSVec{ComplexDF64}
    f_U::FSMat{ComplexF64}
    g_U::FSMat{ComplexF64}
    tu::TaylorVector{4, ComplexF64}
end

function ComposedSystem(
        g::S, f::S, f_scale::AbstractVector{Float64},
    )::ComposedSystem{S} where {S}
    k, ng = size(g)
    m, n = size(f)
    ng == m || throw(
        ArgumentError(
            "cannot compose `G ∘ F`: `G` has $ng variables but `F` has $m equations",
        ),
    )
    length(f_scale) == m || throw(
        ArgumentError(
            "the inner scale has length $(length(f_scale)), expected $m",
        ),
    )
    np = max(nparameters(g), nparameters(f))
    scale_vec = FSVec{Float64}(collect(Float64, f_scale))
    return ComposedSystem(
        g, f,
        scale_vec,
        all(isone, scale_vec),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, np)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
        FSMat{ComplexF64}(zeros(ComplexF64, k, m)),
        TaylorVector{4, ComplexF64}(m),
    )
end

clone_system(C::ComposedSystem)::ComposedSystem = ComposedSystem(
    system_evaluator(C.g), system_evaluator(C.f), C.f_scale,
)

Base.size(C::ComposedSystem)::Tuple{Int, Int} = (size(C.g)[1], size(C.f)[2])
nparameters(C::ComposedSystem)::Int = max(nparameters(C.g), nparameters(C.f))

@inline function unscale_values!(
        v::FSVec{T}, scale::FSVec{Float64},
    )::Nothing where {T <: Complex}
    @inbounds for i in eachindex(v)
        v[i] *= scale[i]
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, C::ComposedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(C.f_u, C.f, x, p)
    C.has_unit_scale || unscale_values!(C.f_u, C.f_scale)
    evaluate!(u, C.g, C.f_u, p)
    return nothing
end

# The inner value is `G`'s argument, so an extended-precision residual needs it
# unrounded.
function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, C::ComposedSystem,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    evaluate!(C.f_ū, C.f, x, p)
    C.has_unit_scale || unscale_values!(C.f_ū, C.f_scale)
    evaluate!(u, C.g, C.f_ū, p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, C::ComposedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian!(C.f_u, C.f_U, C.f, x, p)
    if !C.has_unit_scale
        unscale_values!(C.f_u, C.f_scale)
        scale = C.f_scale
        @inbounds for j in axes(C.f_U, 2), i in axes(C.f_U, 1)
            C.f_U[i, j] *= scale[i]
        end
    end
    evaluate_and_jacobian!(u, C.g_U, C.g, C.f_u, p)
    # A wrapper that appends rows passes a taller `U`; only the first rows are ours.
    LA.mul!(view(U, axes(C.g_U, 1), :), C.g_U, C.f_U)
    return nothing
end

@inline function store_taylor_order!(
        tu::TaylorVector{4, ComplexF64}, order::Int, v::FSVec{ComplexF64},
    )::Nothing
    d = tu.data
    @inbounds for i in eachindex(v)
        d[order + 1, i] = v[i]
    end
    return nothing
end

# `TaylorVector` reads rows 1 to N of its backing matrix, so a lower-order view
# shares the matrix instead of copying it.
@inline truncate_series(
    tp::TaylorVector{M, ComplexF64}, ::Val{N},
) where {M, N} = TaylorVector{N, ComplexF64}(tp.data)

@inline function truncated_parameters(
        p::FSVec{ComplexF64}, ::Val{N},
    )::FSVec{ComplexF64} where {N}
    return p
end
@inline truncated_parameters(
    tp::TaylorVector{2, ComplexF64}, ::Val{N},
) where {N} = tp
@inline truncated_parameters(
    tp::TaylorVector{M, ComplexF64}, v::Val{N},
) where {M, N} = truncate_series(tp, v)

@inline order0_parameters(
    p::FSVec{ComplexF64}, ::FSVec{ComplexF64},
)::FSVec{ComplexF64} = p
@inline function order0_parameters(
        tp::TaylorVector{M, ComplexF64}, buf::FSVec{ComplexF64},
    )::FSVec{ComplexF64} where {M}
    d = tp.data
    @inbounds for i in eachindex(buf)
        buf[i] = d[1, i]
    end
    return buf
end

@inline function stage_series!(
        C::ComposedSystem, S, ::Val{0}, tx::TaylorVector{N, ComplexF64},
        x0::FSVec{ComplexF64}, p,
    )::Nothing where {N}
    d = tx.data
    @inbounds for i in eachindex(x0)
        x0[i] = d[1, i]
    end
    evaluate!(C.f_u, S, x0, order0_parameters(p, C.p0))
    C.has_unit_scale || unscale_values!(C.f_u, C.f_scale)
    store_taylor_order!(C.tu, 0, C.f_u)
    return nothing
end

@inline function stage_series!(
        C::ComposedSystem, S, ::Val{K}, tx::TaylorVector{N, ComplexF64},
        x0::FSVec{ComplexF64}, p,
    )::Nothing where {K, N}
    stage_series!(C, S, Val(K - 1), tx, x0, p)
    taylor!(
        C.f_u, Val(K), S, truncate_series(tx, Val(K + 1)),
        truncated_parameters(p, Val(K + 1)),
    )
    C.has_unit_scale || unscale_values!(C.f_u, C.f_scale)
    store_taylor_order!(C.tu, K, C.f_u)
    return nothing
end

@inline function stage_series!(
        C::ComposedSystem, S, v::Val{1}, x::FSVec{ComplexF64},
        ::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    evaluate!(C.f_u, S, x, order0_parameters(tp, C.p0))
    C.has_unit_scale || unscale_values!(C.f_u, C.f_scale)
    store_taylor_order!(C.tu, 0, C.f_u)
    taylor!(C.f_u, v, S, x, tp)
    C.has_unit_scale || unscale_values!(C.f_u, C.f_scale)
    store_taylor_order!(C.tu, 1, C.f_u)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, C::ComposedSystem,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    inner_series!(C, v, x, tp)
    taylor!(u, v, C.g, truncate_series(C.tu, Val(2)), tp)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, C::ComposedSystem,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Nothing where {K, N}
    inner_series!(C, v, tx, p)
    taylor!(u, v, C.g, truncate_series(C.tu, Val(K + 1)), p)
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K},
        C::ComposedSystem, tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    inner_series!(C, v, tx, p)
    taylor_pair!(u_prev, u_curr, v, C.g, truncate_series(C.tu, Val(K + 1)), p)
    return nothing
end
