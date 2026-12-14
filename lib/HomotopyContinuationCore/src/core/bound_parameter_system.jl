struct BoundParameterSystem{S} <: AbstractSystem
    system::S
    p::FSVec{ComplexF64}
end

BoundParameterSystem(system::S, p::AbstractVector{<:Number}) where {S} =
    BoundParameterSystem{S}(system, FSVec{ComplexF64}(Vector{ComplexF64}(p)))

clone_system(F::BoundParameterSystem)::BoundParameterSystem =
    BoundParameterSystem(system_evaluator(F.system), F.p)

Base.size(F::BoundParameterSystem)::Tuple{Int, Int} = size(F.system)
nparameters(::BoundParameterSystem)::Int = 0

function evaluate!(
        u::FSVec{T}, F::BoundParameterSystem,
        x::FSVec{S}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, S <: Union{T, ComplexDF64}}
    evaluate!(u, F.system, x, F.p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{T}, U::FSMat{T}, F::BoundParameterSystem,
        x::FSVec{T}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    evaluate_and_jacobian!(u, U, F.system, x, F.p)
    return nothing
end

function taylor!(
        u::FSVec{T}, ::Val{1}, ::BoundParameterSystem,
        ::FSVec{T}, ::TaylorVector{2, P},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    fill!(u, zero(T))
    return nothing
end

# A frozen `p` has the series `p + 0t + …`, so both parameter forms take the
# constant call on the wrapped system.
for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval function taylor!(
            u::FSVec{T}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, T}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
        )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end

    @eval function taylor!(
            u::FSVec{T}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, T}, ::TaylorVector{<:Any, P},
        )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end
end

for (K, N) in ((2, 3), (3, 4))
    @eval function taylor_pair!(
            u_prev::FSVec{T}, u_curr::FSVec{T}, v::Val{$K},
            F::BoundParameterSystem, tx::TaylorVector{$N, T},
            ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
        )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
        taylor_pair!(u_prev, u_curr, v, F.system, tx, F.p)
        return nothing
    end
end
