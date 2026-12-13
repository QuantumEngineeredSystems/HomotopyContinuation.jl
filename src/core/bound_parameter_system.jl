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
        x::FSVec{S}, ::FSVec{ComplexF64},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, S <: Union{T, ComplexDF64}}
    evaluate!(u, F.system, x, F.p)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, F::BoundParameterSystem,
        x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian!(u, U, F.system, x, F.p)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, ::BoundParameterSystem,
        ::FSVec{ComplexF64}, ::TaylorVector{2, ComplexF64},
    )::Nothing
    fill!(u, zero(ComplexF64))
    return nothing
end

# A frozen `p` has the series `p + 0t + …`, so both parameter forms take the
# constant call on the wrapped system.
for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval function taylor!(
            u::FSVec{ComplexF64}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, ComplexF64}, ::FSVec{ComplexF64},
        )::Nothing
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end

    @eval function taylor!(
            u::FSVec{ComplexF64}, v::Val{$K}, F::BoundParameterSystem,
            tx::TaylorVector{$N, ComplexF64}, ::TaylorVector{<:Any, ComplexF64},
        )::Nothing
        taylor!(u, v, F.system, tx, F.p)
        return nothing
    end
end

for (K, N) in ((2, 3), (3, 4))
    @eval function taylor_pair!(
            u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{$K},
            F::BoundParameterSystem, tx::TaylorVector{$N, ComplexF64}, ::FSVec{ComplexF64},
        )::Nothing
        taylor_pair!(u_prev, u_curr, v, F.system, tx, F.p)
        return nothing
    end
end
