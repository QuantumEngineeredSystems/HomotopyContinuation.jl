# G = [I A]·(F∘perm) with perm sorting equations by descending degree; A is constant
# in t, so each Taylor coefficient of G randomizes that of F.

struct RandomizedSystem{S} <: AbstractSystem
    system::S
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    u_full::FSVec{ComplexF64}
    U_full::FSMat{ComplexF64}
    ū_full::FSVec{ComplexDF64}
    Ū_full::FSMat{ComplexDF64}
end

function RandomizedSystem(
        system::S, A::FSMat{ComplexF64}, perm::Vector{Int},
    )::RandomizedSystem{S} where {S}
    m, n = size(system)
    m > n || throw(ArgumentError("RandomizedSystem requires an overdetermined system, got size ($m, $n)"))
    size(A) == (n, m - n) ||
        throw(ArgumentError("Randomization block must have size ($n, $(m - n)), got $(size(A))"))
    length(perm) == m ||
        throw(ArgumentError("Equation permutation must have length $m, got $(length(perm))"))
    # randomize_values! indexes v[perm[i]] under @inbounds; a malformed perm would be
    # memory-unsafe.
    isperm(perm) ||
        throw(ArgumentError("Equation permutation must be a permutation of 1:$m"))
    return RandomizedSystem(
        system, A, perm,
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSMat{ComplexDF64}(zeros(ComplexDF64, m, n)),
    )
end

Base.size(R::RandomizedSystem)::Tuple{Int, Int} = (size(R.system)[2], size(R.system)[2])
nparameters(R::RandomizedSystem)::Int = nparameters(R.system)

clone_system(R::RandomizedSystem)::RandomizedSystem =
    RandomizedSystem(system_evaluator(R.system), R.A, R.perm)

function randomize_values!(
        u::FSVec{ComplexF64}, A::FSMat{ComplexF64}, perm::Vector{Int},
        v::FSVec{ComplexF64},
    )::Nothing
    n = length(u)
    @inbounds for i in 1:n
        u[i] = v[perm[i]]
    end
    @inbounds for j in axes(A, 2)
        v_j = v[perm[n + j]]
        for i in 1:n
            u[i] += A[i, j] * v_j
        end
    end
    return nothing
end

# Near a solution of G the identity term and the A fold cancel, so accumulate
# in extended precision and round only on store into the output.
function randomize_values!(
        u::FSVec{ComplexF64}, A::FSMat{ComplexF64}, perm::Vector{Int},
        v::FSVec{ComplexDF64},
    )::Nothing
    n = length(u)
    @inbounds for i in 1:n
        acc = v[perm[i]]
        for j in axes(A, 2)
            acc += A[i, j] * v[perm[n + j]]
        end
        u[i] = ComplexF64(acc)
    end
    return nothing
end

function randomize_values!(
        u::FSVec{ComplexDF64}, A::FSMat{ComplexF64}, perm::Vector{Int},
        v::FSVec{ComplexDF64},
    )::Nothing
    n = length(u)
    @inbounds for i in 1:n
        acc = v[perm[i]]
        for j in axes(A, 2)
            acc += A[i, j] * v[perm[n + j]]
        end
        u[i] = acc
    end
    return nothing
end

function randomize_jacobian!(
        U::FSMat{T}, A::FSMat{ComplexF64}, perm::Vector{Int},
        V::FSMat{T},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    n = size(U, 1)
    @inbounds for k in axes(U, 2)
        for i in 1:n
            U[i, k] = V[perm[i], k]
        end
        for j in axes(A, 2)
            v_jk = V[perm[n + j], k]
            for i in 1:n
                U[i, k] += A[i, j] * v_jk
            end
        end
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, R::RandomizedSystem,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate!(R.u_full, R.system, x, p)
    randomize_values!(u, R.A, R.perm, R.u_full)
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, R::RandomizedSystem,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    evaluate!(R.ū_full, R.system, x, p)
    randomize_values!(u, R.A, R.perm, R.ū_full)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        R::RandomizedSystem, x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    evaluate_and_jacobian!(R.u_full, R.U_full, R.system, x, p)
    randomize_values!(u, R.A, R.perm, R.u_full)
    randomize_jacobian!(U, R.A, R.perm, R.U_full)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64},
        R::RandomizedSystem, x::FSVec{ComplexDF64},
        p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    evaluate_and_jacobian!(R.ū_full, R.Ū_full, R.system, x, p)
    randomize_values!(u, R.A, R.perm, R.ū_full)
    randomize_jacobian!(U, R.A, R.perm, R.Ū_full)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, R::RandomizedSystem,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    taylor!(R.u_full, v, R.system, x, tp)
    randomize_values!(u, R.A, R.perm, R.u_full)
    return nothing
end

function taylor!(
        u::FSVec{ComplexDF64}, v::Val{1}, R::RandomizedSystem,
        x::FSVec{ComplexDF64}, tp::TaylorVector{2, P},
    )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
    taylor!(R.ū_full, v, R.system, x, tp)
    randomize_values!(u, R.A, R.perm, R.ū_full)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, v::Val{K}, R::RandomizedSystem,
        tx::TaylorVector{N, ComplexF64},
        p::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Nothing where {K, N}
    taylor!(R.u_full, v, R.system, tx, p)
    randomize_values!(u, R.A, R.perm, R.u_full)
    return nothing
end

function taylor!(
        u::FSVec{ComplexDF64}, v::Val{K}, R::RandomizedSystem,
        tx::TaylorVector{N, ComplexDF64},
        p::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {K, N, P <: Union{ComplexF64, ComplexDF64}}
    taylor!(R.ū_full, v, R.system, tx, p)
    randomize_values!(u, R.A, R.perm, R.ū_full)
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K},
        R::RandomizedSystem, tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    taylor!(R.u_full, Val(K - 1), R.system, TaylorVector{K, ComplexF64}(tx.data), p)
    randomize_values!(u_prev, R.A, R.perm, R.u_full)
    taylor!(R.u_full, v, R.system, tx, p)
    randomize_values!(u_curr, R.A, R.perm, R.u_full)
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexDF64}, u_curr::FSVec{ComplexDF64}, v::Val{K},
        R::RandomizedSystem, tx::TaylorVector{N, ComplexDF64},
        p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {K, N}
    taylor!(R.ū_full, Val(K - 1), R.system, TaylorVector{K, ComplexDF64}(tx.data), p)
    randomize_values!(u_prev, R.A, R.perm, R.ū_full)
    taylor!(R.ū_full, v, R.system, tx, p)
    randomize_values!(u_curr, R.A, R.perm, R.ū_full)
    return nothing
end
