# G = [I A]·(F∘perm) with perm sorting equations by descending degree; A is constant
# in t, so each Taylor coefficient of G randomizes that of F.

struct RandomizedSystem{S} <: AbstractSystem
    system::S
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    u_full::FSVec{ComplexF64}
    u_full2::FSVec{ComplexF64}
    U_full::FSMat{ComplexF64}
    V_low::FSMat{ComplexF64}
    ū_full::FSVec{ComplexDF64}
    ū_full2::FSVec{ComplexDF64}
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
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
        FSMat{ComplexF64}(zeros(ComplexF64, m - n, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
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
    n = size(A, 1)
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
    n = size(A, 1)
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
    n = size(A, 1)
    @inbounds for i in 1:n
        acc = v[perm[i]]
        for j in axes(A, 2)
            acc += A[i, j] * v[perm[n + j]]
        end
        u[i] = acc
    end
    return nothing
end

const RANDOMIZE_BLAS_MIN_WORK = 256

function randomize_jacobian!(
        U::FSMat{ComplexF64}, A::FSMat{ComplexF64}, perm::Vector{Int},
        V::FSMat{ComplexF64}, V_low::FSMat{ComplexF64},
    )::Nothing
    n, k_extra = size(A)
    ncols = size(U, 2)
    if n * k_extra >= RANDOMIZE_BLAS_MIN_WORK && size(U, 1) == n
        @inbounds for k in 1:ncols
            for i in 1:n
                U[i, k] = V[perm[i], k]
            end
            for j in 1:k_extra
                V_low[j, k] = V[perm[n + j], k]
            end
        end
        LA.mul!(U, A, V_low, one(ComplexF64), one(ComplexF64))
        return nothing
    end
    @inbounds for k in 1:ncols
        for i in 1:n
            U[i, k] = V[perm[i], k]
        end
        for j in 1:k_extra
            v_jk = V[perm[n + j], k]
            for i in 1:n
                U[i, k] += A[i, j] * v_jk
            end
        end
    end
    return nothing
end

function randomize_jacobian!(
        U::FSMat{ComplexDF64}, A::FSMat{ComplexF64}, perm::Vector{Int},
        V::FSMat{ComplexDF64}, ::FSMat{ComplexF64},
    )::Nothing
    n = size(A, 1)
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

@inline rand_u_buf(R::RandomizedSystem, ::Type{ComplexF64}) = R.u_full
@inline rand_u_buf(R::RandomizedSystem, ::Type{ComplexDF64}) = R.ū_full
@inline rand_u2_buf(R::RandomizedSystem, ::Type{ComplexF64}) = R.u_full2
@inline rand_u2_buf(R::RandomizedSystem, ::Type{ComplexDF64}) = R.ū_full2
@inline rand_U_buf(R::RandomizedSystem, ::Type{ComplexF64}) = R.U_full
@inline rand_U_buf(R::RandomizedSystem, ::Type{ComplexDF64}) = R.Ū_full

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

for T in (ComplexF64, ComplexDF64)
    P_vec = T === ComplexF64 ? FSVec{ComplexF64} : Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}
    P_tp2 = T === ComplexF64 ? TaylorVector{2, ComplexF64} :
        Union{TaylorVector{2, ComplexF64}, TaylorVector{2, ComplexDF64}}
    P_any = T === ComplexF64 ? Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}} :
        Union{
            FSVec{ComplexF64}, FSVec{ComplexDF64},
            TaylorVector{<:Any, ComplexF64}, TaylorVector{<:Any, ComplexDF64},
        }
    @eval begin
        function evaluate_and_jacobian!(
                u::FSVec{$T}, U::FSMat{$T},
                R::RandomizedSystem, x::FSVec{$T}, p::$P_vec,
            )::Nothing
            ub = rand_u_buf(R, $T)
            Ub = rand_U_buf(R, $T)
            evaluate_and_jacobian!(ub, Ub, R.system, x, p)
            randomize_values!(u, R.A, R.perm, ub)
            randomize_jacobian!(U, R.A, R.perm, Ub, R.V_low)
            return nothing
        end

        function taylor!(
                u::FSVec{$T}, v::Val{1}, R::RandomizedSystem,
                x::FSVec{$T}, tp::$P_tp2,
            )::Nothing
            ub = rand_u_buf(R, $T)
            taylor!(ub, v, R.system, x, tp)
            randomize_values!(u, R.A, R.perm, ub)
            return nothing
        end

        function taylor!(
                u::FSVec{$T}, v::Val{K}, R::RandomizedSystem,
                tx::TaylorVector{N, $T}, p::$P_any,
            )::Nothing where {K, N}
            ub = rand_u_buf(R, $T)
            taylor!(ub, v, R.system, tx, p)
            randomize_values!(u, R.A, R.perm, ub)
            return nothing
        end

        function taylor_pair!(
                u_prev::FSVec{$T}, u_curr::FSVec{$T}, v::Val{K},
                R::RandomizedSystem, tx::TaylorVector{N, $T}, p::$P_vec,
            )::Nothing where {K, N}
            ub_prev = rand_u_buf(R, $T)
            ub_curr = rand_u2_buf(R, $T)
            taylor_pair!(ub_prev, ub_curr, v, R.system, tx, p)
            randomize_values!(u_prev, R.A, R.perm, ub_prev)
            randomize_values!(u_curr, R.A, R.perm, ub_curr)
            return nothing
        end
    end
end
