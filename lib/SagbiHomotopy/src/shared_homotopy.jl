# Allocation-free shared-basis SAGBI homotopy:
#   H(x, t) = A(t) * B_uniq(x; u(t))
#
# Evaluates the K_uniq deduplicated deformed basis polynomials ONCE per Newton
# step or Taylor order via StraightLinePrograms.Evaluator, then applies the
# block-sparse linear matrices A(t) = t * A0 + (1 - t) * A1 in place.
# For Gr(k, m), this avoids redundant n-fold evaluation of all Plucker minors
# (e.g., 12x less basis work for Gr(3, 7), 16x less for Gr(4, 8)).

mutable struct LinearBlock
    const row_offset::Int
    const nrows::Int
    const basis_indices::Vector{Int}
    const is_identity::Bool
    const A0::Matrix{ComplexF64}
    const A1::Matrix{ComplexF64}
    const dA::Matrix{ComplexF64}  # A0 - A1
    const A_t::Matrix{ComplexF64}
    has_A_t::Bool
    t_cached::ComplexF64
    const b_blk::Vector{ComplexF64}
    const J_blk::Matrix{ComplexF64}
end

function LinearBlock(
        row_offset::Int,
        nrows::Int,
        basis_indices::Vector{Int},
        A0::Matrix{ComplexF64},
        A1::Matrix{ComplexF64},
        dA::Matrix{ComplexF64},
        n::Int,
        k_uniq::Int,
    )::LinearBlock
    k = length(basis_indices)
    is_id = (k == k_uniq) && all(i -> basis_indices[i] == i, 1:k)
    return LinearBlock(
        row_offset, nrows, basis_indices, is_id, A0, A1, dA,
        copy(A1), false, complex(NaN, NaN),
        Vector{ComplexF64}(undef, is_id ? 0 : k),
        Matrix{ComplexF64}(undef, is_id ? 0 : k, is_id ? 0 : n),
    )
end

function clone_block(blk::LinearBlock)::LinearBlock
    return LinearBlock(
        blk.row_offset, blk.nrows, blk.basis_indices, blk.is_identity,
        blk.A0, blk.A1, blk.dA,
        copy(blk.A1), false, complex(NaN, NaN),
        similar(blk.b_blk), similar(blk.J_blk),
    )
end

mutable struct SharedSagbiHomotopy <: AbstractHomotopy
    const n::Int
    const k_uniq::Int
    const vary_linear::Bool
    const γ::ComplexF64
    const basis_eval::Evaluator
    const blocks::Vector{LinearBlock}
    # Preallocated scratch buffers (one instance per worker via clone_homotopy)
    const p_buf::FSVec{ComplexF64}
    const b_val::FSVec{ComplexF64}
    const b_val_df::FSVec{ComplexDF64}
    const b_prev::FSVec{ComplexF64}
    const b_jac::FSMat{ComplexF64}
    const tp1::TaylorVector{2, ComplexF64}
    const tp2::TaylorVector{3, ComplexF64}
    const tp3::TaylorVector{4, ComplexF64}
    # Cache `b(x, u(t))` from `evaluate_and_jacobian!` for `taylor!(..., Val(1), ...)`
    # when `vary_linear = true`.
    const b_0_cache::Vector{ComplexF64}
    const jac_x::Vector{ComplexF64}
    has_jac::Bool
    jac_t::ComplexF64
end

function SharedSagbiHomotopy(
        n::Int,
        γ::ComplexF64,
        kernels::EvaluatorKernels,
        blocks::Vector{LinearBlock},
        vary_linear::Bool,
    )::SharedSagbiHomotopy
    k_uniq = size(kernels)[1]
    ev = Evaluator(kernels)
    p_buf = FSVec{ComplexF64}(undef, 1)
    b_val = FSVec{ComplexF64}(undef, k_uniq)
    b_val_df = FSVec{ComplexDF64}(undef, k_uniq)
    b_prev = FSVec{ComplexF64}(undef, k_uniq)
    b_jac = FSMat{ComplexF64}(undef, k_uniq, n)
    tp1 = TaylorVector{2, ComplexF64}(1)
    tp2 = TaylorVector{3, ComplexF64}(1)
    tp3 = TaylorVector{4, ComplexF64}(1)
    kc = vary_linear ? k_uniq : 0
    nc = vary_linear ? n : 0
    return SharedSagbiHomotopy(
        n, k_uniq, vary_linear, γ, ev, blocks,
        p_buf, b_val, b_val_df, b_prev, b_jac,
        tp1, tp2, tp3,
        Vector{ComplexF64}(undef, kc),
        Vector{ComplexF64}(undef, nc),
        false, complex(NaN, NaN),
    )
end

Base.size(H::SharedSagbiHomotopy)::Tuple{Int, Int} = (H.n, H.n)

clone_homotopy(H::SharedSagbiHomotopy)::SharedSagbiHomotopy =
    SharedSagbiHomotopy(
    H.n, H.γ, EvaluatorKernels(H.basis_eval),
    LinearBlock[clone_block(blk) for blk in H.blocks], H.vary_linear,
)

residual_in_double_double(::SharedSagbiHomotopy)::Bool = true

# u(t) = (1 - t) * (1 + γ * t) = 1 + (γ - 1) * t - γ * t^2
@inline function arc_u(γ::ComplexF64, t::ComplexF64)::ComplexF64
    return (one(ComplexF64) - t) * (one(ComplexF64) + γ * t)
end

@inline function pack_arc_taylor!(
        tp::TaylorVector{2, ComplexF64}, γ::ComplexF64, t::ComplexF64,
    )::Nothing
    @inbounds begin
        tp.data[1, 1] = arc_u(γ, t)
        tp.data[2, 1] = (γ - one(ComplexF64)) - 2.0 * γ * t
    end
    return nothing
end

@inline function pack_arc_taylor!(
        tp::TaylorVector{3, ComplexF64}, γ::ComplexF64, t::ComplexF64,
    )::Nothing
    @inbounds begin
        tp.data[1, 1] = arc_u(γ, t)
        tp.data[2, 1] = (γ - one(ComplexF64)) - 2.0 * γ * t
        tp.data[3, 1] = -γ
    end
    return nothing
end

@inline function pack_arc_taylor!(
        tp::TaylorVector{4, ComplexF64}, γ::ComplexF64, t::ComplexF64,
    )::Nothing
    @inbounds begin
        tp.data[1, 1] = arc_u(γ, t)
        tp.data[2, 1] = (γ - one(ComplexF64)) - 2.0 * γ * t
        tp.data[3, 1] = -γ
        tp.data[4, 1] = zero(ComplexF64)
    end
    return nothing
end

@inline function update_block_A_t!(blk::LinearBlock, t::ComplexF64)::Matrix{ComplexF64}
    if !blk.has_A_t || blk.t_cached !== t
        t1 = one(ComplexF64) - t
        A0 = blk.A0
        A1 = blk.A1
        At = blk.A_t
        @inbounds @simd for idx in eachindex(At)
            At[idx] = t * A0[idx] + t1 * A1[idx]
        end
        blk.has_A_t = true
        blk.t_cached = t
    end
    return blk.A_t
end

@inline function vec_exact_eq(a::AbstractVector{ComplexF64}, b::Vector{ComplexF64})::Bool
    @inbounds for i in eachindex(b)
        a[i] === b[i] || return false
    end
    return true
end

@inline function apply_linear_vec!(
        u::AbstractVector{ComplexF64},
        blocks::Vector{LinearBlock},
        b::AbstractVector{ComplexF64},
        t::ComplexF64,
        ::Val{V},
    )::Nothing where {V}
    @inbounds for blk in blocks
        A = V ? update_block_A_t!(blk, t) : blk.A1
        off = blk.row_offset
        nr = blk.nrows
        u_view = @view u[(off + 1):(off + nr)]
        if blk.is_identity
            LA.mul!(u_view, A, b)
        else
            idxs = blk.basis_indices
            b_blk = blk.b_blk
            for j in eachindex(idxs)
                b_blk[j] = b[idxs[j]]
            end
            LA.mul!(u_view, A, b_blk)
        end
    end
    return nothing
end

@inline function apply_linear_vec!(
        u::AbstractVector{ComplexDF64},
        blocks::Vector{LinearBlock},
        b::AbstractVector{ComplexDF64},
        t::ComplexF64,
        ::Val{false},
    )::Nothing
    @inbounds for blk in blocks
        A = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for i in 1:nr
            u[off + i] = zero(ComplexDF64)
        end
        for j in 1:k
            bj = b[idxs[j]]
            for i in 1:nr
                u[off + i] += ComplexDF64(A[i, j]) * bj
            end
        end
    end
    return nothing
end

@inline function apply_linear_vec!(
        u::AbstractVector{ComplexDF64},
        blocks::Vector{LinearBlock},
        b::AbstractVector{ComplexDF64},
        t::ComplexF64,
        ::Val{true},
    )::Nothing
    t_u = ComplexDF64(t)
    t1_u = one(ComplexDF64) - t_u
    @inbounds for blk in blocks
        A0 = blk.A0
        A1 = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for i in 1:nr
            u[off + i] = zero(ComplexDF64)
        end
        for j in 1:k
            bj = b[idxs[j]]
            for i in 1:nr
                aij = t_u * ComplexDF64(A0[i, j]) + t1_u * ComplexDF64(A1[i, j])
                u[off + i] += aij * bj
            end
        end
    end
    return nothing
end

@inline function add_dA_vec!(
        u::AbstractVector{ComplexF64},
        blocks::Vector{LinearBlock},
        b::AbstractVector{ComplexF64},
    )::Nothing
    @inbounds for blk in blocks
        off = blk.row_offset
        nr = blk.nrows
        u_view = @view u[(off + 1):(off + nr)]
        if blk.is_identity
            LA.mul!(u_view, blk.dA, b, one(ComplexF64), one(ComplexF64))
        else
            idxs = blk.basis_indices
            b_blk = blk.b_blk
            for j in eachindex(idxs)
                b_blk[j] = b[idxs[j]]
            end
            LA.mul!(u_view, blk.dA, b_blk, one(ComplexF64), one(ComplexF64))
        end
    end
    return nothing
end

@inline function apply_linear_jac!(
        U::AbstractMatrix{ComplexF64},
        blocks::Vector{LinearBlock},
        J::FSMat{ComplexF64},
        n::Int,
        t::ComplexF64,
        ::Val{V},
    )::Nothing where {V}
    @inbounds for blk in blocks
        A = V ? update_block_A_t!(blk, t) : blk.A1
        off = blk.row_offset
        nr = blk.nrows
        U_view = @view U[(off + 1):(off + nr), 1:n]
        if blk.is_identity
            LA.mul!(U_view, A, J)
        else
            idxs = blk.basis_indices
            J_blk = blk.J_blk
            k = length(idxs)
            for c in 1:n
                for j in 1:k
                    J_blk[j, c] = J[idxs[j], c]
                end
            end
            LA.mul!(U_view, A, J_blk)
        end
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64},
        H::SharedSagbiHomotopy,
        x::FSVec{ComplexF64},
        t::ComplexF64,
    )::Nothing
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    evaluate!(H.b_val, H.basis_eval, x, H.p_buf)
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function evaluate!(
        u::FSVec{U},
        H::SharedSagbiHomotopy,
        x::FSVec{ComplexDF64},
        t::ComplexF64,
    )::Nothing where {U <: Union{ComplexF64, ComplexDF64}}
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    evaluate!(H.b_val_df, H.basis_eval, x, H.p_buf)
    if U === ComplexDF64
        if H.vary_linear
            apply_linear_vec!(u, H.blocks, H.b_val_df, t, Val(true))
        else
            apply_linear_vec!(u, H.blocks, H.b_val_df, t, Val(false))
        end
    else
        @inbounds for i in eachindex(H.b_val)
            H.b_val[i] = ComplexF64(H.b_val_df[i])
        end
        if H.vary_linear
            apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        else
            apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
        end
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64},
        U::FSMat{ComplexF64},
        H::SharedSagbiHomotopy,
        x::FSVec{ComplexF64},
        t::ComplexF64,
    )::Nothing
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    evaluate_and_jacobian!(H.b_val, H.b_jac, H.basis_eval, x, H.p_buf)
    if H.vary_linear
        copyto!(H.b_0_cache, H.b_val)
        copyto!(H.jac_x, x)
        H.jac_t = t
        H.has_jac = true
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        apply_linear_jac!(U, H.blocks, H.b_jac, H.n, t, Val(true))
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
        apply_linear_jac!(U, H.blocks, H.b_jac, H.n, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64},
        ::Val{1},
        H::SharedSagbiHomotopy,
        x::FSVec{ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp1, H.γ, t)
    taylor!(H.b_val, Val(1), H.basis_eval, x, H.tp1)
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        if H.has_jac && H.jac_t === t && vec_exact_eq(x, H.jac_x)
            add_dA_vec!(u, H.blocks, H.b_0_cache)
        else
            @inbounds H.p_buf[1] = H.tp1.data[1, 1]
            evaluate!(H.b_prev, H.basis_eval, x, H.p_buf)
            add_dA_vec!(u, H.blocks, H.b_prev)
        end
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64},
        ::Val{2},
        H::SharedSagbiHomotopy,
        tx::TaylorVector{3, ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp2, H.γ, t)
    if H.vary_linear
        taylor_pair!(H.b_prev, H.b_val, Val(2), H.basis_eval, tx, H.tp2)
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        add_dA_vec!(u, H.blocks, H.b_prev)
    else
        taylor!(H.b_val, Val(2), H.basis_eval, tx, H.tp2)
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64},
        ::Val{3},
        H::SharedSagbiHomotopy,
        tx::TaylorVector{4, ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp3, H.γ, t)
    if H.vary_linear
        taylor_pair!(H.b_prev, H.b_val, Val(3), H.basis_eval, tx, H.tp3)
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        add_dA_vec!(u, H.blocks, H.b_prev)
    else
        taylor!(H.b_val, Val(3), H.basis_eval, tx, H.tp3)
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

# Deduplicate basis polynomials across all blocks into a single unique vector.
function build_shared_basis(
        S::SagbiSystem,
        w::Vector{Int},
        u_var::Expression,
        compile::CompileMode.T,
        ec_cache::Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}} = Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}}(),
    )::Tuple{EvaluatorKernels, Vector{Vector{Int}}}
    expr_to_idx = Dict{Expression, Int}()
    deformed_uniq = Expression[]
    block_indices = Vector{Vector{Int}}(undef, nblocks(S))

    for r in 1:nblocks(S)
        B_r = S.basis[r]
        idxs = Vector{Int}(undef, length(B_r))
        for (j, p) in enumerate(B_r)
            idx = get(expr_to_idx, p, 0)
            if idx == 0
                idx = length(deformed_uniq) + 1
                expr_to_idx[p] = idx
                E, C = get!(ec_cache, p) do
                    exponents_coefficients(p, S.variables)
                end
                push!(deformed_uniq, weight_deformation_from_ec(E, C, S.variables, w, u_var))
            end
            idxs[j] = idx
        end
        block_indices[r] = idxs
    end

    spec = SystemSpec(deformed_uniq, S.variables, Expression[u_var])
    kernels = lower(spec, compile)
    return kernels, block_indices
end
