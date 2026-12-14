# Allocation-free shared-basis SAGBI homotopy:
#   H(x, t) = A(t) * B_uniq(x; u(t))
#
# Evaluates the K_uniq deduplicated deformed basis polynomials ONCE per Newton
# step or Taylor order via StraightLinePrograms.Evaluator, then applies the
# block-sparse linear matrices A(t) = t * A0 + (1 - t) * A1 in place.
# For Gr(k, m), this avoids redundant n-fold evaluation of all Plucker minors
# (e.g., 12x less basis work for Gr(3, 7), 16x less for Gr(4, 8)).

struct LinearBlock
    row_offset::Int
    nrows::Int
    basis_indices::Vector{Int}
    A0::Matrix{ComplexF64}
    A1::Matrix{ComplexF64}
    dA::Matrix{ComplexF64}  # A0 - A1
end

struct SharedSagbiHomotopy <: AbstractHomotopy
    n::Int
    k_uniq::Int
    vary_linear::Bool
    γ::ComplexF64
    basis_eval::Evaluator
    blocks::Vector{LinearBlock}
    # Preallocated scratch buffers (one instance per worker via deepcopy)
    p_buf::FSVec{ComplexF64}
    b_val::FSVec{ComplexF64}
    b_val_df::FSVec{ComplexDF64}
    b_prev::FSVec{ComplexF64}
    b_jac::FSMat{ComplexF64}
    x_buf::FSVec{ComplexF64}
    x_buf_df::FSVec{ComplexDF64}
    tx1::TaylorVector{2, ComplexF64}
    tx2::TaylorVector{3, ComplexF64}
    tp1::TaylorVector{2, ComplexF64}
    tp2::TaylorVector{3, ComplexF64}
    tp3::TaylorVector{4, ComplexF64}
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
    x_buf = FSVec{ComplexF64}(undef, n)
    x_buf_df = FSVec{ComplexDF64}(undef, n)
    tx1 = TaylorVector{2, ComplexF64}(n)
    tx2 = TaylorVector{3, ComplexF64}(n)
    tp1 = TaylorVector{2, ComplexF64}(1)
    tp2 = TaylorVector{3, ComplexF64}(1)
    tp3 = TaylorVector{4, ComplexF64}(1)
    return SharedSagbiHomotopy(
        n, k_uniq, vary_linear, γ, ev, blocks,
        p_buf, b_val, b_val_df, b_prev, b_jac,
        x_buf, x_buf_df, tx1, tx2, tp1, tp2, tp3,
    )
end

Base.size(H::SharedSagbiHomotopy)::Tuple{Int, Int} = (H.n, H.n)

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

@inline function apply_linear_vec!(
        u::AbstractVector{U},
        blocks::Vector{LinearBlock},
        b::AbstractVector{U},
        t::ComplexF64,
        ::Val{false},
    )::Nothing where {U}
    @inbounds for blk in blocks
        A = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for i in 1:nr
            u[off + i] = zero(U)
        end
        for j in 1:k
            bj = b[idxs[j]]
            for i in 1:nr
                u[off + i] += U(A[i, j]) * bj
            end
        end
    end
    return nothing
end

@inline function apply_linear_vec!(
        u::AbstractVector{U},
        blocks::Vector{LinearBlock},
        b::AbstractVector{U},
        t::ComplexF64,
        ::Val{true},
    )::Nothing where {U}
    t_u = U(t)
    t1_u = one(U) - t_u
    @inbounds for blk in blocks
        A0 = blk.A0
        A1 = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for i in 1:nr
            u[off + i] = zero(U)
        end
        for j in 1:k
            bj = b[idxs[j]]
            for i in 1:nr
                aij = t_u * U(A0[i, j]) + t1_u * U(A1[i, j])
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
        dA = blk.dA
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for j in 1:k
            bj = b[idxs[j]]
            for i in 1:nr
                u[off + i] += dA[i, j] * bj
            end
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
        ::Val{false},
    )::Nothing
    @inbounds for blk in blocks
        A = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for c in 1:n
            for i in 1:nr
                U[off + i, c] = zero(ComplexF64)
            end
            for j in 1:k
                jb = J[idxs[j], c]
                for i in 1:nr
                    U[off + i, c] += A[i, j] * jb
                end
            end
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
        ::Val{true},
    )::Nothing
    t1 = one(ComplexF64) - t
    @inbounds for blk in blocks
        A0 = blk.A0
        A1 = blk.A1
        idxs = blk.basis_indices
        off = blk.row_offset
        nr = blk.nrows
        k = length(idxs)
        for c in 1:n
            for i in 1:nr
                U[off + i, c] = zero(ComplexF64)
            end
            for j in 1:k
                jb = J[idxs[j], c]
                for i in 1:nr
                    aij = t * A0[i, j] + t1 * A1[i, j]
                    U[off + i, c] += aij * jb
                end
            end
        end
    end
    return nothing
end

function evaluate!(
        u::AbstractVector{ComplexF64},
        H::SharedSagbiHomotopy,
        x::AbstractVector{ComplexF64},
        t::ComplexF64,
    )::Nothing
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    if x isa FSVec{ComplexF64}
        evaluate!(H.b_val, H.basis_eval, x, H.p_buf)
    else
        copyto!(H.x_buf, x)
        evaluate!(H.b_val, H.basis_eval, H.x_buf, H.p_buf)
    end
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function evaluate!(
        u::AbstractVector{U},
        H::SharedSagbiHomotopy,
        x::AbstractVector{ComplexDF64},
        t::ComplexF64,
    )::Nothing where {U <: Union{ComplexF64, ComplexDF64}}
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    if x isa FSVec{ComplexDF64}
        evaluate!(H.b_val_df, H.basis_eval, x, H.p_buf)
    else
        copyto!(H.x_buf_df, x)
        evaluate!(H.b_val_df, H.basis_eval, H.x_buf_df, H.p_buf)
    end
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
        u::AbstractVector{ComplexF64},
        U::AbstractMatrix{ComplexF64},
        H::SharedSagbiHomotopy,
        x::AbstractVector{ComplexF64},
        t::ComplexF64,
    )::Nothing
    @inbounds H.p_buf[1] = arc_u(H.γ, t)
    if x isa FSVec{ComplexF64}
        evaluate_and_jacobian!(H.b_val, H.b_jac, H.basis_eval, x, H.p_buf)
    else
        copyto!(H.x_buf, x)
        evaluate_and_jacobian!(H.b_val, H.b_jac, H.basis_eval, H.x_buf, H.p_buf)
    end
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        apply_linear_jac!(U, H.blocks, H.b_jac, H.n, t, Val(true))
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
        apply_linear_jac!(U, H.blocks, H.b_jac, H.n, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::AbstractVector{ComplexF64},
        ::Val{1},
        H::SharedSagbiHomotopy,
        x::AbstractVector{ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp1, H.γ, t)
    n = H.n
    @inbounds for i in 1:n
        H.tx1.data[1, i] = x[i]
        H.tx1.data[2, i] = zero(ComplexF64)
    end
    taylor!(H.b_val, Val(1), H.basis_eval, H.tx1, H.tp1)
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        @inbounds H.p_buf[1] = H.tp1.data[1, 1]
        copyto!(H.x_buf, x)
        evaluate!(H.b_prev, H.basis_eval, H.x_buf, H.p_buf)
        add_dA_vec!(u, H.blocks, H.b_prev)
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::AbstractVector{ComplexF64},
        ::Val{2},
        H::SharedSagbiHomotopy,
        tx::TaylorVector{3, ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp2, H.γ, t)
    taylor!(H.b_val, Val(2), H.basis_eval, tx, H.tp2)
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        pack_arc_taylor!(H.tp1, H.γ, t)
        n = H.n
        @inbounds for i in 1:n
            H.tx1.data[1, i] = tx.data[1, i]
            H.tx1.data[2, i] = tx.data[2, i]
        end
        taylor!(H.b_prev, Val(1), H.basis_eval, H.tx1, H.tp1)
        add_dA_vec!(u, H.blocks, H.b_prev)
    else
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(false))
    end
    return nothing
end

function taylor!(
        u::AbstractVector{ComplexF64},
        ::Val{3},
        H::SharedSagbiHomotopy,
        tx::TaylorVector{4, ComplexF64},
        t::ComplexF64,
    )::Nothing
    pack_arc_taylor!(H.tp3, H.γ, t)
    taylor!(H.b_val, Val(3), H.basis_eval, tx, H.tp3)
    if H.vary_linear
        apply_linear_vec!(u, H.blocks, H.b_val, t, Val(true))
        pack_arc_taylor!(H.tp2, H.γ, t)
        n = H.n
        @inbounds for i in 1:n
            H.tx2.data[1, i] = tx.data[1, i]
            H.tx2.data[2, i] = tx.data[2, i]
            H.tx2.data[3, i] = tx.data[3, i]
        end
        taylor!(H.b_prev, Val(2), H.basis_eval, H.tx2, H.tp2)
        add_dA_vec!(u, H.blocks, H.b_prev)
    else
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
                push!(deformed_uniq, weight_deformation(p, S.variables, w, u_var))
            end
            idxs[j] = idx
        end
        block_indices[r] = idxs
    end

    spec = SystemSpec(deformed_uniq, S.variables, Expression[u_var])
    kernels = lower(spec, compile)
    return kernels, block_indices
end
