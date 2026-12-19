const QRFact = LA.QR{ComplexF64, Matrix{ComplexF64}, Vector{ComplexF64}}

# Detect whether the active BLAS/LAPACK backend uses 64-bit pivot integers via public `lu!`.
const HAS_INT64_BLASINT = eltype(LA.lu!(Matrix{ComplexF64}(undef, 0, 0); check = false).ipiv) === Int64
# Blocked LAPACK `zgetrf!` wins over split rank-2 LU from n = 160 upward.
const LAPACK_LU_MIN = 160
# Blocked LAPACK `zgeqrf` wins over split Householder QR from n = LAPACK_QR_MIN upward.
const LAPACK_QR_MIN = 160
mutable struct MatrixWorkspace <: AbstractMatrix{ComplexF64}
    const A::FSMat{ComplexF64}
    factorized::Bool
    const lu::LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}
    const lu_re::Memory{Float64}
    const lu_im::Memory{Float64}
    const x_re::Memory{Float64}
    const x_im::Memory{Float64}
    const inv_re::Memory{Float64}
    const inv_im::Memory{Float64}
    all_inv_valid::Bool
    lu_synced::Bool
    lapack_lu::Bool
    const qr::QRFact
    const qr_re::Memory{Float64}
    const qr_im::Memory{Float64}
    const τ_re::Memory{Float64}
    const τ_im::Memory{Float64}
    const b_re::Memory{Float64}
    const b_im::Memory{Float64}
    const qr_inv::Memory{Float64}
    const qr_work::Memory{ComplexF64}
    qr_all_inv_valid::Bool
    const row_scaling::FSVec{Float64}
    scaled::Bool
    const r::FSVec{ComplexF64}
    const res_re_hi::Memory{Float64}
    const res_re_lo::Memory{Float64}
    const res_im_hi::Memory{Float64}
    const res_im_lo::Memory{Float64}
    const δx::FSVec{ComplexF64}
    const inf_norm_est_work::FSVec{ComplexF64}
    const inf_norm_est_rwork::FSVec{Float64}
end

function MatrixWorkspace(m::Integer, n::Integer)::MatrixWorkspace
    A = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    return make_matrix_workspace(A, m, n)
end

function make_matrix_workspace(
        A::FSMat{ComplexF64}, m::Int, n::Int,
    )::MatrixWorkspace
    m >= n || throw(ArgumentError("Expected m >= n, got m=$m, n=$n"))

    row_scaling = FSVec{Float64}(ones(m))

    is_square = m == n
    use_lapack = is_square && n >= LAPACK_LU_MIN && HAS_INT64_BLASINT
    ipiv = is_square ? zeros(Int64, n) : Int64[]
    lu_factors = is_square ? copy(A) : FSMat{ComplexF64}(undef, 0, 0)
    lu = LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}(lu_factors, ipiv, 0)
    need_split_lu = is_square && !use_lapack
    sq_len = need_split_lu ? n * n : 0
    vec_len = need_split_lu ? n : 0
    x_vec_len = need_split_lu ? 2 * n : 0
    lu_re = Memory{Float64}(undef, sq_len)
    lu_im = Memory{Float64}(undef, sq_len)
    x_re = Memory{Float64}(undef, x_vec_len)
    x_im = Memory{Float64}(undef, x_vec_len)
    inv_re = Memory{Float64}(undef, vec_len)
    inv_im = Memory{Float64}(undef, vec_len)

    # A plain Matrix, since `qr!` on an FSMat returns a QRCompactWY.
    qr_factors = m == n ? Matrix{ComplexF64}(undef, 0, 0) :
        Matrix{ComplexF64}(undef, m, n)
    qr = LA.QR(qr_factors, Vector{ComplexF64}(undef, size(qr_factors, 2)))
    qr_mn = m == n ? 0 : m * n
    qr_m = m == n ? 0 : m
    qr_n = m == n ? 0 : n
    qr_re = Memory{Float64}(undef, qr_mn)
    qr_im = Memory{Float64}(undef, qr_mn)
    τ_re = Memory{Float64}(undef, qr_n)
    τ_im = Memory{Float64}(undef, qr_n)
    b_re = Memory{Float64}(undef, qr_m)
    b_im = Memory{Float64}(undef, qr_m)
    qr_inv = Memory{Float64}(undef, qr_n)
    use_lapack_qr = m > n && n >= LAPACK_QR_MIN && HAS_INT64_BLASINT
    lwork = 0
    if use_lapack_qr
        query = Memory{ComplexF64}(undef, 1)
        zgeqrf!(qr_factors, qr.τ, query, -1)
        lwork = max(n, Int(real(query[1])))
    end
    qr_work = Memory{ComplexF64}(undef, lwork)

    r = FSVec{ComplexF64}(zeros(ComplexF64, m))
    res_re_hi = Memory{Float64}(undef, m)
    res_re_lo = Memory{Float64}(undef, m)
    res_im_hi = Memory{Float64}(undef, m)
    res_im_lo = Memory{Float64}(undef, m)
    δx = FSVec{ComplexF64}(zeros(ComplexF64, n))
    inf_norm_est_work = FSVec{ComplexF64}(Vector{ComplexF64}(undef, n))
    inf_norm_est_rwork = FSVec{Float64}(Vector{Float64}(undef, n))

    return MatrixWorkspace(
        A, false, lu, lu_re, lu_im, x_re, x_im, inv_re, inv_im, false, false, false,
        qr, qr_re, qr_im, τ_re, τ_im, b_re, b_im, qr_inv, qr_work, false,
        row_scaling, false,
        r, res_re_hi, res_re_lo, res_im_hi, res_im_lo, δx,
        inf_norm_est_work, inf_norm_est_rwork,
    )
end

Base.size(MW::MatrixWorkspace) = size(MW.A)

Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer) =
    getindex(MW.A, i)
Base.@propagate_inbounds Base.getindex(MW::MatrixWorkspace, i::Integer, j::Integer) =
    getindex(MW.A, i, j)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer) =
    setindex!(MW.A, x, i)
Base.@propagate_inbounds Base.setindex!(MW::MatrixWorkspace, x, i::Integer, j::Integer) =
    setindex!(MW.A, x, i, j)
# `copyto!` is not overloaded for MatrixWorkspace to avoid SparseArrays ambiguities.

function updated!(MW::MatrixWorkspace)
    MW.factorized = false
    MW.scaled = false
    MW.lu_synced = false
    MW.lapack_lu = false
    return MW
end
