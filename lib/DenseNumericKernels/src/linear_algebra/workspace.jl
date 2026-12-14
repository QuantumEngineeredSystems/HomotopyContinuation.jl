const LA = LinearAlgebra

const QRFact = LA.QR{ComplexF64, Matrix{ComplexF64}, Vector{ComplexF64}}

"""
    MatrixWorkspace(m::Integer, n::Integer)

Workspace for repeatedly solving a square (`m == n`) or overdetermined (`m > n`)
complex linear system `Ax = b`. Set the entries with `WS[i, j] = aᵢⱼ` or
`copyto!(WS, A)`, call [`updated!`](@ref) after changing them, and solve with
`LinearAlgebra.ldiv!(x, WS, b)`, which factorizes on first use: LU for square
systems and least squares by QR otherwise. `LinearAlgebra.cond(WS)` estimates
the condition number in the infinity norm.

The LU pivoting and triangular solves form squared magnitudes of pivots without
rescaling, so matrix entries should lie roughly between `1e-150` and `1e150` in
magnitude (well inside `sqrt(floatmin(Float64))` to `sqrt(floatmax(Float64))`).
Outside that band, rescale the system or apply [`skeel_row_scaling!`](@ref) and
[`apply_row_scaling!`](@ref) before factorizing.
"""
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
    const qr::QRFact
    const qr_re::Memory{Float64}
    const qr_im::Memory{Float64}
    const τ_re::Memory{Float64}
    const τ_im::Memory{Float64}
    const b_re::Memory{Float64}
    const b_im::Memory{Float64}
    const qr_inv::Memory{Float64}
    qr_all_inv_valid::Bool
    const row_scaling::FSVec{Float64}
    scaled::Bool
    const x̄::FSVec{ComplexDF64}
    const r::FSVec{ComplexF64}
    const r̄::FSVec{ComplexDF64}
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

    ipiv = zeros(Int64, m)
    lu = LA.LU{ComplexF64, FSMat{ComplexF64}, Vector{Int64}}(copy(A), ipiv, 0)
    sq_len = m == n ? n * n : 0
    vec_len = m == n ? n : 0
    x_vec_len = m == n ? 2 * n : 0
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

    r = FSVec{ComplexF64}(zeros(ComplexF64, m))
    r̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, m))
    x̄ = FSVec{ComplexDF64}(zeros(ComplexDF64, n))
    δx = FSVec{ComplexF64}(zeros(ComplexF64, n))
    inf_norm_est_work = FSVec{ComplexF64}(Vector{ComplexF64}(undef, n))
    inf_norm_est_rwork = FSVec{Float64}(Vector{Float64}(undef, n))

    return MatrixWorkspace(
        A, false, lu, lu_re, lu_im, x_re, x_im, inv_re, inv_im, false, false,
        qr, qr_re, qr_im, τ_re, τ_im, b_re, b_im, qr_inv, false,
        row_scaling, false,
        x̄, r, r̄, δx, inf_norm_est_work, inf_norm_est_rwork,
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

"""
    updated!(WS::MatrixWorkspace) -> WS

Mark the entries of `WS` as changed, so the next solve refactorizes.
"""
function updated!(MW::MatrixWorkspace)
    MW.factorized = false
    MW.scaled = false
    MW.lu_synced = false
    return MW
end
