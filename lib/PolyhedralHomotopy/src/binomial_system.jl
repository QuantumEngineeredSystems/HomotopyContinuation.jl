mutable struct BinomialSystemSolver
    const A::Matrix{Int32}
    const b::Vector{ComplexF64}
    const H::Matrix{Int64}
    const U::Matrix{Int64}
    # Allocated lazily on the rare BigInt fallback; entries are reassigned wholesale.
    H_big::Matrix{BigInt}
    U_big::Matrix{BigInt}
    const γ::Vector{Float64}
    const μ::Vector{Float64}
    const Aᵀ::Matrix{Float64}
    const μ_df64::Vector{DoubleF64}
    const αs::Vector{DoubleF64}
    const inv_H_diag::Vector{DoubleF64}
    const digits::Vector{Int}
    const val_rows::Vector{Int}
    const val_exps::Vector{Int32}
end

function BinomialSystemSolver(n::Int; max_d_hat::Int = 1)
    A = zeros(Int32, n, n)
    b = zeros(ComplexF64, n)
    H = zeros(Int64, n, n)
    U = zeros(Int64, n, n)
    H_big = Matrix{BigInt}(undef, 0, 0)
    U_big = Matrix{BigInt}(undef, 0, 0)
    γ = zeros(Float64, n)
    μ = zeros(Float64, n)
    Aᵀ = zeros(Float64, n, n)
    μ_df64 = zeros(DoubleF64, n)
    αs = zeros(DoubleF64, n)
    inv_H_diag = zeros(DoubleF64, n)
    digits = zeros(Int, n)
    val_rows = Vector{Int}(undef, n)
    val_exps = Vector{Int32}(undef, n)
    return BinomialSystemSolver(
        A, b, H, U, H_big, U_big, γ, μ, Aᵀ, μ_df64, αs, inv_H_diag,
        digits, val_rows, val_exps,
    )
end

function ensure_big_buffers!(BSS::BinomialSystemSolver)::Nothing
    n = size(BSS.A, 1)
    if size(BSS.H_big, 1) != n
        BSS.H_big = [big(0) for _ in 1:n, _ in 1:n]
        BSS.U_big = [big(0) for _ in 1:n, _ in 1:n]
    end
    return nothing
end

# `X` is never resized: the caller allocates at least `n × |det(A)|`.
function solve_binomial!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        cell::MixedSubdivisions.MixedCell,
    )::Int
    init_binomial!(BSS, support, coeffs, cell)
    return solve_binomial_core!(X, BSS)
end

function solve_binomial!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        A::Matrix{Int32},
        b::Vector{ComplexF64},
    )::Int
    copyto!(BSS.A, A)
    copyto!(BSS.b, b)
    return solve_binomial_core!(X, BSS)
end

function solve_binomial_core!(X::AbstractMatrix{ComplexF64}, BSS::BinomialSystemSolver)::Int
    d_hat = try
        hnf!(BSS.H, BSS.U, BSS.A)
        d = solve_from_hnf!(X, BSS, BSS.H, BSS.U)
        validate_result(X, BSS, d) && return d
        ensure_big_buffers!(BSS)
        hnf_big!(BSS.H_big, BSS.U_big, BSS.A)
        solve_from_hnf!(X, BSS, BSS.H_big, BSS.U_big)
    catch e
        e isa OverflowError || rethrow(e)
        ensure_big_buffers!(BSS)
        hnf_big!(BSS.H_big, BSS.U_big, BSS.A)
        solve_from_hnf!(X, BSS, BSS.H_big, BSS.U_big)
    end
    validate_result(X, BSS, d_hat) || error(
        "Binomial start-system solver failed to validate solutions in BigInt/BigFloat precision.",
    )
    return d_hat
end

function solve_from_hnf!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{Int64},
        U::Matrix{Int64},
    )::Int
    d_hat = d_hat_from_diagonal(H)
    compute_angular_part!(X, BSS, H, U, d_hat)
    compute_magnitude!(X, BSS, d_hat)
    return d_hat
end

function solve_from_hnf!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{BigInt},
        U::Matrix{BigInt},
    )::Int
    d_hat = d_hat_from_diagonal(H)
    compute_angular_part!(X, BSS, H, U, d_hat)
    compute_magnitude!(X, BSS, d_hat)
    return d_hat
end

function d_hat_from_diagonal(H::Union{Matrix{Int64}, Matrix{BigInt}})::Int
    d_hat = 1
    @inbounds for i in 1:size(H, 1)
        d_hat = checked_mul(d_hat, Int(H[i, i]))
    end
    return d_hat
end

function validate_entry_sequential(
        X::AbstractMatrix{ComplexF64}, rows::Vector{Int}, exps::Vector{Int32}, nnz::Int,
        bj::ComplexF64, tol::Float64, k::Int,
    )::Bool
    r = complex(1.0)
    @inbounds for idx in 1:nnz
        aij = exps[idx]
        z = X[rows[idx], k]
        if aij < 0
            r /= z^(-Int(aij))
        else
            r *= z^Int(aij)
        end
    end
    return abs(r - bj) <= tol
end

function validate_result(
        X::AbstractMatrix{ComplexF64}, BSS::BinomialSystemSolver, d_hat::Int,
    )::Bool
    A = BSS.A
    b = BSS.b
    rows = BSS.val_rows
    exps = BSS.val_exps
    n = size(A, 1)
    @inbounds for j in 1:n
        nnz = 0
        for i in 1:n
            aij = A[i, j]
            if aij != Int32(0)
                nnz += 1
                rows[nnz] = i
                exps[nnz] = aij
            end
        end
        bj = b[j]
        tol = max(abs(bj) * 1.0e-8, 1.0e-8)
        for k in 1:d_hat
            num = complex(1.0)
            den = complex(1.0)
            for idx in 1:nnz
                e = exps[idx]
                z = X[rows[idx], k]
                if e == Int32(1)
                    num *= z
                elseif e == Int32(-1)
                    den *= z
                elseif e == Int32(2)
                    num *= z * z
                elseif e == Int32(-2)
                    den *= z * z
                elseif e > Int32(0)
                    num *= z^Int(e)
                else
                    den *= z^(-Int(e))
                end
            end
            den_abs = abs(den)
            rhs = tol * den_abs
            if isfinite(num) && isfinite(den) && den_abs > 0.0 && isfinite(rhs)
                abs(num - bj * den) <= rhs || return false
            else
                validate_entry_sequential(X, rows, exps, nnz, bj, tol, k) || return false
            end
        end
    end
    return true
end

function init_binomial!(
        BSS::BinomialSystemSolver,
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        cell::MixedSubdivisions.MixedCell,
    )::Nothing
    n = size(BSS.A, 1)
    @inbounds for (i, (aᵢ, bᵢ)) in enumerate(cell.indices)
        for j in 1:n
            BSS.A[j, i] = support[i][j, aᵢ] - support[i][j, bᵢ]
        end
        BSS.b[i] = -coeffs[i][bᵢ] / coeffs[i][aᵢ]
    end
    return nothing
end

@inline checked_mul_int(x::Int64, y::Int64)::Int64 = checked_mul(x, y)
@inline checked_add_int(x::Int64, y::Int64)::Int64 = checked_add(x, y)
@inline checked_sub_int(x::Int64, y::Int64)::Int64 = checked_sub(x, y)
@inline checked_neg_int(x::Int64)::Int64 =
    x == typemin(Int64) ? throw(OverflowError("checked_neg overflow")) : -x
@inline checked_abs_int(x::Int64)::Int64 =
    x == typemin(Int64) ? throw(OverflowError("checked_abs overflow")) : abs(x)
@inline function checked_round_div(x::Int64, y::Int64)::Int64
    (y == -1 && x == typemin(Int64)) && throw(OverflowError("checked_div overflow"))
    return div(x, y, RoundNearest)
end

# Pivot-selected O(n^3) lower-triangular column Hermite normal form `H = A * U`:
# choosing the smallest nonzero pivot in row `r` with balanced nearest-integer
# reduction minimizes intermediate coefficient swell and reduces off-diagonals once per row.
function hnf!(H::Matrix{Int64}, U::Matrix{Int64}, A::Matrix{Int32})::Nothing
    n = size(A, 1)
    copyto!(H, A)

    fill!(U, 0)
    @inbounds for i in 1:n
        U[i, i] = one(Int64)
    end

    @inbounds for r in 1:n
        while true
            p = 0
            best = typemax(Int64)
            nz_right = false
            for c in r:n
                v = H[r, c]
                iszero(v) && continue
                c > r && (nz_right = true)
                av = checked_abs_int(v)
                if p == 0 || av < best
                    p = c
                    best = av
                end
            end
            (!nz_right || p == 0) && break

            if p != r
                for k in r:n
                    H[k, r], H[k, p] = H[k, p], H[k, r]
                end
                for k in 1:n
                    U[k, r], U[k, p] = U[k, p], U[k, r]
                end
            end

            piv = H[r, r]
            for c in (r + 1):n
                val = H[r, c]
                iszero(val) && continue
                q = checked_round_div(val, piv)
                iszero(q) && continue
                for k in r:n
                    H[k, c] = checked_sub_int(H[k, c], checked_mul_int(q, H[k, r]))
                end
                for k in 1:n
                    U[k, c] = checked_sub_int(U[k, c], checked_mul_int(q, U[k, r]))
                end
            end
        end

        if H[r, r] < 0
            for k in r:n
                H[k, r] = checked_neg_int(H[k, r])
            end
            for k in 1:n
                U[k, r] = checked_neg_int(U[k, r])
            end
        end
    end

    # Reduce columns right-to-left so each pivot column `k` already has bounded
    # subdiagonal entries before reducing columns `z < k`.
    @inbounds for z in (n - 1):-1:1
        for k in (z + 1):n
            h_kk = H[k, k]
            iszero(h_kk) && continue
            h_kz = H[k, z]
            (h_kz <= 0 && h_kz > -h_kk) && continue
            q = checked_neg_int(ceil_div(h_kz, h_kk))
            for i in k:n
                H[i, z] = checked_add_int(H[i, z], checked_mul_int(q, H[i, k]))
            end
            for i in 1:n
                U[i, z] = checked_add_int(U[i, z], checked_mul_int(q, U[i, k]))
            end
        end
    end

    return nothing
end

# Runs only when the Int64 path failed, so it allocates freely.
function hnf_big!(H::Matrix{BigInt}, U::Matrix{BigInt}, A::Matrix{Int32})::Nothing
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = big(A[i, j])
        U[i, j] = i == j ? big(1) : big(0)
    end

    @inbounds for r in 1:n
        while true
            p = 0
            best = big(0)
            nz_right = false
            for c in r:n
                v = H[r, c]
                iszero(v) && continue
                c > r && (nz_right = true)
                av = abs(v)
                if p == 0 || av < best
                    p = c
                    best = av
                end
            end
            (!nz_right || p == 0) && break

            if p != r
                for k in r:n
                    H[k, r], H[k, p] = H[k, p], H[k, r]
                end
                for k in 1:n
                    U[k, r], U[k, p] = U[k, p], U[k, r]
                end
            end

            piv = H[r, r]
            for c in (r + 1):n
                val = H[r, c]
                iszero(val) && continue
                q = div(val, piv, RoundNearest)
                iszero(q) && continue
                for k in r:n
                    H[k, c] = H[k, c] - q * H[k, r]
                end
                for k in 1:n
                    U[k, c] = U[k, c] - q * U[k, r]
                end
            end
        end

        if H[r, r] < 0
            for k in r:n
                H[k, r] = -H[k, r]
            end
            for k in 1:n
                U[k, r] = -U[k, r]
            end
        end
    end

    @inbounds for z in (n - 1):-1:1
        for k in (z + 1):n
            h_kk = H[k, k]
            iszero(h_kk) && continue
            h_kz = H[k, z]
            (h_kz <= 0 && h_kz > -h_kk) && continue
            q = -cld(h_kz, h_kk)
            for i in k:n
                H[i, z] = H[i, z] + q * H[i, k]
            end
            for i in 1:n
                U[i, z] = U[i, z] + q * U[i, k]
            end
        end
    end

    return nothing
end

ceil_div(x::Int64, y::Int64)::Int64 = cld(x, y)

@inline function advance_odometer!(
        digits::Vector{Int}, H::Union{Matrix{Int64}, Matrix{BigInt}}, n::Int,
    )::Nothing
    @inbounds for j in n:-1:1
        nxt = digits[j] + 1
        if nxt < H[j, j]
            digits[j] = nxt
            return nothing
        end
        digits[j] = 0
    end
    return nothing
end

function compute_angular_part!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{Int64},
        U::Matrix{Int64},
        d_hat::Int,
    )::Nothing
    b = BSS.b
    γ = BSS.γ
    μ_df64 = BSS.μ_df64
    αs = BSS.αs
    digits = BSS.digits
    n = size(H, 1)

    inv_2π = 1.0 / (2.0 * π)
    @inbounds for i in 1:n
        γ[i] = angle(b[i]) * inv_2π
    end

    @inbounds for j in 1:n
        μ_df64[j] = DoubleF64(0.0)
    end
    @inbounds for j in 1:n
        for i in 1:n
            μij = DoubleF64(U[i, j]) * DoubleF64(γ[i])
            # Reduced to [-1, 1] for numerical stability.
            μij = μij - 2 * round(DoubleF64(0.5) * μij, RoundNearest)
            μ_df64[j] = μ_df64[j] + μij
        end
        μ_df64[j] = rem(μ_df64[j], DoubleF64(2.0), RoundNearest)
    end

    inv_H_diag = BSS.inv_H_diag
    @inbounds for j in 1:n
        inv_H_diag[j] = inv(DoubleF64(Int(H[j, j])))
    end

    fill!(digits, 0)
    @inbounds for i in 1:d_hat
        for j in n:-1:1
            h_jj = H[j, j]
            if h_jj == 1
                α = μ_df64[j] + DoubleF64(digits[j])
                α = α - 2 * round(DoubleF64(0.5) * α, RoundNearest)
                for k in n:-1:(j + 1)
                    h_kj = H[k, j]
                    iszero(h_kj) && continue
                    αk = αs[k] * DoubleF64(h_kj)
                    αk = αk - 2 * round(DoubleF64(0.5) * αk, RoundNearest)
                    α = α - αk
                end
            else
                inv_hjj = inv_H_diag[j]
                α = (μ_df64[j] + DoubleF64(digits[j])) * inv_hjj
                α = α - 2 * round(DoubleF64(0.5) * α, RoundNearest)
                for k in n:-1:(j + 1)
                    h_kj = H[k, j]
                    iszero(h_kj) && continue
                    αk = (αs[k] * DoubleF64(h_kj)) * inv_hjj
                    αk = αk - 2 * round(DoubleF64(0.5) * αk, RoundNearest)
                    α = α - αk
                end
            end
            α = rem(α, DoubleF64(2.0), RoundNearest)
            # sincospi rather than cis(2π * α) for accuracy.
            s, c = sincospi(2.0 * Float64(α))
            X[j, i] = complex(c, s)
            αs[j] = α
        end
        i < d_hat && advance_odometer!(digits, H, n)
    end

    return nothing
end

# Working precision scales with the bit size of the HNF entries.
function compute_angular_part!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{BigInt},
        U::Matrix{BigInt},
        d_hat::Int,
    )::Nothing
    b = BSS.b
    digits = BSS.digits
    n = size(H, 1)

    p = 1
    for j in 1:n, i in 1:n
        p = max(p, ndigits(H[i, j]; base = 2), ndigits(U[i, j]; base = 2))
    end
    prec = max(32 * cld(p + 53, 32), 64)

    setprecision(BigFloat, prec) do
        two_π = 2 * BigFloat(π)
        γ_big = [atan(BigFloat(imag(b[i])), BigFloat(real(b[i]))) / two_π for i in 1:n]
        μ = [BigFloat(0.0) for _ in 1:n]
        αs = [BigFloat(0.0) for _ in 1:n]
        two = BigFloat(2.0)
        @inbounds for j in 1:n
            for i in 1:n
                μij = γ_big[i] * U[i, j]
                if μij < -1 || μij > 1
                    μij = rem(μij, two, RoundNearest)
                end
                μ[j] += μij
            end
            μ[j] = rem(μ[j], two, RoundNearest)
        end

        fill!(digits, 0)
        @inbounds for i in 1:d_hat
            for j in n:-1:1
                h_jj = H[j, j]
                α = (μ[j] + digits[j]) / h_jj
                for k in n:-1:(j + 1)
                    h_kj = H[k, j]
                    iszero(h_kj) && continue
                    αk = (αs[k] * h_kj) / h_jj
                    α -= αk
                    if α < -1 || α > 1
                        α = rem(α, two, RoundNearest)
                    end
                end
                α = rem(α, two, RoundNearest)
                s, c = sincospi(2.0 * Float64(α))
                X[j, i] = complex(c, s)
                αs[j] = α
            end
            i < d_hat && advance_odometer!(digits, H, n)
        end
    end

    return nothing
end

function compute_magnitude!(
        X::AbstractMatrix{ComplexF64},
        BSS::BinomialSystemSolver,
        d_hat::Int,
    )::Nothing
    A = BSS.A
    Aᵀ = BSS.Aᵀ
    b = BSS.b
    μ = BSS.μ
    n = size(A, 1)

    @inbounds for i in 1:n
        μ[i] = log(abs(b[i]))
    end

    @inbounds for j in 1:n, i in 1:n
        Aᵀ[i, j] = Float64(A[j, i])
    end

    LA.ldiv!(LA.lu!(Aᵀ), μ)

    @inbounds for i in 1:n
        μ[i] = exp(μ[i])
    end

    @inbounds for j in 1:d_hat, i in 1:n
        X[i, j] *= μ[i]
    end

    return nothing
end
