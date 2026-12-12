struct BinomialSystemSolver
    A::Matrix{Int32}
    b::Vector{ComplexF64}
    H::Matrix{Int64}
    U::Matrix{Int64}
    # Entries are reassigned wholesale, never mutated via GMP in place.
    H_big::Matrix{BigInt}
    U_big::Matrix{BigInt}
    γ::Vector{Float64}
    μ::Vector{Float64}
    Aᵀ::Matrix{Float64}
    μ_df64::Vector{DoubleF64}
    αs::Vector{DoubleF64}
    unit_roots_table::Matrix{Int32}
end

function BinomialSystemSolver(n::Int; max_d_hat::Int = 1)
    A = zeros(Int32, n, n)
    b = zeros(ComplexF64, n)
    H = zeros(Int64, n, n)
    U = zeros(Int64, n, n)
    H_big = [big(0) for _ in 1:n, _ in 1:n]
    U_big = [big(0) for _ in 1:n, _ in 1:n]
    γ = zeros(Float64, n)
    μ = zeros(Float64, n)
    Aᵀ = zeros(Float64, n, n)
    μ_df64 = zeros(DoubleF64, n)
    αs = zeros(DoubleF64, n)
    unit_roots_table = zeros(Int32, n, max_d_hat)
    return BinomialSystemSolver(
        A, b, H, U, H_big, U_big, γ, μ, Aᵀ, μ_df64, αs, unit_roots_table,
    )
end

# `X` is never resized: the caller allocates at least `n × |det(A)|`.
function solve_binomial!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        cell::MixedSubdivisions.MixedCell,
    )::Int
    init_binomial!(BSS, support, coeffs, cell)
    return solve_binomial_core!(X, BSS)
end

function solve_binomial!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        A::Matrix{Int32},
        b::Vector{ComplexF64},
    )::Int
    copyto!(BSS.A, A)
    copyto!(BSS.b, b)
    return solve_binomial_core!(X, BSS)
end

function solve_binomial_core!(X::Matrix{ComplexF64}, BSS::BinomialSystemSolver)::Int
    d_hat = try
        hnf!(BSS.H, BSS.U, BSS.A)
        d = solve_from_hnf!(X, BSS, BSS.H, BSS.U)
        validate_result(X, BSS, d) && return d
        hnf_big!(BSS.H_big, BSS.U_big, BSS.A)
        solve_from_hnf!(X, BSS, BSS.H_big, BSS.U_big)
    catch e
        e isa OverflowError || rethrow(e)
        hnf_big!(BSS.H_big, BSS.U_big, BSS.A)
        solve_from_hnf!(X, BSS, BSS.H_big, BSS.U_big)
    end
    validate_result(X, BSS, d_hat) || error(
        "Binomial start-system solver failed to validate solutions in BigInt/BigFloat precision.",
    )
    return d_hat
end

function solve_from_hnf!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{Int64},
        U::Matrix{Int64},
    )::Int
    d_hat = d_hat_from_diagonal(H)
    fill_unit_roots_table!(BSS, H, d_hat)
    compute_angular_part!(X, BSS, H, U, d_hat)
    compute_magnitude!(X, BSS, d_hat)
    return d_hat
end

function solve_from_hnf!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{BigInt},
        U::Matrix{BigInt},
    )::Int
    d_hat = d_hat_from_diagonal(H)
    fill_unit_roots_table!(BSS, H, d_hat)
    compute_angular_part!(X, BSS, H, U, d_hat)
    compute_magnitude!(X, BSS, d_hat)
    return d_hat
end

function d_hat_from_diagonal(H::Union{Matrix{Int64}, Matrix{BigInt}})::Int
    d_hat = 1
    @inbounds for i in 1:size(H, 1)
        d_hat = Base.checked_mul(d_hat, Int(H[i, i]))
    end
    return d_hat
end

function validate_result(
        X::Matrix{ComplexF64}, BSS::BinomialSystemSolver, d_hat::Int,
    )::Bool
    A = BSS.A
    b = BSS.b
    n = size(A, 1)
    @inbounds for k in 1:d_hat, j in 1:n
        r = complex(1.0)
        for i in 1:n
            aij = A[i, j]
            if aij < 0
                r /= X[i, k]^(-Int(aij))
            elseif aij > 0
                r *= X[i, k]^Int(aij)
            end
        end
        r -= b[j]
        if !(fast_abs(r) <= max(fast_abs(b[j]) * 1.0e-8, 1.0e-8))
            return false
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

checked_mul_int(x::Int64, y::Int64)::Int64 = Base.checked_mul(x, y)
checked_add_int(x::Int64, y::Int64)::Int64 = Base.checked_add(x, y)

# Hermite normal form (Kannan-Bachem 1979).
function hnf!(H::Matrix{Int64}, U::Matrix{Int64}, A::Matrix{Int32})::Nothing
    n = size(A, 1)
    copyto!(H, A)

    fill!(U, 0)
    @inbounds for i in 1:n
        U[i, i] = one(Int64)
    end

    @inbounds for i in 1:(n - 1)
        ii = i + 1
        for j in 1:i
            if !iszero(H[j, j]) || !iszero(H[j, ii])
                r, p, q = gcdx(H[j, j], H[j, ii])
                d_j = -(H[j, ii] ÷ r)
                d_ii = H[j, j] ÷ r
                for k in 1:n
                    h_kj, h_kii = H[k, j], H[k, ii]
                    H[k, j] = checked_add_int(checked_mul_int(h_kj, p), checked_mul_int(h_kii, q))
                    H[k, ii] =
                        checked_add_int(checked_mul_int(h_kj, d_j), checked_mul_int(h_kii, d_ii))

                    u_kj, u_kii = U[k, j], U[k, ii]
                    U[k, j] = checked_add_int(checked_mul_int(u_kj, p), checked_mul_int(u_kii, q))
                    U[k, ii] =
                        checked_add_int(checked_mul_int(u_kj, d_j), checked_mul_int(u_kii, d_ii))
                end
            end
            if j > 1
                reduce_off_diagonal!(H, U, j)
            end
        end
        reduce_off_diagonal!(H, U, ii)
    end

    if n == 1
        if H[1, 1] < 0
            H[1, 1] = -H[1, 1]
            U[1, 1] = -U[1, 1]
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

    @inbounds for i in 1:(n - 1)
        ii = i + 1
        for j in 1:i
            if !iszero(H[j, j]) || !iszero(H[j, ii])
                r, p, q = gcdx(H[j, j], H[j, ii])
                d_j = -(H[j, ii] ÷ r)
                d_ii = H[j, j] ÷ r
                for k in 1:n
                    h_kj, h_kii = H[k, j], H[k, ii]
                    H[k, j] = h_kj * p + h_kii * q
                    H[k, ii] = h_kj * d_j + h_kii * d_ii

                    u_kj, u_kii = U[k, j], U[k, ii]
                    U[k, j] = u_kj * p + u_kii * q
                    U[k, ii] = u_kj * d_j + u_kii * d_ii
                end
            end
            if j > 1
                reduce_off_diagonal_big!(H, U, j)
            end
        end
        reduce_off_diagonal_big!(H, U, ii)
    end

    if n == 1
        if H[1, 1] < 0
            H[1, 1] = -H[1, 1]
            U[1, 1] = -U[1, 1]
        end
    end

    return nothing
end

@inline function reduce_off_diagonal_big!(
        H::Matrix{BigInt}, U::Matrix{BigInt}, k::Int,
    )::Nothing
    n = size(H, 1)
    @inbounds if H[k, k] < 0
        for i in 1:n
            H[i, k] = -H[i, k]
            U[i, k] = -U[i, k]
        end
    end
    @inbounds for z in 1:(k - 1)
        if !iszero(H[z, z])
            r = -cld(H[k, z], H[z, z])
            for i in 1:n
                U[i, z] = U[i, z] + r * U[i, k]
                H[i, z] = H[i, z] + r * H[i, k]
            end
        end
    end
    return nothing
end

ceil_div(x::Int64, y::Int64)::Int64 = cld(x, y)

@inline function reduce_off_diagonal!(H::Matrix{Int64}, U::Matrix{Int64}, k::Int)::Nothing
    n = size(H, 1)
    @inbounds if H[k, k] < 0
        for i in 1:n
            H[i, k] = -H[i, k]
            U[i, k] = -U[i, k]
        end
    end
    @inbounds for z in 1:(k - 1)
        if !iszero(H[z, z])
            r = -ceil_div(H[k, z], H[z, z])
            for i in 1:n
                U[i, z] = checked_add_int(U[i, z], checked_mul_int(r, U[i, k]))
                H[i, z] = checked_add_int(H[i, z], checked_mul_int(r, H[i, k]))
            end
        end
    end
    return nothing
end

function fill_unit_roots_table!(
        BSS::BinomialSystemSolver,
        H::Union{Matrix{Int64}, Matrix{BigInt}},
        d_hat::Int,
    )::Nothing
    n = size(H, 1)

    if size(BSS.unit_roots_table, 2) < d_hat
        throw(
            DimensionMismatch(
                "unit_roots_table has $(size(BSS.unit_roots_table, 2)) columns but needs $d_hat",
            )
        )
    end

    d = d_hat
    e = 1
    @inbounds for i in 1:n
        dᵢ = Int(H[i, i])
        d = d ÷ dᵢ
        k = 1
        for _ in 1:e, j in 0:(dᵢ - 1), _ in 1:d
            BSS.unit_roots_table[i, k] = Int32(j)
            k += 1
        end
        e *= dᵢ
    end
    return nothing
end

function compute_angular_part!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{Int64},
        U::Matrix{Int64},
        d_hat::Int,
    )::Nothing
    b = BSS.b
    γ = BSS.γ
    μ_df64 = BSS.μ_df64
    αs = BSS.αs
    unit_roots_table = BSS.unit_roots_table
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

    @inbounds for i in 1:d_hat, j in n:-1:1
        α = (μ_df64[j] + DoubleF64(Int(unit_roots_table[j, i]))) / DoubleF64(Int(H[j, j]))
        α = α - 2 * round(DoubleF64(0.5) * α, RoundNearest)
        for k in n:-1:(j + 1)
            αk = (αs[k] * DoubleF64(Int(H[k, j]))) / DoubleF64(Int(H[j, j]))
            αk = αk - 2 * round(DoubleF64(0.5) * αk, RoundNearest)
            α = α - αk
        end
        α = rem(α, DoubleF64(2.0), RoundNearest)
        # sinpi and cospi rather than cis(2π * α) for accuracy.
        α_f64 = Float64(α)
        X[j, i] = complex(cospi(2.0 * α_f64), sinpi(2.0 * α_f64))
        αs[j] = α
    end

    return nothing
end

# Working precision scales with the bit size of the HNF entries.
function compute_angular_part!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        H::Matrix{BigInt},
        U::Matrix{BigInt},
        d_hat::Int,
    )::Nothing
    b = BSS.b
    unit_roots_table = BSS.unit_roots_table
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

        @inbounds for i in 1:d_hat, j in n:-1:1
            α = (μ[j] + Int(unit_roots_table[j, i])) / H[j, j]
            for k in n:-1:(j + 1)
                αk = (αs[k] * H[k, j]) / H[j, j]
                α -= αk
                if α < -1 || α > 1
                    α = rem(α, two, RoundNearest)
                end
            end
            α = rem(α, two, RoundNearest)
            α_f64 = Float64(α)
            X[j, i] = complex(cospi(2.0 * α_f64), sinpi(2.0 * α_f64))
            αs[j] = α
        end
    end

    return nothing
end

function compute_magnitude!(
        X::Matrix{ComplexF64},
        BSS::BinomialSystemSolver,
        d_hat::Int,
    )::Nothing
    A = BSS.A
    Aᵀ = BSS.Aᵀ
    b = BSS.b
    μ = BSS.μ
    n = size(A, 1)

    @inbounds for i in 1:n
        μ[i] = log(fast_abs(b[i]))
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
