# Exact integer linear algebra (BigInt HNF, integer kernel basis, lattice index)
# and a self-contained Bland-rule Simplex solver for strict cone feasibility.

"""
    column_hnf(A::AbstractMatrix{<:Integer}) -> (H::Matrix{BigInt}, U::Matrix{BigInt}, rank::Int)

Compute the column Hermite Normal Form of `A` over `BigInt`: `A * U == H` with
`U` unimodular. The first `rank` columns of `H` are linearly independent in
lower-echelon form with positive pivots, and the remaining columns of `U` form
a Z-basis of `ker_Z(A)`.
"""
function column_hnf(A::AbstractMatrix{<:Integer})::Tuple{Matrix{BigInt}, Matrix{BigInt}, Int}
    m, n = size(A)
    H = Matrix{BigInt}(undef, m, n)
    @inbounds for j in 1:n, i in 1:m
        H[i, j] = BigInt(A[i, j])
    end
    U = Matrix{BigInt}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        U[i, j] = i == j ? one(BigInt) : zero(BigInt)
    end

    r = 0
    for row in 1:m
        col = r + 1
        col > n && break

        piv = 0
        for j in col:n
            if !iszero(H[row, j])
                piv = j
                break
            end
        end
        piv == 0 && continue

        if piv != col
            swap_cols!(H, col, piv)
            swap_cols!(U, col, piv)
        end

        for j in (col + 1):n
            iszero(H[row, j]) && continue
            g, s, t = gcdx(H[row, col], H[row, j])
            a = div(H[row, col], g)
            b = div(H[row, j], g)
            unimodular_col_update!(H, col, j, s, t, -b, a)
            unimodular_col_update!(U, col, j, s, t, -b, a)
        end

        if H[row, col] < 0
            negate_col!(H, col)
            negate_col!(U, col)
        end

        piv_val = H[row, col]
        for j in 1:(col - 1)
            q = fld(H[row, j], piv_val)
            if !iszero(q)
                sub_col_mul!(H, j, col, q)
                sub_col_mul!(U, j, col, q)
            end
        end

        r = col
    end

    return H, U, r
end

function swap_cols!(M::Matrix{BigInt}, j1::Int, j2::Int)::Nothing
    @inbounds for i in axes(M, 1)
        M[i, j1], M[i, j2] = M[i, j2], M[i, j1]
    end
    return nothing
end

function negate_col!(M::Matrix{BigInt}, j::Int)::Nothing
    @inbounds for i in axes(M, 1)
        M[i, j] = -M[i, j]
    end
    return nothing
end

function sub_col_mul!(M::Matrix{BigInt}, dst::Int, src::Int, q::BigInt)::Nothing
    @inbounds for i in axes(M, 1)
        M[i, dst] -= q * M[i, src]
    end
    return nothing
end

function unimodular_col_update!(
        M::Matrix{BigInt}, j1::Int, j2::Int,
        c11::BigInt, c21::BigInt, c12::BigInt, c22::BigInt,
    )::Nothing
    @inbounds for i in axes(M, 1)
        x1 = M[i, j1]
        x2 = M[i, j2]
        M[i, j1] = c11 * x1 + c21 * x2
        M[i, j2] = c12 * x1 + c22 * x2
    end
    return nothing
end

"""
    integer_kernel_basis(A::AbstractMatrix{<:Integer}) -> Matrix{BigInt}

Return a matrix whose columns form a Z-basis of `ker_Z(A)`.
"""
function integer_kernel_basis(A::AbstractMatrix{<:Integer})::Matrix{BigInt}
    _, U, r = column_hnf(A)
    n = size(A, 2)
    return U[:, (r + 1):n]
end

"""
    lattice_index(A::AbstractMatrix{<:Integer}) -> Int

Return the index `[Z^m : im_Z(A)]` when `A` has full row rank `m`, or `0`
when `rank(A) < m`.
"""
function lattice_index(A::AbstractMatrix{<:Integer})::Int
    m = size(A, 1)
    m == 0 && return 1
    H, _, r = column_hnf(A)
    r < m && return 0
    idx = one(BigInt)
    for i in 1:m
        idx *= H[i, i]
    end
    return Int(idx)
end

# ---------------------------------------------------------------------------
# Strict cone feasibility via Chebyshev-center LP on the L1 unit ball:
#   maximize    eps
#   subject to  -H_norm * w^+ + H_norm * w^- + eps * 1 <= 0
#               sum(w^+ + w^-) <= 1
#               w^+, w^-, eps >= 0
#
# The origin (w^+ = 0, w^- = 0, eps = 0) is always primal feasible with
# non-negative RHS, so no Phase I is required. Bland's rule prevents cycling.
# ---------------------------------------------------------------------------

function find_cone_interior_point(rows::Vector{Vector{Int}}, n::Int)::Tuple{Bool, Vector{Int}}
    p = length(rows)
    if p == 0
        return true, fill(-1, n)
    end

    # Variables: 1..n are w^+, (n+1)..2n are w^-, 2n+1 is eps,
    # (2n+2)..(2n+1+p+1) are slacks s_1..s_p, s_norm.
    n_dec = 2 * n + 1
    n_con = p + 1
    n_tot = n_dec + n_con

    # Tableau has n_con + 1 rows (last row is objective: maximize eps)
    # and n_tot + 1 columns (last column is RHS).
    T = zeros(Float64, n_con + 1, n_tot + 1)

    for i in 1:p
        row = rows[i]
        row_norm = 0.0
        @inbounds for j in 1:n
            row_norm += abs(Float64(row[j]))
        end
        row_norm == 0.0 && return false, Int[]
        inv_norm = 1.0 / row_norm
        @inbounds for j in 1:n
            v = Float64(row[j]) * inv_norm
            T[i, j] = -v
            T[i, n + j] = v
        end
        T[i, n_dec] = 1.0
        T[i, n_dec + i] = 1.0
        T[i, end] = 0.0
    end

    # L1-ball constraint: sum(w^+ + w^-) + s_norm = 1
    @inbounds for j in 1:(2 * n)
        T[n_con, j] = 1.0
    end
    T[n_con, n_dec + n_con] = 1.0
    T[n_con, end] = 1.0

    # Objective row: minimize -eps  <=>  maximize eps (reduced cost of eps is -1)
    T[end, n_dec] = -1.0

    basis = collect((n_dec + 1):n_tot)
    tol = 1.0e-11
    max_iter = 200 * (n_con + n_dec)

    for _ in 1:max_iter
        # Bland's rule: first column with reduced cost < -tol
        enter = 0
        @inbounds for col in 1:n_tot
            if T[end, col] < -tol
                enter = col
                break
            end
        end
        enter == 0 && break

        # Minimum ratio test with Bland's tie-breaking on basis index
        leave = 0
        best_ratio = Inf
        @inbounds for row in 1:n_con
            a = T[row, enter]
            if a > tol
                ratio = T[row, end] / a
                if ratio < best_ratio - tol ||
                        (abs(ratio - best_ratio) <= tol && (leave == 0 || basis[row] < basis[leave]))
                    best_ratio = ratio
                    leave = row
                end
            end
        end
        leave == 0 && break

        # Pivot on (leave, enter)
        piv = T[leave, enter]
        inv_piv = 1.0 / piv
        @inbounds for col in 1:(n_tot + 1)
            T[leave, col] *= inv_piv
        end
        T[leave, enter] = 1.0
        @inbounds for row in 1:(n_con + 1)
            row == leave && continue
            f = T[row, enter]
            iszero(f) && continue
            for col in 1:(n_tot + 1)
                T[row, col] -= f * T[leave, col]
            end
            T[row, enter] = 0.0
        end
        basis[leave] = enter
    end

    eps_val = T[end, end]
    if !(isfinite(eps_val) && eps_val > 1.0e-9)
        return false, Int[]
    end

    # Extract primal solution w = w^+ - w^-
    sol = zeros(Float64, n_tot)
    @inbounds for row in 1:n_con
        sol[basis[row]] = T[row, end]
    end
    wf = Vector{Float64}(undef, n)
    @inbounds for j in 1:n
        wf[j] = sol[j] - sol[n + j]
    end

    w_int = certify_integer_interior(wf, rows)
    if isempty(w_int)
        return false, Int[]
    end
    return true, w_int
end

function is_strict_interior(w::Vector{Int}, rows::Vector{Vector{Int}})::Bool
    for r in rows
        s = 0
        @inbounds for j in eachindex(w)
            s += r[j] * w[j]
        end
        s > 0 || return false
    end
    return true
end

function reduce_primitive!(w::Vector{Int})::Vector{Int}
    g = 0
    for x in w
        g = gcd(g, abs(x))
    end
    if g > 1
        @inbounds for i in eachindex(w)
            w[i] = div(w[i], g)
        end
    end
    return w
end

function certify_integer_interior(wf::Vector{Float64}, rows::Vector{Vector{Int}})::Vector{Int}
    n = length(wf)
    all(isfinite, wf) || return Int[]
    max_abs = maximum(abs, wf)
    (isfinite(max_abs) && max_abs > 0.0) || return Int[]
    wn = wf ./ max_abs

    w = Vector{Int}(undef, n)
    for scale in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 32, 64, 128, 256, 1024, 4096, 16384)
        @inbounds for j in 1:n
            w[j] = round(Int, wn[j] * scale)
        end
        if is_strict_interior(w, rows)
            return reduce_primitive!(copy(w))
        end
    end

    # Fallback: rationalize each coordinate and clear denominators
    rats = Vector{Rational{Int}}(undef, n)
    denom = one(BigInt)
    for j in 1:n
        q = rationalize(Int, wn[j]; tol = 1.0e-7)
        rats[j] = q
        denom = lcm(denom, BigInt(denominator(q)))
    end
    w_big = Vector{BigInt}(undef, n)
    g = zero(BigInt)
    for j in 1:n
        q = rats[j]
        val = BigInt(numerator(q)) * div(denom, BigInt(denominator(q)))
        w_big[j] = val
        g = gcd(g, abs(val))
    end
    if g > 1
        for j in 1:n
            w_big[j] = div(w_big[j], g)
        end
    end
    lim = BigInt(typemax(Int) ÷ 4)
    fits = true
    for j in 1:n
        if abs(w_big[j]) > lim
            fits = false
            break
        end
    end
    if fits
        w_cand = Vector{Int}(undef, n)
        for j in 1:n
            w_cand[j] = Int(w_big[j])
        end
        if is_strict_interior(w_cand, rows)
            return w_cand
        end
    end
    return Int[]
end
