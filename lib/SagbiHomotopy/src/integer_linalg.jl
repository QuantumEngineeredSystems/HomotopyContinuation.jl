# Exact integer linear algebra (BigInt HNF, integer kernel basis, lattice index)
# and a self-contained Bland-rule Simplex solver for strict cone feasibility.

function column_hnf(
        A::AbstractMatrix{<:Integer},
    )::Tuple{Matrix{BigInt}, Matrix{BigInt}, Int}
    return column_hnf_impl(A, true)
end

function column_hnf_impl(
        A::AbstractMatrix{<:Integer}, compute_U::Bool,
    )::Tuple{Matrix{BigInt}, Matrix{BigInt}, Int}
    m, n = size(A)
    H = Matrix{BigInt}(undef, m, n)
    @inbounds for j in 1:n, i in 1:m
        a = A[i, j]
        H[i, j] = a isa BigInt ? Base.GMP.MPZ.set(a) : BigInt(a)
    end
    U = if compute_U
        Um = Matrix{BigInt}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            Um[i, j] = i == j ? one(BigInt) : zero(BigInt)
        end
        Um
    else
        Matrix{BigInt}(undef, 0, 0)
    end

    q_buf = BigInt()
    r_buf = BigInt()
    t1_buf = BigInt()
    t2_buf = BigInt()
    t3_buf = BigInt()
    t4_buf = BigInt()

    r = 0
    for row in 1:m
        col = r + 1
        col > n && break

        # Choose the smallest nonzero |H[row, j]| pivot (breaking immediately on ±1)
        # to minimize intermediate coefficient swell.
        piv = 0
        @inbounds for j in col:n
            v = H[row, j]
            iszero(v) && continue
            Base.GMP.MPZ.set!(t1_buf, v)
            v < 0 && Base.GMP.MPZ.neg!(t1_buf)
            if piv == 0 || Base.GMP.MPZ.cmp(t1_buf, t2_buf) < 0
                piv = j
                Base.GMP.MPZ.set!(t2_buf, t1_buf)
                if Base.GMP.MPZ.cmp_ui(t2_buf, UInt(1)) == 0
                    break
                end
            end
        end
        piv == 0 && continue

        if piv != col
            swap_cols!(H, col, piv)
            compute_U && swap_cols!(U, col, piv)
        end

        @inbounds for j in (col + 1):n
            iszero(H[row, j]) && continue
            # Fast path when H[row, col] divides H[row, j] exactly (no gcdx needed).
            Base.GMP.MPZ.tdiv_qr!(q_buf, r_buf, H[row, j], H[row, col])
            if iszero(r_buf)
                sub_col_mul!(H, j, col, q_buf, t1_buf)
                compute_U && sub_col_mul!(U, j, col, q_buf, t1_buf)
            else
                g, s, t = gcdx(H[row, col], H[row, j])
                a = div(H[row, col], g)
                b = div(H[row, j], g)
                neg_b = -b
                unimodular_col_update!(H, col, j, s, t, neg_b, a, t1_buf, t2_buf, t3_buf, t4_buf)
                compute_U && unimodular_col_update!(U, col, j, s, t, neg_b, a, t1_buf, t2_buf, t3_buf, t4_buf)
            end
        end

        if H[row, col] < 0
            negate_col!(H, col)
            compute_U && negate_col!(U, col)
        end

        piv_val = H[row, col]
        @inbounds for j in 1:(col - 1)
            iszero(H[row, j]) && continue
            Base.GMP.MPZ.fdiv_q!(q_buf, H[row, j], piv_val)
            if !iszero(q_buf)
                sub_col_mul!(H, j, col, q_buf, t1_buf)
                compute_U && sub_col_mul!(U, j, col, q_buf, t1_buf)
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
        Base.GMP.MPZ.neg!(M[i, j])
    end
    return nothing
end

function sub_col_mul!(
        M::Matrix{BigInt}, dst::Int, src::Int, q::BigInt, prod::BigInt,
    )::Nothing
    @inbounds for i in axes(M, 1)
        s = M[i, src]
        iszero(s) && continue
        Base.GMP.MPZ.mul!(prod, q, s)
        Base.GMP.MPZ.sub!(M[i, dst], prod)
    end
    return nothing
end

function unimodular_col_update!(
        M::Matrix{BigInt}, j1::Int, j2::Int,
        c11::BigInt, c21::BigInt, c12::BigInt, c22::BigInt,
        t1::BigInt, t2::BigInt, t3::BigInt, t4::BigInt,
    )::Nothing
    @inbounds for i in axes(M, 1)
        x1 = M[i, j1]
        x2 = M[i, j2]
        if iszero(x1) && iszero(x2)
            continue
        end
        Base.GMP.MPZ.mul!(t1, c11, x1)
        Base.GMP.MPZ.mul!(t2, c21, x2)
        Base.GMP.MPZ.add!(t1, t2)
        Base.GMP.MPZ.mul!(t3, c12, x1)
        Base.GMP.MPZ.mul!(t4, c22, x2)
        Base.GMP.MPZ.add!(t3, t4)
        Base.GMP.MPZ.set!(x1, t1)
        Base.GMP.MPZ.set!(x2, t3)
    end
    return nothing
end

function integer_kernel_basis(A::AbstractMatrix{<:Integer})::Matrix{BigInt}
    _, U, r = column_hnf(A)
    n = size(A, 2)
    return U[:, (r + 1):n]
end

function lattice_index(A::AbstractMatrix{<:Integer})::Int
    m = size(A, 1)
    m == 0 && return 1
    H, _, r = column_hnf_impl(A, false)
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
    nrows_T = n_con + 1
    ncols_T = n_tot + 1
    col_buf = Vector{Float64}(undef, nrows_T)
    use_bland = false
    stall_count = 0
    stall_limit = max(16, 2 * n_con)
    prev_obj = 0.0

    for _ in 1:max_iter
        # Dantzig pricing (most negative reduced cost) with Bland fallback on stagnation.
        enter = 0
        if use_bland
            @inbounds for col in 1:n_tot
                if T[nrows_T, col] < -tol
                    enter = col
                    break
                end
            end
        else
            best_rc = -tol
            @inbounds for col in 1:n_tot
                rc = T[nrows_T, col]
                if rc < best_rc
                    best_rc = rc
                    enter = col
                end
            end
        end
        enter == 0 && break

        # Minimum ratio test with Bland's tie-breaking on basis index
        leave = 0
        best_ratio = Inf
        @inbounds for row in 1:n_con
            a = T[row, enter]
            if a > tol
                ratio = T[row, ncols_T] / a
                if ratio < best_ratio - tol ||
                        (abs(ratio - best_ratio) <= tol && (leave == 0 || basis[row] < basis[leave]))
                    best_ratio = ratio
                    leave = row
                end
            end
        end
        leave == 0 && break

        # Column-major @simd pivot update skipping zero entries of the pivot row.
        @inbounds begin
            inv_piv = 1.0 / T[leave, enter]
            for r in 1:nrows_T
                col_buf[r] = T[r, enter]
            end
            for c in 1:ncols_T
                c == enter && continue
                t_lc = T[leave, c]
                if t_lc != 0.0
                    t_lc *= inv_piv
                    @simd for r in 1:nrows_T
                        T[r, c] -= col_buf[r] * t_lc
                    end
                    T[leave, c] = t_lc
                end
            end
            for r in 1:nrows_T
                T[r, enter] = 0.0
            end
            T[leave, enter] = 1.0
            basis[leave] = enter
        end

        if !use_bland
            cur_obj = T[nrows_T, ncols_T]
            if cur_obj > prev_obj + tol
                prev_obj = cur_obj
                stall_count = 0
            else
                stall_count += 1
                stall_count >= stall_limit && (use_bland = true)
            end
        end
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
