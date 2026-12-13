# Pure-Julia Plucker coordinates and PBW SAGBI weight for Grassmannians Gr(k, m)
# (zero external dependencies: no Combinatorics).

function k_combinations(m::Int, k::Int)::Vector{Vector{Int}}
    (0 <= k <= m) || throw(ArgumentError("need 0 <= k <= m, got k = $k, m = $m."))
    res = Vector{Int}[]
    buf = Vector{Int}(undef, k)
    fill_combinations!(res, buf, 1, 1, m, k)
    return res
end

function fill_combinations!(
        res::Vector{Vector{Int}}, buf::Vector{Int}, pos::Int, start::Int, m::Int, k::Int,
    )::Nothing
    if pos > k
        push!(res, copy(buf))
        return nothing
    end
    limit = m - (k - pos)
    for i in start:limit
        buf[pos] = i
        fill_combinations!(res, buf, pos + 1, i + 1, m, k)
    end
    return nothing
end

# Exact symbolic determinant via Laplace expansion along the first row.
# For Grassmannian minors of size k x k with an identity block on the left,
# skipping zero entries makes this very fast and produces clean expressions.
function symbolic_det(M::AbstractMatrix{Expression})::Expression
    n = size(M, 1)
    n == 0 && return Expression(1)
    n == 1 && return M[1, 1]
    n == 2 && return M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]

    acc = Expression(0)
    first_term = true
    for j in 1:n
        entry = M[1, j]
        entry == Expression(0) && continue
        sub = Matrix{Expression}(undef, n - 1, n - 1)
        for r in 2:n
            c_out = 1
            for c in 1:n
                c == j && continue
                sub[r - 1, c_out] = M[r, c]
                c_out += 1
            end
        end
        minor = symbolic_det(sub)
        minor == Expression(0) && continue
        term = entry == Expression(1) ? minor : entry * minor
        if iseven(j)
            term = -term
        end
        if first_term
            acc = term
            first_term = false
        else
            acc = acc + term
        end
    end
    return acc
end

"""
    grassmannian_sagbi(k::Int, m::Int) -> (vars, basis, weight)

Construct the affine chart `[I_k | X]` of the complex Grassmannian `Gr(k, m)`
with `k * (m - k)` variables, its `binomial(m, k)` Plucker coordinates (maximal
minors), and the PBW weight vector `weight` realizing a SAGBI basis (under the
min-convention).
"""
function grassmannian_sagbi(k::Int, m::Int)::Tuple{Vector{Expression}, Vector{Expression}, Vector{Int}}
    (1 <= k < m) || throw(ArgumentError("need 1 <= k < m, got k = $k, m = $m."))
    d = m - k
    @var x[1:(k * d)]
    vars = Expression[x[i] for i in 1:(k * d)]

    M = Matrix{Expression}(undef, k, m)
    for i in 1:k, j in 1:k
        M[i, j] = i == j ? Expression(1) : Expression(0)
    end
    # Row i, column k + j gets x[(i - 1) * d + j]
    for i in 1:k, j in 1:d
        M[i, k + j] = vars[(i - 1) * d + j]
    end

    combos = k_combinations(m, k)
    plucker = Vector{Expression}(undef, length(combos))
    for (idx, cols) in enumerate(combos)
        plucker[idx] = expand(symbolic_det(@view M[:, cols]))
    end

    w = Int[i * (m - j + 1) for i in 0:(k - 1) for j in 1:d]
    return vars, plucker, w
end
