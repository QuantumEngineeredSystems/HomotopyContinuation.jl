# Exact SAGBI basis criterion (Robbiano-Sweedler / Sturmfels Theorem 11.4 via
# toric ideal Markov basis + multigraded subduction) and fast SAGBI weight
# detection via deduplicated shifted supports + Chebyshev-center LP backtracking.

"""
    SagbiWeightCode

Scoped status enum returned by [`return_code`](@ref) on a [`SagbiWeightResult`](@ref):
* `SagbiWeightCode.FOUND`: a finite SAGBI weight vector was found and verified.
* `SagbiWeightCode.NOT_FOUND`: no SAGBI weight vector was found within the search budget.
"""
@enumx SagbiWeightCode begin
    FOUND
    NOT_FOUND
end

"""
    SagbiWeightResult

Result of [`detect_sagbi_weight`](@ref): holds `code::SagbiWeightCode.T`
(`SagbiWeightCode.FOUND` or `SagbiWeightCode.NOT_FOUND`) and `weight::Vector{Int}`
(empty when `NOT_FOUND`).
"""
struct SagbiWeightResult
    code::SagbiWeightCode.T
    weight::Vector{Int}
end

return_code(r::SagbiWeightResult)::SagbiWeightCode.T = r.code

"""
    weight(r::SagbiWeightResult) -> Vector{Int}
    weight(r::SagbiResult) -> Vector{Int}

Return the detected or used integer SAGBI weight vector (empty when
`return_code(r) == SagbiWeightCode.NOT_FOUND`).
"""
weight(r::SagbiWeightResult)::Vector{Int} = r.weight

function Base.show(io::IO, r::SagbiWeightResult)
    if r.code == SagbiWeightCode.FOUND
        print(io, "SagbiWeightResult(FOUND, ", r.weight, ")")
    else
        print(io, "SagbiWeightResult(NOT_FOUND)")
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Sparse polynomial representation for exact / numeric subduction
# ---------------------------------------------------------------------------

struct SparsePoly{C <: Number}
    terms::Dict{Vector{Int}, C}
end

function poly_zero(::Type{C}) where {C <: Number}
    return SparsePoly{C}(Dict{Vector{Int}, C}())
end

function poly_one(::Type{C}, n::Int) where {C <: Number}
    return SparsePoly{C}(Dict{Vector{Int}, C}(zeros(Int, n) => one(C)))
end

function poly_add!(
        a::SparsePoly{C}, b::SparsePoly{C}, scale::C, tol::Float64,
    )::SparsePoly{C} where {C <: Number}
    for (exp, c) in b.terms
        val = get(a.terms, exp, zero(C)) + scale * c
        if is_poly_zero(val, tol)
            delete!(a.terms, exp)
        else
            a.terms[exp] = val
        end
    end
    return a
end

is_poly_zero(x::Rational{BigInt}, ::Float64)::Bool = iszero(x)
is_poly_zero(x::ComplexF64, tol::Float64)::Bool = abs(x) <= tol

function poly_mul(a::SparsePoly{C}, b::SparsePoly{C}, tol::Float64)::SparsePoly{C} where {C <: Number}
    out = Dict{Vector{Int}, C}()
    for (ea, ca) in a.terms
        for (eb, cb) in b.terms
            e = ea .+ eb
            val = get(out, e, zero(C)) + ca * cb
            if is_poly_zero(val, tol)
                delete!(out, e)
            else
                out[e] = val
            end
        end
    end
    return SparsePoly{C}(out)
end

function poly_pow(p::SparsePoly{C}, k::Int, n::Int, tol::Float64)::SparsePoly{C} where {C <: Number}
    k == 0 && return poly_one(C, n)
    k == 1 && return SparsePoly{C}(copy(p.terms))
    acc = poly_one(C, n)
    base = p
    e = k
    while e > 0
        if isodd(e)
            acc = poly_mul(acc, base, tol)
        end
        e >>= 1
        if e > 0
            base = poly_mul(base, base, tol)
        end
    end
    return acc
end

function poly_monomial_product(
        polys::Vector{SparsePoly{C}}, exps::Vector{Int}, n::Int, tol::Float64,
    )::SparsePoly{C} where {C <: Number}
    acc = poly_one(C, n)
    for i in eachindex(exps)
        e = exps[i]
        e == 0 && continue
        acc = poly_mul(acc, poly_pow(polys[i], e, n, tol), tol)
    end
    return acc
end

function try_rationalize_exact(c::ComplexF64)::Tuple{Bool, Rational{BigInt}}
    (isfinite(c) && abs(imag(c)) <= 1.0e-12) || return false, zero(Rational{BigInt})
    r = real(c)
    if abs(r - round(r)) <= 1.0e-12 && abs(r) <= 1.0e15
        return true, Rational{BigInt}(round(Int64, r))
    end
    q = rationalize(Int64, r; tol = 1.0e-12)
    if abs(r - Float64(q)) <= 1.0e-12 && denominator(q) <= 10^6
        return true, Rational{BigInt}(numerator(q), denominator(q))
    end
    return false, zero(Rational{BigInt})
end

function build_rational_polys(
        flat_E::Vector{Matrix{Int32}}, flat_C::Vector{Vector{ComplexF64}},
    )::Tuple{Bool, Vector{SparsePoly{Rational{BigInt}}}}
    polys = Vector{SparsePoly{Rational{BigInt}}}(undef, length(flat_E))
    for i in eachindex(flat_E)
        E = flat_E[i]
        ci = flat_C[i]
        d = Dict{Vector{Int}, Rational{BigInt}}()
        for j in axes(E, 2)
            ok, q = try_rationalize_exact(ci[j])
            ok || return false, SparsePoly{Rational{BigInt}}[]
            iszero(q) && continue
            d[Int.(E[:, j])] = q
        end
        polys[i] = SparsePoly{Rational{BigInt}}(d)
    end
    return true, polys
end

function build_complex_polys(
        flat_E::Vector{Matrix{Int32}}, flat_C::Vector{Vector{ComplexF64}},
    )::Tuple{Vector{SparsePoly{ComplexF64}}, Float64}
    polys = Vector{SparsePoly{ComplexF64}}(undef, length(flat_E))
    max_c = 1.0
    for i in eachindex(flat_E)
        E = flat_E[i]
        ci = flat_C[i]
        d = Dict{Vector{Int}, ComplexF64}()
        for j in axes(E, 2)
            iszero(ci[j]) && continue
            max_c = max(max_c, abs(ci[j]))
            d[Int.(E[:, j])] = ci[j]
        end
        polys[i] = SparsePoly{ComplexF64}(d)
    end
    return polys, 1.0e-9 * max_c
end

# ---------------------------------------------------------------------------
# Multigraded leading-exponent representation search for subduction:
# Find e in Z_{>=0}^K such that sum_{j in block r} e[j] == degs[r] for all r
# and sum_i e[i] * alpha[i] == target.
# ---------------------------------------------------------------------------

function find_leading_factorization(
        target::Vector{Int},
        degs::Vector{Int},
        block_ranges::Vector{UnitRange{Int}},
        alphas::Vector{Vector{Int}},
        n::Int,
        K::Int,
    )::Tuple{Bool, Vector{Int}}
    e = zeros(Int, K)
    rem = copy(target)
    ok = search_block!(e, rem, 1, degs, block_ranges, alphas, n)
    return ok, e
end

function search_block!(
        e::Vector{Int},
        rem::Vector{Int},
        r::Int,
        degs::Vector{Int},
        block_ranges::Vector{UnitRange{Int}},
        alphas::Vector{Vector{Int}},
        n::Int,
    )::Bool
    if r > length(block_ranges)
        @inbounds for k in 1:n
            rem[k] == 0 || return false
        end
        return true
    end
    dr = degs[r]
    dr == 0 && return search_block!(e, rem, r + 1, degs, block_ranges, alphas, n)
    rng = block_ranges[r]
    return choose_in_block!(e, rem, first(rng), last(rng), dr, r, degs, block_ranges, alphas, n)
end

function choose_in_block!(
        e::Vector{Int},
        rem::Vector{Int},
        idx::Int,
        last_idx::Int,
        left::Int,
        r::Int,
        degs::Vector{Int},
        block_ranges::Vector{UnitRange{Int}},
        alphas::Vector{Vector{Int}},
        n::Int,
    )::Bool
    if left == 0
        return search_block!(e, rem, r + 1, degs, block_ranges, alphas, n)
    end
    if idx > last_idx
        return false
    end

    α = alphas[idx]
    # Maximum multiplicity of alpha[idx] that fits in rem (all exponents >= 0)
    max_take = left
    @inbounds for k in 1:n
        ak = α[k]
        if ak > 0
            cap = div(rem[k], ak)
            if cap < max_take
                max_take = cap
            end
        end
    end

    if idx == last_idx
        max_take < left && return false
        e[idx] = left
        @inbounds for k in 1:n
            rem[k] -= left * α[k]
        end
        ok = search_block!(e, rem, r + 1, degs, block_ranges, alphas, n)
        if !ok
            @inbounds for k in 1:n
                rem[k] += left * α[k]
            end
            e[idx] = 0
        end
        return ok
    end

    for take in max_take:-1:0
        e[idx] = take
        if take > 0
            @inbounds for k in 1:n
                rem[k] -= take * α[k]
            end
        end
        if choose_in_block!(e, rem, idx + 1, last_idx, left - take, r, degs, block_ranges, alphas, n)
            return true
        end
        if take > 0
            @inbounds for k in 1:n
                rem[k] += take * α[k]
            end
        end
        e[idx] = 0
    end
    return false
end

function min_weight_term(
        h::SparsePoly{C}, w::Vector{Int},
    )::Tuple{Vector{Int}, C, Int} where {C <: Number}
    best_exp = Int[]
    best_coeff = zero(C)
    best_w = typemax(Int)
    first_item = true
    for (exp, c) in h.terms
        d = weighted_degree(exp, w)
        if first_item || d < best_w || (d == best_w && exp < best_exp)
            best_w = d
            best_exp = exp
            best_coeff = c
            first_item = false
        end
    end
    return best_exp, best_coeff, best_w
end

function subduce_tete_a_tete(
        u::Vector{Int},
        v::Vector{Int},
        polys::Vector{SparsePoly{C}},
        lead_coeffs::Vector{C},
        alphas::Vector{Vector{Int}},
        block_ranges::Vector{UnitRange{Int}},
        w::Vector{Int},
        n::Int,
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(polys)
    # Pure-monomial generators satisfy in_w(g_i) == g_i identically, so any binomial
    # supported solely on single-term generators evaluates to zero without subduction.
    has_nonmonomial = false
    @inbounds for i in 1:K
        if (u[i] > 0 || v[i] > 0) && length(polys[i].terms) > 1
            has_nonmonomial = true
            break
        end
    end
    has_nonmonomial || return true

    # Compute multidegree d_r = sum_{j in block r} u[j]
    m = length(block_ranges)
    degs = Vector{Int}(undef, m)
    for r in 1:m
        s = 0
        for j in block_ranges[r]
            s += u[j]
        end
        degs[r] = s
    end

    # Tete-a-tete: c^{-u} * G^u - c^{-v} * G^v
    cu = one(C)
    cv = one(C)
    for i in 1:K
        u[i] > 0 && (cu *= lead_coeffs[i]^u[i])
        v[i] > 0 && (cv *= lead_coeffs[i]^v[i])
    end

    pu = poly_monomial_product(polys, u, n, tol)
    pv = poly_monomial_product(polys, v, n, tol)

    h = poly_zero(C)
    poly_add!(h, pu, inv(cu), tol)
    poly_add!(h, pv, -inv(cv), tol)

    cache = Dict{Vector{Int}, Tuple{Bool, Vector{Int}}}()
    max_steps = 50_000
    steps = 0

    while !isempty(h.terms)
        steps += 1
        steps > max_steps && return false

        beta, coeff, _ = min_weight_term(h, w)
        found, e = get!(cache, beta) do
            find_leading_factorization(beta, degs, block_ranges, alphas, n, K)
        end
        found || return false

        ce = one(C)
        for i in 1:K
            e[i] > 0 && (ce *= lead_coeffs[i]^e[i])
        end
        ge = poly_monomial_product(polys, e, n, tol)
        poly_add!(h, ge, -(coeff / ce), tol)
    end
    return true
end

# ---------------------------------------------------------------------------
# Normalization of basis input: accepts Vector{Expression} (unmixed) or
# Vector{Vector{Expression}} (semimixed / multiprojective), or DynamicPolynomials.
# ---------------------------------------------------------------------------

function normalize_basis(basis::AbstractVector)::Vector{Vector{Expression}}
    isempty(basis) && throw(ArgumentError("basis cannot be empty."))
    first_el = first(basis)
    if first_el isa AbstractVector
        groups = Vector{Vector{Expression}}(undef, length(basis))
        for (i, grp) in enumerate(basis)
            grp isa AbstractVector || throw(
                ArgumentError("basis must be either a vector of polynomials or a vector of vectors of polynomials."),
            )
            isempty(grp) && throw(ArgumentError("basis block $i cannot be empty."))
            groups[i] = Expression[convert(Expression, p) for p in grp]
        end
        return groups
    else
        return Vector{Expression}[Expression[convert(Expression, p) for p in basis]]
    end
end

function infer_basis_variables(
        groups::Vector{Vector{Expression}}, vars::AbstractVector,
    )::Vector{Expression}
    if !isempty(vars)
        return collect(Expression, as_variables(vars))
    end
    flat = Expression[]
    for g in groups
        append!(flat, g)
    end
    return collect(Expression, variables(flat))
end

function extract_basis_exponents(
        groups::Vector{Vector{Expression}}, vars::Vector{Expression},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}, Vector{UnitRange{Int}}}
    flat_E = Matrix{Int32}[]
    flat_C = Vector{ComplexF64}[]
    block_ranges = UnitRange{Int}[]
    offset = 0
    for grp in groups
        start_i = offset + 1
        for p in grp
            E, C = exponents_coefficients(p, vars)
            push!(flat_E, E)
            push!(flat_C, C)
            offset += 1
        end
        push!(block_ranges, start_i:offset)
    end
    return flat_E, flat_C, block_ranges
end

function check_sagbi_compiled(
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        w::Vector{Int},
        n::Int,
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(flat_E)
    m = length(block_ranges)

    # 1. Verify every basis polynomial has a unique w-leading monomial.
    alphas = Vector{Vector{Int}}(undef, K)
    lead_coeffs = Vector{C}(undef, K)
    for i in 1:K
        E = flat_E[i]
        nterms = size(E, 2)
        nterms == 0 && return false
        min_w = typemax(Int)
        min_j = 0
        count = 0
        for j in 1:nterms
            d = weighted_degree(@view(E[:, j]), w)
            if d < min_w
                min_w = d
                min_j = j
                count = 1
            elseif d == min_w
                count += 1
            end
        end
        count == 1 || return false
        α = Int.(E[:, min_j])
        alphas[i] = α
        lc = get(polys[i].terms, α, zero(C))
        is_poly_zero(lc, tol) && return false
        lead_coeffs[i] = lc
    end

    # 2. Form the (m + n) x K multigraded leading-exponent matrix A_hat.
    A_hat = zeros(Int, m + n, K)
    for r in 1:m
        for i in block_ranges[r]
            A_hat[r, i] = 1
            α = alphas[i]
            @inbounds for k in 1:n
                A_hat[m + k, i] = α[k]
            end
        end
    end

    # 3. Fast-fail: subduce low-degree kernel binomials before full saturation.
    lat_bins = reduced_kernel_binomials(A_hat)
    isempty(lat_bins) && return true
    for (u, v) in lat_bins
        sum(u) <= 3 || continue
        subduce_tete_a_tete(u, v, polys, lead_coeffs, alphas, block_ranges, w, n, tol) || return false
    end

    # 4. Compute full Markov basis of the toric ideal I_{A_hat} and subduce.
    markov = toric_ideal_generators_from_binomials(lat_bins, size(A_hat, 2))
    for (u, v) in markov
        subduce_tete_a_tete(u, v, polys, lead_coeffs, alphas, block_ranges, w, n, tol) || return false
    end
    return true
end

"""
    is_sagbi_basis(basis, weight; variables = Expression[]) -> Bool

Return `true` if `s * basis` (the multigraded subalgebra generators) forms a
SAGBI basis with respect to `weight` under the min-convention.

`basis` may be a vector of polynomials (single projective block) or a vector of
vectors of polynomials (multiprojective blocks).
"""
function is_sagbi_basis(
        basis::AbstractVector,
        weight::AbstractVector{<:Integer};
        variables::AbstractVector = Expression[],
    )::Bool
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    check_weight_length(vars, weight)
    w = Int[Int(wi) for wi in weight]
    flat_E, flat_C, block_ranges = extract_basis_exponents(groups, vars)
    ok_rat, rat_polys = build_rational_polys(flat_E, flat_C)
    if ok_rat
        return check_sagbi_compiled(flat_E, rat_polys, block_ranges, w, length(vars), 0.0)
    end
    cplx_polys, tol = build_complex_polys(flat_E, flat_C)
    return check_sagbi_compiled(flat_E, cplx_polys, block_ranges, w, length(vars), tol)
end

# ---------------------------------------------------------------------------
# Fast SAGBI weight detection via deduplicated shifted supports + LP backtracking
# ---------------------------------------------------------------------------

function deduplicated_shifted_supports(flat_E::Vector{Matrix{Int32}})::Vector{Vector{Vector{Int}}}
    seen = Set{Vector{Vector{Int}}}()
    supports = Vector{Vector{Int}}[]
    for E in flat_E
        nterms = size(E, 2)
        nterms <= 1 && continue
        cols = [Int.(E[:, j]) for j in 1:nterms]
        sort!(cols)
        base = cols[1]
        shifted = [c .- base for c in cols]
        if !(shifted in seen)
            push!(seen, shifted)
            push!(supports, shifted)
        end
    end
    sort!(supports; by = length)
    return supports
end

function search_sagbi_cones(
        supports::Vector{Vector{Vector{Int}}},
        idx::Int,
        rows::Vector{Vector{Int}},
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        n::Int,
        tol::Float64,
    )::Tuple{Bool, Vector{Int}} where {C <: Number}
    if idx > length(supports)
        ok, w = find_cone_interior_point(rows, n)
        ok || return false, Int[]
        if check_sagbi_compiled(flat_E, polys, block_ranges, w, n, tol)
            return true, w
        end
        return false, Int[]
    end

    S = supports[idx]
    m_terms = length(S)
    base_len = length(rows)

    for q in 1:m_terms
        sq = S[q]
        for p in 1:m_terms
            p == q && continue
            diff = S[p] .- sq
            push!(rows, diff)
        end

        ok, w = find_cone_interior_point(rows, n)
        if ok
            if idx == length(supports)
                if check_sagbi_compiled(flat_E, polys, block_ranges, w, n, tol)
                    resize!(rows, base_len)
                    return true, w
                end
            else
                found, w_sol = search_sagbi_cones(
                    supports, idx + 1, rows, flat_E, polys, block_ranges, n, tol,
                )
                if found
                    resize!(rows, base_len)
                    return true, w_sol
                end
            end
        end
        resize!(rows, base_len)
    end
    return false, Int[]
end

"""
    detect_sagbi_weight(basis; variables = Expression[], search_all_orthants = true) -> SagbiWeightResult

Search for an integer weight vector `w` such that `s * basis` is a SAGBI basis
with respect to `w` (min-convention).

Searches the negative orthant `w < 0` first (matching global term orders), and
when `search_all_orthants = true`, falls back to searching all maximal cones of
the common refinement of the Newton polytopes of `basis`.
"""
function detect_sagbi_weight(
        basis::AbstractVector;
        variables::AbstractVector = Expression[],
        search_all_orthants::Bool = true,
    )::SagbiWeightResult
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    n = length(vars)
    flat_E, flat_C, block_ranges = extract_basis_exponents(groups, vars)
    supports = deduplicated_shifted_supports(flat_E)

    ok_rat, rat_polys = build_rational_polys(flat_E, flat_C)
    if ok_rat
        return detect_sagbi_weight_compiled(
            supports, flat_E, rat_polys, block_ranges, n, 0.0, search_all_orthants,
        )
    end
    cplx_polys, tol = build_complex_polys(flat_E, flat_C)
    return detect_sagbi_weight_compiled(
        supports, flat_E, cplx_polys, block_ranges, n, tol, search_all_orthants,
    )
end

function detect_sagbi_weight_compiled(
        supports::Vector{Vector{Vector{Int}}},
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        n::Int,
        tol::Float64,
        search_all_orthants::Bool,
    )::SagbiWeightResult where {C <: Number}
    # First search the negative orthant: -w_j > 0 for all j = 1..n.
    neg_rows = Vector{Vector{Int}}(undef, n)
    for j in 1:n
        r = zeros(Int, n)
        r[j] = -1
        neg_rows[j] = r
    end
    found, w = search_sagbi_cones(supports, 1, neg_rows, flat_E, polys, block_ranges, n, tol)
    found && return SagbiWeightResult(SagbiWeightCode.FOUND, w)

    if search_all_orthants
        all_rows = Vector{Int}[]
        found, w = search_sagbi_cones(supports, 1, all_rows, flat_E, polys, block_ranges, n, tol)
        found && return SagbiWeightResult(SagbiWeightCode.FOUND, w)
    end

    return SagbiWeightResult(SagbiWeightCode.NOT_FOUND, Int[])
end
