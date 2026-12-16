# Degree of a rational parameterization map phi : C^n --> P^{k_1} x ... x P^{k_m}
# and its associated monomial map phi_0 : C^n --> P^{k_1} x ... x P^{k_m}.
#
# - `monomial_map_degree` is computed exactly in microseconds as the lattice
#   index [Z^n : im_Z(M)] via BigInt column HNF (Theorem: kernel of a torus
#   homomorphism u -> u^M has cardinality |Z^n / im_Z(M)|).
# - `map_degree` is computed numerically by solving a generic fiber
#   phi^{-1}(phi(x_0)) using HomotopyContinuationCore (zero symbolic algebra deps).

function monomial_map_degree_from_cache(
        groups::Vector{Vector{Expression}},
        w::Vector{Int},
        vars::Vector{Expression},
        ec_cache::Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}},
    )::Int
    n = length(vars)
    diff_cols = Vector{Int}[]
    for grp in groups
        length(grp) <= 1 && continue
        alphas = Vector{Vector{Int}}(undef, length(grp))
        for (j, p) in enumerate(grp)
            E, _ = get!(ec_cache, p) do
                exponents_coefficients(p, vars)
            end
            nterms = size(E, 2)
            nterms == 0 && throw(ArgumentError("zero polynomial in basis has no leading monomial."))
            min_w = typemax(Int)
            min_idx = 0
            count = 0
            for q in 1:nterms
                d = weighted_degree(@view(E[:, q]), w)
                if d < min_w
                    min_w = d
                    min_idx = q
                    count = 1
                elseif d == min_w
                    count += 1
                end
            end
            count == 1 || throw(
                ArgumentError(
                    "initial form of `$p` with respect to weight $w is not a monomial ($count tied terms).",
                ),
            )
            alphas[j] = Int.(E[:, min_idx])
        end
        a0 = alphas[1]
        for j in 2:length(alphas)
            push!(diff_cols, alphas[j] .- a0)
        end
    end

    isempty(diff_cols) && return n == 0 ? 1 : 0
    M = Matrix{Int}(undef, n, length(diff_cols))
    for (j, col) in enumerate(diff_cols)
        @inbounds for i in 1:n
            M[i, j] = col[i]
        end
    end
    return lattice_index(M)
end

"""
    monomial_map_degree(basis, weight; variables = Expression[]) -> Int

Compute the degree `deg(phi_0)` of the monomial parameterization map
`phi_0 : C^n --> P^{k_1} x ... x P^{k_m}` induced by the `weight`-leading
monomials of `basis`. Returns `0` if `phi_0` is not generically finite
(positive-dimensional fibers).
"""
function monomial_map_degree(
        basis::AbstractVector,
        weight::AbstractVector{<:Integer};
        variables::AbstractVector = Expression[],
    )::Int
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    check_weight_length(vars, weight)
    w = Int[Int(wi) for wi in weight]
    ec_cache = Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}}()
    return monomial_map_degree_from_cache(groups, w, vars, ec_cache)
end

function expr_complexity(p::Expression, vars::Vector{Expression})::Tuple{Int, Int}
    E, _ = exponents_coefficients(p, vars)
    nterms = size(E, 2)
    max_deg = 0
    @inbounds for j in 1:nterms
        d = 0
        for i in axes(E, 1)
            d += Int(E[i, j])
        end
        d > max_deg && (max_deg = d)
    end
    return max_deg, nterms
end

# Greedily select `n` Jacobian-independent rows of `J` (already ordered by ascending
# sparsity/degree) using incremental modified Gram-Schmidt.
function select_independent_rows(J::Matrix{ComplexF64}, n::Int)::Vector{Int}
    m = size(J, 1)
    selected = Int[]
    sizehint!(selected, n)
    basis = Matrix{ComplexF64}(undef, n, n)
    v = Vector{ComplexF64}(undef, n)
    for i in 1:m
        @inbounds for j in 1:n
            v[j] = J[i, j]
        end
        nrm0 = LA.norm(v)
        (isfinite(nrm0) && nrm0 > 0.0) || continue
        @inbounds for j in 1:n
            v[j] /= nrm0
        end
        for k in eachindex(selected)
            q = @view basis[:, k]
            proj = LA.dot(q, v)
            @inbounds for j in 1:n
                v[j] -= proj * q[j]
            end
        end
        # Re-orthogonalize once for numerical stability.
        for k in eachindex(selected)
            q = @view basis[:, k]
            proj = LA.dot(q, v)
            @inbounds for j in 1:n
                v[j] -= proj * q[j]
            end
        end
        nrm = LA.norm(v)
        if isfinite(nrm) && nrm > 1.0e-5
            push!(selected, i)
            k = length(selected)
            @inbounds for j in 1:n
                basis[j, k] = v[j] / nrm
            end
            k == n && break
        end
    end
    return selected
end

function map_degree_run(
        basis::AbstractVector,
        variables::AbstractVector,
        run::RunSettings,
    )::Int
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    n = length(vars)
    n == 0 && return 1

    rng = Random.MersenneTwister(seed(run))
    x0 = ComplexF64[
        (0.5 + rand(rng)) * cis(2π * rand(rng)) for _ in 1:n
    ]

    fiber_eqs = Expression[]
    fiber_costs = Tuple{Int, Int}[]
    anchors = Expression[]
    for grp in groups
        k = length(grp)
        k <= 1 && continue
        B_sys = System(grp; variables = vars)
        vals = evaluate(B_sys, x0)
        max_val = maximum(z -> isfinite(z) ? abs(z) : 0.0, vals; init = 0.0)
        costs = Tuple{Int, Int}[expr_complexity(p, vars) for p in grp]

        # Anchor on the lowest-degree / sparsest basis element with non-tiny value at x0
        # so sparse elements (such as 1 and x_i) are never mixed with high-degree ones.
        j0 = 0
        best_cost = (typemax(Int), typemax(Int))
        for j in 1:k
            v = vals[j]
            (isfinite(v) && abs(v) > 1.0e-5 * max(1.0, max_val)) || continue
            if costs[j] < best_cost
                best_cost = costs[j]
                j0 = j
            end
        end

        if j0 != 0
            anchor = grp[j0]
            a_val = vals[j0]
            push!(anchors, anchor)
            deg0, nt0 = costs[j0]
            for j in 1:k
                j == j0 && continue
                sc = hypot(abs(a_val), abs(vals[j]))
                inv_sc = sc > 0.0 ? inv(sc) : 1.0
                push!(
                    fiber_eqs,
                    Expression(a_val * inv_sc) * grp[j] - Expression(vals[j] * inv_sc) * anchor,
                )
                push!(fiber_costs, (max(costs[j][1], deg0), costs[j][2] + nt0))
            end
        else
            λ = ComplexF64[randn(rng, ComplexF64) for _ in 1:k]
            l_expr = Expression(0)
            l_val = zero(ComplexF64)
            max_deg = 0
            sum_nt = 0
            for j in 1:k
                l_val += λ[j] * vals[j]
                term = Expression(λ[j]) * grp[j]
                l_expr = j == 1 ? term : l_expr + term
                max_deg = max(max_deg, costs[j][1])
                sum_nt += costs[j][2]
            end
            push!(anchors, l_expr)
            for j in 1:k
                sc = hypot(abs(l_val), abs(vals[j]))
                inv_sc = sc > 0.0 ? inv(sc) : 1.0
                push!(
                    fiber_eqs,
                    Expression(l_val * inv_sc) * grp[j] - Expression(vals[j] * inv_sc) * l_expr,
                )
                push!(fiber_costs, (max_deg, sum_nt))
            end
        end
    end

    length(fiber_eqs) < n && return 0

    order = sortperm(fiber_costs)
    fiber_eqs = fiber_eqs[order]

    F_fiber = System(fiber_eqs; variables = vars)
    J = jacobian(F_fiber, x0)
    sv = LA.svdvals(J)
    tol_rank = isempty(sv) ? 0.0 : 1.0e-8 * sv[1]
    num_rank = count(>(tol_rank), sv)
    num_rank < n && return 0

    sel = select_independent_rows(J, n)
    F_solve = length(sel) == n ? System(fiber_eqs[sel]; variables = vars) : F_fiber

    solve_seed = rand(rng, UInt32)
    res = HomotopyContinuationCore.solve(
        F_solve,
        Polyhedral(; only_torus = false, excess_residual_tol = 1.0e-6),
        RunSettings(run; seed = solve_seed, show_progress = false, nested = true),
    )

    L_sys = System(anchors; variables = vars)
    L_eval = system_evaluator(L_sys)
    F_eval = system_evaluator(F_fiber)
    x_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
    l_buf = FSVec{ComplexF64}(zeros(ComplexF64, length(anchors)))
    f_buf = FSVec{ComplexF64}(zeros(ComplexF64, length(fiber_eqs)))
    sols = Vector{ComplexF64}[solution(pr) for pr in results(res; singularity = Singularity.ANY)]
    up = UniquePoints(n)
    next_id = 0
    for x in sols
        copyto!(x_buf, x)
        # Exclude base locus points where any block anchor vanishes.
        evaluate!(l_buf, L_eval, x_buf, EMPTY_PARAMS)
        all(z -> isfinite(z) && abs(z) > 1.0e-7, l_buf) || continue
        evaluate!(f_buf, F_eval, x_buf, EMPTY_PARAMS)
        fiber_res = maximum(abs, f_buf)
        (isfinite(fiber_res) && fiber_res < 1.0e-6) || continue
        _, added = add_point!(up, x, next_id + 1, 1.0e-6)
        added && (next_id += 1)
    end
    return length(up)
end

"""
    map_degree(basis; variables = Expression[], seed = 0x5a6b1, executor = SerialExecutor()) -> Int

Compute the degree `deg(phi)` of the rational parameterization map
`phi : C^n --> P^{k_1} x ... x P^{k_m}` by solving a generic fiber
`phi^{-1}(phi(x_0))` via `HomotopyContinuationCore.solve`. Returns `0` if `phi` is
not generically finite (positive-dimensional fibers).
"""
function map_degree(
        basis::AbstractVector;
        variables::AbstractVector = Expression[],
        seed::Integer = UInt32(0x0005a6b1),
        executor::AbstractExecutor = SerialExecutor(),
    )::Int
    run = RunSettings(; executor, seed, show_progress = false)
    return map_degree_run(basis, variables, run)
end
