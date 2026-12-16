# Degree of a rational parameterization map phi : C^n --> P^{k_1} x ... x P^{k_m}
# and its associated monomial map phi_0 : C^n --> P^{k_1} x ... x P^{k_m}.
#
# - `monomial_map_degree` is computed exactly in microseconds as the lattice
#   index [Z^n : im_Z(M)] via BigInt column HNF (Theorem: kernel of a torus
#   homomorphism u -> u^M has cardinality |Z^n / im_Z(M)|).
# - `map_degree` is computed numerically by solving a generic fiber
#   phi^{-1}(phi(x_0)) using HomotopyContinuationCore (zero symbolic algebra deps).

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
    n = length(vars)

    diff_cols = Vector{Int}[]
    for grp in groups
        length(grp) <= 1 && continue
        alphas = Vector{Vector{Int}}(undef, length(grp))
        for (j, p) in enumerate(grp)
            E, _ = exponents_coefficients(p, vars)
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
    linear_forms = Expression[]
    for grp in groups
        k = length(grp)
        k <= 1 && continue
        B_sys = System(grp; variables = vars)
        vals = evaluate(B_sys, x0)

        # Generic linear form l_r(x) = sum_j lambda_j b_{r,j}(x) so l_r != 0 on generic fiber.
        λ = ComplexF64[randn(rng, ComplexF64) for _ in 1:k]
        l_expr = Expression(0)
        l_val = zero(ComplexF64)
        for j in 1:k
            l_val += λ[j] * vals[j]
            term = Expression(λ[j]) * grp[j]
            l_expr = j == 1 ? term : l_expr + term
        end
        push!(linear_forms, l_expr)

        # Projective equality: l_r(x0) * b_{r,j}(x) - b_{r,j}(x0) * l_r(x) = 0
        for j in 1:k
            push!(fiber_eqs, Expression(l_val) * grp[j] - Expression(vals[j]) * l_expr)
        end
    end

    length(fiber_eqs) < n && return 0

    F_fiber = System(fiber_eqs; variables = vars)
    J = jacobian(F_fiber, x0)
    sv = LA.svdvals(J)
    tol_rank = isempty(sv) ? 0.0 : 1.0e-8 * sv[1]
    num_rank = count(>(tol_rank), sv)
    num_rank < n && return 0

    solve_seed = rand(rng, UInt32)
    res = HomotopyContinuationCore.solve(
        F_fiber,
        Polyhedral(; only_torus = false, excess_residual_tol = 1.0e-6),
        RunSettings(run; seed = solve_seed, show_progress = false, nested = true),
    )

    L_sys = System(linear_forms; variables = vars)
    sols = Vector{ComplexF64}[solution(pr) for pr in results(res; singularity = Singularity.ANY)]
    up = UniquePoints(n)
    next_id = 0
    for x in sols
        # Exclude base locus points where any block linear form vanishes
        lvals = evaluate(L_sys, x)
        all(z -> isfinite(z) && abs(z) > 1.0e-7, lvals) || continue
        fiber_res = maximum(abs, evaluate(F_fiber, x))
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
