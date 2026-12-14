group_dims(groups::Vector{Vector{Int}}, is_proj::Vector{Bool})::Vector{Int} =
    [length(groups[j]) - is_proj[j] for j in eachindex(groups)]

function bezout_assignments(D::Matrix{Int}, k::Vector{Int})::Vector{Vector{Int}}
    out = Vector{Vector{Int}}()
    collect_assignments!(out, Vector{Int}(undef, size(D, 2)), copy(k), D, 1)
    return out
end

function collect_assignments!(
        out::Vector{Vector{Int}}, assignment::Vector{Int},
        remaining::Vector{Int}, D::Matrix{Int}, i::Int,
    )::Nothing
    if i > length(assignment)
        push!(out, copy(assignment))
        return nothing
    end
    for j in eachindex(remaining)
        (remaining[j] > 0 && D[j, i] > 0) || continue
        remaining[j] -= 1
        assignment[i] = j
        collect_assignments!(out, assignment, remaining, D, i + 1)
        remaining[j] += 1
    end
    return nothing
end

assignment_paths(D::Matrix{Int}, assignment::Vector{Int})::Int =
    prod(i -> D[assignment[i], i], eachindex(assignment); init = 1)

# The leading identity block makes a single group reproduce xᵢ^dᵢ - 1.
function multi_start_coefficients(
        rng::Random.MersenneTwister, k::Vector{Int}, N::Int,
    )::Vector{Matrix{ComplexF64}}
    return map(k) do kⱼ
        C = randn(rng, ComplexF64, kⱼ, N)
        for i in 1:min(kⱼ, N), l in 1:kⱼ
            C[l, i] = l == i
        end
        C
    end
end

function multi_linear_form(
        C::Matrix{ComplexF64}, i::Int, group::Vector{Int},
        kⱼ::Int, z::Vector{Expression},
    )::Expression
    b = zero(Expression)
    for l in 1:kⱼ
        c = C[l, i]
        iszero(c) && continue
        b += isone(c) ? z[group[l]] : c * z[group[l]]
    end
    return b
end

# Each projective group gets one row `wⱼ - 1`, matching the target's chart rows.
function multi_start_system(
        D::Matrix{Int}, k::Vector{Int}, groups::Vector{Vector{Int}},
        C::Vector{Matrix{ComplexF64}}, is_proj::Vector{Bool}, n::Int,
    )::System
    z = variable_array(:z, 1:n)
    N = size(D, 2)
    ncharts = count(is_proj)
    eqs = Vector{Expression}(undef, N + ncharts)
    for i in 1:N
        gᵢ = one(Expression)
        for j in eachindex(groups)
            d = D[j, i]
            d == 0 && continue
            b = multi_linear_form(C[j], i, groups[j], k[j], z)
            gᵢ *= is_proj[j] ? b^d - z[last(groups[j])]^d : b^d - 1
        end
        eqs[i] = gᵢ
    end
    row = N
    for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        eqs[row] = z[last(groups[j])] - 1
    end
    return System(eqs; variables = z)
end

function multi_start_solutions(
        D::Matrix{Int}, k::Vector{Int}, groups::Vector{Vector{Int}},
        C::Vector{Matrix{ComplexF64}}, is_proj::Vector{Bool}, n::Int,
        assignments::Vector{Vector{Int}},
    )::Vector{Vector{ComplexF64}}
    N = size(D, 2)
    M = length(groups)
    out = Vector{Vector{ComplexF64}}()
    rows = [Int[] for _ in 1:M]
    row_of = Vector{Int}(undef, N)
    rhs = [Vector{ComplexF64}(undef, kⱼ) for kⱼ in k]
    for assignment in assignments
        foreach(empty!, rows)
        for i in 1:N
            push!(rows[assignment[i]], i)
            row_of[i] = length(rows[assignment[i]])
        end
        factorizations = map(1:M) do j
            A = Matrix{ComplexF64}(undef, k[j], k[j])
            for (s, i) in enumerate(rows[j]), l in 1:k[j]
                A[s, l] = C[j][l, i]
            end
            LA.lu!(A)
        end
        for path in 0:(assignment_paths(D, assignment) - 1)
            q = path
            for i in 1:N
                d = D[assignment[i], i]
                q, r = divrem(q, d)
                rhs[assignment[i]][row_of[i]] = cis(2π * r / d)
            end
            x = zeros(ComplexF64, n)
            for j in 1:M
                y = copy(rhs[j])
                LA.ldiv!(factorizations[j], y)
                for l in 1:k[j]
                    x[groups[j][l]] = y[l]
                end
                is_proj[j] && (x[last(groups[j])] = 1)
            end
            push!(out, x)
        end
    end
    return out
end

function multi_chart_subspace(
        rng::Random.MersenneTwister, groups::Vector{Vector{Int}}, n::Int,
    )::AffineSubspace{ComplexF64}
    A = zeros(ComplexF64, length(groups), n)
    for (j, group) in enumerate(groups), i in group
        A[j, i] = randn(rng, ComplexF64)
    end
    return AffineSubspace(A, ones(ComplexF64, length(groups)))
end

# The chart rows stay identity rows (their block of `A` is zero), so they still cut
# a representative out of every solution cone.
function multi_square_up(
        rng::Random.MersenneTwister, degs::Vector{Int}, m::Int, N::Int, nchart::Int,
    )::Tuple{FSMat{ComplexF64}, Vector{Int}, Vector{Int}}
    perm_equations = randomization_permutation(degs)
    perm = [
        perm_equations[1:N]; (m + 1):(m + nchart); perm_equations[(N + 1):m]
    ]
    A = zeros(ComplexF64, N + nchart, m - N)
    A[1:N, :] .= randn(rng, ComplexF64, N, m - N)
    return FSMat{ComplexF64}(A), perm, perm_equations
end

function folded_group_degrees(D::Matrix{Int}, perm::Vector{Int}, N::Int)::Matrix{Int}
    out = Matrix{Int}(undef, size(D, 1), N)
    for j in axes(D, 1)
        excess = 0
        for i in (N + 1):length(perm)
            excess = max(excess, D[j, perm[i]])
        end
        for i in 1:N
            out[j, i] = max(D[j, perm[i]], excess)
        end
    end
    return out
end

function check_multi_determined(F::System, N::Int, ncharts::Int)::Nothing
    m, n = size(F)
    m >= N || throw(
        ArgumentError(
            "`TotalDegree` puts the system on one affine chart per projective " *
                "variable group, so $m equation(s) in $n variables and $ncharts " *
                "projective group(s) leave $(N - m) too few. The projective solution " *
                "set is positive-dimensional; only finitely many solutions are supported.",
        ),
    )
    return nothing
end

function init_multi_homogeneous(
        F::FixedParameterSystem, alg::TotalDegree, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    return init_multi_homogeneous(System(F), alg, run)
end

function init_multi_homogeneous(
        F::System, alg::TotalDegree, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    groups = variable_groups(F)
    proj_groups = projective_groups(F)
    is_proj = Bool[g in proj_groups for g in groups]
    ncharts = length(proj_groups)
    k = group_dims(groups, is_proj)
    m, n = size(F)
    N = sum(k)
    if ncharts > 0
        check_multi_determined(F, N, ncharts)
    else
        check_square_or_overdetermined(F)
    end

    rng = Random.MersenneTwister(run.seed)
    γ = random_gamma(rng)

    D = multi_degrees(F)
    L = ncharts > 0 ? multi_chart_subspace(rng, proj_groups, n) : full_subspace(n)

    A = FSMat{ComplexF64}(zeros(ComplexF64, 0, 0))
    perm = Int[]
    checkers = ExcessCheckers()
    if m > N
        A, perm, perm_equations = multi_square_up(
            rng, degrees(F), m, N, ncharts,
        )
        # The excess check runs Newton on the charted but unfolded system, which
        # the folded homotopy does not expose.
        ev = system_evaluator(F)
        charted = ncharts > 0 ? sliced_evaluator(ev, L, AffineChart()) : ev
        push!(checkers, ExcessSolutionChecker(charted, A, perm, alg.excess_residual_tol))
        D = folded_group_degrees(D, perm_equations, N)
    end

    C = multi_start_coefficients(rng, k, N)
    start = multi_start_system(D, k, groups, C, is_proj, n)
    starts = multi_start_solutions(
        D, k, groups, C, is_proj, n, bezout_assignments(D, k),
    )
    route = TotalDegreeRoute(system_evaluator(start), F, γ; A, perm, subspace = L)
    plan = TrackingPlan(route, starts, proj_groups, alg.common, run, checkers)
    return SolveCache(run, plan, alg)
end
