group_dims(groups::Vector{Vector{Int}}, is_proj::Vector{Bool})::Vector{Int} =
    [length(groups[j]) - is_proj[j] for j in eachindex(groups)]

const MULTI_BEZOUT_DENSE_LIMIT = 65_536

@inline function bezout_accum(cur::Int, val::Int, d::Int)::Int
    (cur < 0 || val < 0) && return -1
    prod_val, ov1 = Base.Checked.mul_with_overflow(val, d)
    ov1 && return -1
    sum_val, ov2 = Base.Checked.add_with_overflow(cur, prod_val)
    return ov2 ? -1 : sum_val
end

function multi_bezout_overflow_error()
    throw(
        ArgumentError(
            "the multi-homogeneous Bezout number overflows `Int`, " *
                "so its paths cannot be tracked.",
        ),
    )
end

# Multi-homogeneous Bezout number: coefficient of `∏ zⱼ^{kⱼ}` in `∏ᵢ (∑ⱼ D[j, i] zⱼ)`.
# Uses a dense DP grid when `∏ (kⱼ + 1)` is modest and a reachability-pruned sparse DP
# otherwise; `-1` marks overflowed states so unreachable overflows cannot trigger false errors.
function multi_bezout_number(D::Matrix{Int}, k::Vector{Int})::Int
    M = length(k)
    N = size(D, 2)
    sum(k) == N || return 0
    M == 0 && return 1
    suffix_has = Matrix{Int}(undef, M, N + 1)
    @inbounds for j in 1:M
        suffix_has[j, N + 1] = 0
        for i in N:-1:1
            suffix_has[j, i] = suffix_has[j, i + 1] + (D[j, i] > 0 ? 1 : 0)
        end
        suffix_has[j, 1] < k[j] && return 0
    end
    strides = Vector{Int}(undef, M)
    total_states = 1
    dense = true
    @inbounds for j in 1:M
        strides[j] = total_states
        next_states, ovf = Base.Checked.mul_with_overflow(total_states, k[j] + 1)
        if ovf || next_states > MULTI_BEZOUT_DENSE_LIMIT
            dense = false
            break
        end
        total_states = next_states
    end
    if dense
        dp = zeros(Int, total_states)
        nxt = zeros(Int, total_states)
        dp[1] = 1
        coords = zeros(Int, M)
        @inbounds for i in 1:N
            fill!(nxt, 0)
            fill!(coords, 0)
            for s in 1:total_states
                val = dp[s]
                if val != 0
                    for j in 1:M
                        d = D[j, i]
                        if d > 0 && coords[j] < k[j]
                            t = s + strides[j]
                            nxt[t] = bezout_accum(nxt[t], val, d)
                        end
                    end
                end
                for j in 1:M
                    c = coords[j] + 1
                    if c <= k[j]
                        coords[j] = c
                        break
                    else
                        coords[j] = 0
                    end
                end
            end
            dp, nxt = nxt, dp
        end
        ans = dp[total_states]
        ans < 0 && multi_bezout_overflow_error()
        return ans
    end
    sparse_dp = Dict{Vector{Int}, Int}(zeros(Int, M) => 1)
    sparse_nxt = Dict{Vector{Int}, Int}()
    @inbounds for i in 1:N
        empty!(sparse_nxt)
        for (state, val) in sparse_dp
            val == 0 && continue
            for j in 1:M
                d = D[j, i]
                (d > 0 && state[j] < k[j]) || continue
                # Prune states that cannot finish filling all groups with the remaining equations.
                feasible = true
                for m in 1:M
                    rem = k[m] - state[m] - (m == j ? 1 : 0)
                    if rem > suffix_has[m, i + 1]
                        feasible = false
                        break
                    end
                end
                feasible || continue
                next_state = copy(state)
                next_state[j] += 1
                cur = get(sparse_nxt, next_state, 0)
                sparse_nxt[next_state] = bezout_accum(cur, val, d)
            end
        end
        sparse_dp, sparse_nxt = sparse_nxt, sparse_dp
        isempty(sparse_dp) && return 0
    end
    ans = get(sparse_dp, k, 0)
    ans < 0 && multi_bezout_overflow_error()
    return ans
end

function bezout_assignments(D::Matrix{Int}, k::Vector{Int})::Vector{Vector{Int}}
    out = Vector{Vector{Int}}()
    M, N = size(D)
    sum(k) == N || return out
    suffix_has = Matrix{Int}(undef, M, N + 1)
    @inbounds for j in 1:M
        suffix_has[j, N + 1] = 0
        for i in N:-1:1
            suffix_has[j, i] = suffix_has[j, i + 1] + (D[j, i] > 0 ? 1 : 0)
        end
        suffix_has[j, 1] < k[j] && return out
    end
    collect_assignments!(out, Vector{Int}(undef, N), copy(k), D, suffix_has, 1)
    return out
end

function collect_assignments!(
        out::Vector{Vector{Int}}, assignment::Vector{Int},
        remaining::Vector{Int}, D::Matrix{Int}, suffix_has::Matrix{Int}, i::Int,
    )::Nothing
    if i > length(assignment)
        push!(out, copy(assignment))
        return nothing
    end
    M = length(remaining)
    @inbounds for j in 1:M
        (remaining[j] > 0 && D[j, i] > 0) || continue
        feasible = true
        for m in 1:M
            rem = remaining[m] - (m == j ? 1 : 0)
            if rem > suffix_has[m, i + 1]
                feasible = false
                break
            end
        end
        feasible || continue
        remaining[j] -= 1
        assignment[i] = j
        collect_assignments!(out, assignment, remaining, D, suffix_has, i + 1)
        remaining[j] += 1
    end
    return nothing
end

function assignment_paths(D::Matrix{Int}, assignment::Vector{Int})::Int
    p = 1
    @inbounds for i in eachindex(assignment)
        p, ovf = Base.Checked.mul_with_overflow(p, D[assignment[i], i])
        ovf && multi_bezout_overflow_error()
    end
    return p
end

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

# Each projective group gets one row `wⱼ - 1`, matching the target's chart rows.
function multi_start_system(
        D::Matrix{Int}, k::Vector{Int}, groups::Vector{Vector{Int}},
        C::Vector{Matrix{ComplexF64}}, is_proj::Vector{Bool}, n::Int,
    )::MultiHomogeneousStartSystem
    return MultiHomogeneousStartSystem(D, k, groups, C, is_proj, n)
end

function solve_group_block(
        Cj::Matrix{ComplexF64},
        group_rows::Vector{Int},
        group_degs::Vector{Int},
        roots_by_deg::Dict{Int, Vector{ComplexF64}},
    )::Matrix{ComplexF64}
    kj = length(group_rows)
    P = 1
    for d in group_degs
        P, ovf = Base.Checked.mul_with_overflow(P, d)
        ovf && multi_bezout_overflow_error()
    end
    A = Matrix{ComplexF64}(undef, kj, kj)
    @inbounds for s in 1:kj
        row_i = group_rows[s]
        for l in 1:kj
            A[s, l] = Cj[l, row_i]
        end
    end
    F_lu = LA.lu!(A)
    Y = Matrix{ComplexF64}(undef, kj, P)
    if kj == 0 || P == 0
        return Y
    end
    # Fill RHS columns in odometer order matching `divrem` over `group_rows`.
    roots = Vector{Vector{ComplexF64}}(undef, kj)
    for s in 1:kj
        roots[s] = roots_by_deg[group_degs[s]]
    end
    idx = ones(Int, kj)
    @inbounds for col in 1:P
        for s in 1:kj
            Y[s, col] = roots[s][idx[s]]
        end
        col == P && break
        for s in 1:kj
            nxt = idx[s] + 1
            if nxt <= group_degs[s]
                idx[s] = nxt
                break
            else
                idx[s] = 1
            end
        end
    end
    LA.ldiv!(F_lu, Y)
    return Y
end

function multi_start_solutions(
        D::Matrix{Int}, k::Vector{Int}, groups::Vector{Vector{Int}},
        C::Vector{Matrix{ComplexF64}}, is_proj::Vector{Bool}, n::Int,
        assignments::Vector{Vector{Int}},
    )::Vector{Vector{ComplexF64}}
    N = size(D, 2)
    M = length(groups)
    total_paths = sum(a -> assignment_paths(D, a), assignments; init = 0)
    out = Vector{Vector{ComplexF64}}(undef, total_paths)
    total_paths == 0 && return out

    roots_by_deg = Dict{Int, Vector{ComplexF64}}()
    for d in D
        if d > 0 && !haskey(roots_by_deg, d)
            roots_by_deg[d] = ComplexF64[cispi(2.0 * r / d) for r in 0:(d - 1)]
        end
    end

    # Cache solved `k[j] × P_j` blocks keyed by `(j, rows[j])` across assignments.
    block_cache = Dict{Tuple{Int, Vector{Int}}, Matrix{ComplexF64}}()
    rows = [Int[] for _ in 1:M]
    gdegs = [Int[] for _ in 1:M]
    blocks = Vector{Matrix{ComplexF64}}(undef, M)
    block_cols = Vector{Int}(undef, M)
    strides_in_group = Vector{Int}(undef, N)
    path_idx = 0

    for assignment in assignments
        foreach(empty!, rows)
        foreach(empty!, gdegs)
        @inbounds for i in 1:N
            j = assignment[i]
            push!(rows[j], i)
            push!(gdegs[j], D[j, i])
        end
        @inbounds for j in 1:M
            key = (j, copy(rows[j]))
            blocks[j] = get!(block_cache, key) do
                solve_group_block(C[j], rows[j], gdegs[j], roots_by_deg)
            end
            # Strides within group `j` match the `group_rows` odometer order.
            st = 1
            for s in eachindex(rows[j])
                strides_in_group[rows[j][s]] = st
                st *= gdegs[j][s]
            end
        end
        # Iterate global `path` in exact assignment order, mapping each global digit
        # directly to the pre-solved column index in `blocks[j]`.
        n_apaths = assignment_paths(D, assignment)
        digits = zeros(Int, N)
        fill!(block_cols, 1)
        @inbounds for p in 1:n_apaths
            x = Vector{ComplexF64}(undef, n)
            for j in 1:M
                bj = blocks[j]
                col = block_cols[j]
                gj = groups[j]
                for l in 1:k[j]
                    x[gj[l]] = bj[l, col]
                end
                is_proj[j] && (x[last(gj)] = one(ComplexF64))
            end
            path_idx += 1
            out[path_idx] = x
            p == n_apaths && break
            for i in 1:N
                j = assignment[i]
                d = D[j, i]
                nxt = digits[i] + 1
                if nxt < d
                    digits[i] = nxt
                    block_cols[j] += strides_in_group[i]
                    break
                else
                    block_cols[j] -= digits[i] * strides_in_group[i]
                    digits[i] = 0
                end
            end
        end
    end
    return out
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
    chart = random_affine_chart(rng, proj_groups, n)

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
        charted = isempty(chart) ? ev : SystemEvaluator(AffineChartSystem(ev, chart))
        push!(checkers, ExcessSolutionChecker(charted, A, perm, alg.excess_residual_tol))
        D = folded_group_degrees(D, perm_equations, N)
    end

    multi_bezout_number(D, k)
    C = multi_start_coefficients(rng, k, N)
    start = multi_start_system(D, k, groups, C, is_proj, n)
    starts = multi_start_solutions(
        D, k, groups, C, is_proj, n, bezout_assignments(D, k),
    )
    route = TotalDegreeRoute(SystemEvaluator(start), F, γ; A, perm, chart)
    plan = TrackingPlan(route, TotalDegreeStarts(starts), proj_groups, alg.common, run, checkers)
    return SolveCache(run, plan, alg)
end
