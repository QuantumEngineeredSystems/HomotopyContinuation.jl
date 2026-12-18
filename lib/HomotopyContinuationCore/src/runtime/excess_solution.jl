struct ExcessSolutionChecker
    system::SystemEvaluator
    A::FSMat{ComplexF64}
    perm::Vector{Int}
    workspace::MatrixWorkspace
    x::FSVec{ComplexF64}
    x_ext::FSVec{ComplexDF64}
    r::FSVec{ComplexF64}
    r_ls::FSVec{ComplexF64}
    r_rand::FSVec{ComplexF64}
    Δx::FSVec{ComplexF64}
    p::FSVec{ComplexF64}
    residual_tol::Float64
end

function ExcessSolutionChecker(
        system::SystemEvaluator, A::FSMat{ComplexF64}, perm::Vector{Int},
        residual_tol::Float64,
    )::ExcessSolutionChecker
    m, n = size(system)
    return ExcessSolutionChecker(
        system, A, perm,
        MatrixWorkspace(m, n),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(ComplexF64[]),
        residual_tol,
    )
end

# Descending degrees, so the identity block keeps the highest-degree equations and
# deg(G_i) = degrees[perm[i]].
randomization_permutation(degrees::Vector{Int})::Vector{Int} =
    stable_sortperm(degrees, isgreater_than)

"""
    square_up(rng, F_or_eval, [degrees,] residual_tol) -> (A, perm, checker)

Draw a random squaring matrix `A` and descending-degree permutation `perm` for an
overdetermined system, returning an excess-solution checker with tolerance `residual_tol`.
"""
square_up(
    rng::Random.MersenneTwister, F::CloneableSystem, residual_tol::Float64,
)::Tuple{FSMat{ComplexF64}, Vector{Int}, ExcessSolutionChecker} =
    square_up(rng, system_evaluator(F), degrees(F), residual_tol)

function square_up(
        rng::Random.MersenneTwister, evaluator::SystemEvaluator, degs::Vector{Int},
        residual_tol::Float64,
    )::Tuple{FSMat{ComplexF64}, Vector{Int}, ExcessSolutionChecker}
    m, n = size(evaluator)
    perm = randomization_permutation(degs)
    A = FSMat{ComplexF64}(randn(rng, ComplexF64, n, m - n))
    return A, perm, ExcessSolutionChecker(evaluator, A, perm, residual_tol)
end

const EXCESS_NEWTON_MAX_ITERS = 10

# Each row against its own scale, so that one large equation cannot hide the residual
# of a small one. A NaN fails the comparison.
function residual_within_rows(
        r::AbstractVector, A::AbstractMatrix, tol::Float64,
    )::Bool
    for i in axes(A, 1)
        row = 0.0
        for j in axes(A, 2)
            row += abs(A[i, j])
        end
        abs(r[i]) <= row * tol || return false
    end
    return true
end

# When a redundant equation vanishes to order >= 2 at a true root, its Float64 Jacobian
# row can cancel to 0 while its DoubleF64 residual is O(eps^2). Probing at an O(1) relative
# offset recovers the equation's scale without accepting scaled inconsistent equations.
function residual_within_probed_rows!(
        c::ExcessSolutionChecker, tol::Float64, norm_x::Float64,
    )::Bool
    step = 0.05 * max(1.0, norm_x)
    @inbounds for j in eachindex(c.x)
        c.x[j] += step * cis(Float64(j))
    end
    evaluate!(c.r, c.system, c.x, c.p)
    A = c.workspace.A
    for i in axes(A, 1)
        row = 0.0
        for j in axes(A, 2)
            row += abs(A[i, j])
        end
        probe_tol = 1.0e4 * eps() * abs(c.r[i])
        isfinite(probe_tol) || return false
        abs(c.r_ls[i]) <= max(row * tol, probe_tol) || return false
    end
    return true
end

function newton_refines(
        c::ExcessSolutionChecker, solution::Vector{ComplexF64}, accuracy::Float64,
    )::Bool
    acc = isfinite(accuracy) ? max(accuracy, eps()) : eps()
    atol = 1.0e3 * acc
    rtol = 1.0e3 * acc
    max_norm_first_update = 100.0 * sqrt(acc)

    copyto!(c.x, solution)
    norm_Δx_prev = Inf
    for k in 1:EXCESS_NEWTON_MAX_ITERS
        evaluate_and_jacobian!(c.r, c.workspace.A, c.system, c.x, c.p)
        updated!(c.workspace)
        copy_df64!(c.x_ext, c.x)
        evaluate!(c.r, c.system, c.x_ext, c.p)
        LA.ldiv!(c.Δx, c.workspace, c.r)

        # `InfNorm()` drops NaN entries, so every component is checked.
        all(isfinite, c.Δx) || return false
        norm_Δx = InfNorm()(c.Δx)

        @inbounds for i in eachindex(c.x, c.Δx)
            c.x[i] -= c.Δx[i]
        end

        k == 1 && norm_Δx > max_norm_first_update && return false
        norm_x = InfNorm()(c.x)
        tol = max(atol, rtol * norm_x)
        if norm_Δx <= tol
            # Gauss-Newton also converges to a least-squares minimiser of an inconsistent
            # system, where the update vanishes but the residual does not. At a common
            # zero the step accounts for the residual up to the tolerance it met.
            residual!(c.r_ls, c.workspace.A, c.Δx, c.r)
            residual_within_rows(c.r_ls, c.workspace.A, tol) && return true
            if k < EXCESS_NEWTON_MAX_ITERS && norm_Δx > 16.0 * eps() * max(1.0, norm_x) &&
                    norm_Δx <= 0.5 * norm_Δx_prev
                norm_Δx_prev = norm_Δx
                continue
            end
            return residual_within_probed_rows!(c, tol, norm_x)
        end
        # Newton contracts quadratically on a regular solution, so a stalling update
        # means the least-squares residual does not vanish.
        k > 1 && norm_Δx > 0.5 * norm_Δx_prev && return false
        norm_Δx_prev = norm_Δx
    end
    return false
end

# Newton cannot converge quadratically at a singular endpoint, so its F-residual is
# compared with its G-residual instead.
function residual_comparable(
        c::ExcessSolutionChecker, solution::Vector{ComplexF64},
    )::Bool
    copyto!(c.x, solution)
    evaluate!(c.r, c.system, c.x, c.p)
    res_F = InfNorm()(c.r)
    randomize_values!(c.r_rand, c.A, c.perm, c.r)
    res_G = InfNorm()(c.r_rand)
    return res_F <= 100.0 * max(res_G, eps())
end

# Read on the normalized equations of F, not the squared-up system. The strict tests
# clobber the scratch buffers, so the residual is recomputed.
function residual_within_tol(
        c::ExcessSolutionChecker, solution::Vector{ComplexF64},
    )::Bool
    c.residual_tol > 0 || return false
    copyto!(c.x, solution)
    evaluate!(c.r, c.system, c.x, c.p)
    return InfNorm()(c.r) <= c.residual_tol
end

function check_excess_solution(c::ExcessSolutionChecker, r::PathResult)::PathResult
    is_success(r) || return r
    genuine = if counts_as_singular(r)
        residual_comparable(c, r.solution)
    else
        newton_refines(c, r.solution, r.accuracy)
    end
    (genuine || residual_within_tol(c, r.solution)) && return r
    return with_return_code(r, PathCode.EXCESS_SOLUTION)
end

"""
    ExcessCheckers

Collection of excess-solution checkers applied after tracking an overdetermined system.
"""
const ExcessCheckers = Vector{ExcessSolutionChecker}

clone_checker(c::ExcessSolutionChecker)::ExcessSolutionChecker =
    ExcessSolutionChecker(system_evaluator(c.system), c.A, c.perm, c.residual_tol)

function check_excess_solutions!(
        results::Vector{PathResult}, cs::ExcessCheckers,
        executor::AbstractExecutor = SerialExecutor(),
    )::Nothing
    for c in cs
        check_excess_solutions!(results, c, executor)
    end
    return nothing
end

function check_excess_range!(
        results::Vector{PathResult}, idxs::Vector{Int}, lo::Int, hi::Int,
        c::ExcessSolutionChecker,
    )::Nothing
    @inbounds for k in lo:hi
        i = idxs[k]
        results[i] = check_excess_solution(c, results[i])
    end
    return nothing
end

function check_excess_solutions!(
        results::Vector{PathResult}, c::ExcessSolutionChecker,
        executor::AbstractExecutor = SerialExecutor(),
    )::Nothing
    if executor isa ThreadedExecutor
        succ = findall(is_success, results)
        ns = length(succ)
        nt = min(local_ntasks(executor), ns)
        if nt > 1
            tasks = Vector{Task}(undef, nt - 1)
            for t in 2:nt
                lo = fld((t - 1) * ns, nt) + 1
                hi = fld(t * ns, nt)
                ct = clone_checker(c)
                tasks[t - 1] = Threads.@spawn check_excess_range!(results, succ, lo, hi, ct)
            end
            try
                check_excess_range!(results, succ, 1, fld(ns, nt), c)
            catch
                wait_all(Returns(nothing), tasks)
                rethrow()
            end
            wait_tasks(tasks)
            return nothing
        end
    end
    for i in eachindex(results)
        results[i] = check_excess_solution(c, results[i])
    end
    return nothing
end
