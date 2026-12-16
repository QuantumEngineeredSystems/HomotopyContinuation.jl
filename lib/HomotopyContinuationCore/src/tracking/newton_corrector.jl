@enumx CorrectorCode::Int8 begin
    NEWT_CONVERGED
    NEWT_TERMINATED
    NEWT_MAX_ITERS
    NEWT_SINGULARITY
end

struct NewtonCorrectorResult
    return_code::CorrectorCode.T
    accuracy::Float64
    iters::Int
    ω::Float64
    θ::Float64
    μ_low::Float64
    norm_Δx₀::Float64
end

mutable struct NewtonCorrector
    const a::Float64
    const h_a::Float64
    const sqrt_1m2ha::Float64
    const Δx::FSVec{ComplexF64}
    const r::FSVec{ComplexF64}
    const r̄::FSVec{ComplexF64}
    const x_ext::FSVec{ComplexDF64}
    const extended::ExtendedLinearWorkspace
    full_extended_precision::Bool
end

function NewtonCorrector(
        a::Float64, n::Int, m::Int,
        extended::ExtendedLinearWorkspace = ExtendedLinearWorkspace(m == n ? n : 0),
    )
    h_a = newton_convergence_h(a)
    sqrt_1m2ha = sqrt(1.0 - 2.0 * h_a)
    return NewtonCorrector(
        a, h_a, sqrt_1m2ha,
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        extended,
        false,
    )
end

const NEWTON_MAX_ITERS = 11

@inline function evaluate_residual!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64}, t::ComplexF64,
        extended::Bool,
    )::Nothing
    if extended
        copy_df64!(NC.x_ext, x)
        evaluate!(NC.r, H, NC.x_ext, t)
    else
        evaluate!(NC.r, H, x, t)
    end
    return nothing
end

@inline function linearize!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64}, t::ComplexF64,
        J::Jacobian, extended::Bool,
    )::Nothing
    evaluate_and_jacobian!(NC.r, J.workspace.A, H, x, t)
    updated!(J)
    if extended
        r_mem = NC.r.mem
        r̄_mem = NC.r̄.mem
        @inbounds @simd for i in eachindex(r_mem, r̄_mem)
            r̄_mem[i] = r_mem[i]
        end
        evaluate_residual!(NC, H, x, t, true)
    end
    return nothing
end

# One Newton correction Δx = H_x⁻¹ H computed entirely in double-double precision.
# `NC.Δx` is poisoned with `NaN` first so a failed solve cannot leak a stale step.
function extended_newton_correction!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Bool
    fill!(NC.Δx, complex(NaN, NaN))
    n = length(x)
    W = NC.extended
    (extended_supported(H, n) && size(W.A, 1) == n) || return false
    copy_df64!(NC.x_ext, x)
    updated!(W)
    evaluate_and_jacobian!(W.residual, W.A, H, NC.x_ext, t)
    extended_factorize!(W) || return false
    extended_ldiv!(W) || return false
    Δx_mem = NC.Δx.mem
    corr_mem = W.correction.mem
    @inbounds for i in 1:n
        Δx_mem[i] = ComplexF64(corr_mem[i])
    end
    NC.full_extended_precision = true
    return true
end

# `extended_newton_correction!` plus Float64 workspace bookkeeping so downstream
# routines in the same step see the rounded Jacobian and residual.
function full_precision_correction!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        t::ComplexF64, J::Jacobian,
    )::Bool
    ok = extended_newton_correction!(NC, H, x, t)
    J.factorizations += 1
    J.ldivs += 1
    if ok
        W = NC.extended
        A_dst = J.workspace.A.mem
        A_src = W.A.mem
        @inbounds for i in eachindex(A_dst, A_src)
            A_dst[i] = ComplexF64(A_src[i])
        end
        r_dst = NC.r.mem
        r_src = W.residual.mem
        @inbounds for i in eachindex(r_dst, r_src)
            r_dst[i] = ComplexF64(r_src[i])
        end
        updated!(J)
    else
        fill!(NC.Δx, complex(NaN, NaN))
    end
    return ok
end

# Residual-only double-double solve reusing `NC.extended`'s factored LU; falls back to
# `full_precision_correction!` if the backward-error check fails.
function extended_residual_correction!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        t::ComplexF64, J::Jacobian,
    )::Bool
    n = length(x)
    W = NC.extended
    if extended_supported(H, n) && size(W.A, 1) == n && W.factorized
        copy_df64!(NC.x_ext, x)
        evaluate!(W.residual, H, NC.x_ext, t)
        if extended_ldiv!(W)
            J.ldivs += 1
            Δx_mem = NC.Δx.mem
            corr_mem = W.correction.mem
            r_dst = NC.r.mem
            r_src = W.residual.mem
            @inbounds for i in 1:n
                Δx_mem[i] = ComplexF64(corr_mem[i])
                r_dst[i] = ComplexF64(r_src[i])
            end
            return true
        end
    end
    return full_precision_correction!(NC, H, x, t, J)
end

# Residual-only refinement of `NC.Δx`; escalates to `full_precision_correction!` when
# refinement diverges, becomes non-finite, or misses `tol` (unless `r == 0` with finite `Δx`).
function refine_newton_correction!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        t::ComplexF64, J::Jacobian, norm::WeightedNorm, tol::Float64,
    )::Nothing
    if NC.full_extended_precision
        full_precision_correction!(NC, H, x, t, J)
        return nothing
    end
    res = iterative_refinement!(NC.Δx, J.workspace, NC.r, norm, tol, 6)
    extended_supported(H, length(x)) || return nothing
    if (res.diverged || !isfinite(res.accuracy) || res.accuracy > tol) &&
            (!all(iszero, NC.r) || !all(isfinite, NC.Δx))
        full_precision_correction!(NC, H, x, t, J)
    end
    return nothing
end

@inline function solve_newton_step!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        t::ComplexF64, J::Jacobian, norm::WeightedNorm,
        extended_precision::Bool, tol::Float64,
    )::Nothing
    if extended_precision && NC.full_extended_precision
        full_precision_correction!(NC, H, x, t, J)
    else
        linearize!(NC, H, x, t, J, extended_precision)
        LA.ldiv!(NC.Δx, J, NC.r, norm)
        extended_precision && refine_newton_correction!(NC, H, x, t, J, norm, tol)
    end
    return nothing
end

@inline function solve_newton_residual!(
        NC::NewtonCorrector, H::HomotopyEvaluator, x::FSVec{ComplexF64},
        t::ComplexF64, J::Jacobian, norm::WeightedNorm,
        extended_precision::Bool, tol::Float64,
    )::Nothing
    if extended_precision && NC.full_extended_precision
        extended_residual_correction!(NC, H, x, t, J)
    else
        evaluate_residual!(NC, H, x, t, extended_precision)
        LA.ldiv!(NC.Δx, J, NC.r, norm)
        extended_precision && refine_newton_correction!(NC, H, x, t, J, norm, tol)
    end
    return nothing
end

function extended_prec_refinement_step!(
        x̄::FSVec{ComplexF64},
        NC::NewtonCorrector,
        H::HomotopyEvaluator,
        x::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
        simple_newton_step::Bool,
    )::Float64
    n = length(x̄)
    (length(x) == n && length(NC.Δx) == n) || throw_linalg_dim_mismatch()
    solve_newton_step!(NC, H, x, t, J, norm, true, 1.0e-8)

    x̄_mem = x̄.mem
    x_mem = x.mem
    Δx_mem = NC.Δx.mem
    @inbounds @simd for i in 1:n
        x̄_mem[i] = x_mem[i] - Δx_mem[i]
    end
    all(isfinite, x̄) || return NaN

    if simple_newton_step
        solve_newton_residual!(NC, H, x̄, t, J, norm, true, 1.0e-8)
    end

    return norm(NC.Δx)
end

function newton!(
        x̄::FSVec{ComplexF64},
        NC::NewtonCorrector,
        H::HomotopyEvaluator,
        x₀::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
        ω::Float64,
        μ::Float64,
        first_correction::Bool,
        extended_precision::Bool = false,
        accurate_μ::Bool = false,
    )::NewtonCorrectorResult
    a = NC.a
    h_a = NC.h_a
    sqrt_1m2ha = NC.sqrt_1m2ha
    Δx = NC.Δx
    r = NC.r
    n = length(x̄)
    (length(x₀) == n && length(Δx) == n) || throw_linalg_dim_mismatch()
    x̄_mem = x̄.mem
    x₀_mem = x₀.mem
    Δx_mem = Δx.mem

    @inbounds @simd for i in 1:n
        x̄_mem[i] = x₀_mem[i]
    end

    μ_low = NaN
    norm_Δx₀ = 0.0
    norm_Δx_prev = 0.0
    θ = 0.0
    ā = a

    for k in 0:(NEWTON_MAX_ITERS - 1)
        # For larger systems where O(n³) LU dominates, reuse the factored Jacobian from
        # k = 0 inside the smooth quadratic basin. Keep the contraction guard
        # (0.1 * ā <= 0.05) strictly below the singular multiplicity-m chord floor
        # ((m - 1)/m)^m >= 0.25 so singular roots always fall back to a fresh
        # factorization and preserve rejection/`ω` semantics.
        used_chord = n >= 8 && !extended_precision && (
            (!first_correction && k == 1 && isfinite(ω) && ω * norm_Δx_prev < 0.05 * a) ||
                (k >= 2 && isfinite(θ) && θ < 0.05 * ā && norm_Δx_prev > eps())
        )
        fresh_jac = true
        if used_chord
            solve_newton_residual!(NC, H, x̄, t, J, norm, false, ā^2)
            norm_Δx = norm(Δx)
            if !isfinite(norm_Δx) || (norm_Δx_prev > eps() && norm_Δx > 0.1 * ā * norm_Δx_prev)
                solve_newton_step!(NC, H, x̄, t, J, norm, false, ā^2)
                norm_Δx = norm(Δx)
            else
                fresh_jac = false
            end
        else
            solve_newton_step!(NC, H, x̄, t, J, norm, extended_precision, ā^2)
            norm_Δx = norm(Δx)
        end

        if !isfinite(norm_Δx)
            return NewtonCorrectorResult(
                CorrectorCode.NEWT_SINGULARITY, norm_Δx, k + 1, ω, θ, μ_low, norm_Δx₀,
            )
        end

        unchanged = true
        @inbounds for i in 1:n
            old = x̄_mem[i]
            new = old - Δx_mem[i]
            unchanged &= isequal(old, new)
            x̄_mem[i] = new
        end

        if k == 0
            norm_Δx₀ = norm_Δx
            if !first_correction && 0.125 * norm_Δx₀ * ω > h_a
                return NewtonCorrectorResult(
                    CorrectorCode.NEWT_TERMINATED, norm_Δx, k + 1, ω, θ, μ_low, norm_Δx₀,
                )
            end
        else
            # Update ω at k=1 only: later iterations have tiny corrections where
            # numerical noise dominates the ratio ‖Δx_k‖/‖Δx_{k-1}‖²
            if k == 1 && norm_Δx_prev > eps()
                norm_Δx_prev_sq = norm_Δx_prev * norm_Δx_prev
                ω = 2.0 * norm_Δx / norm_Δx_prev_sq
            end
            if norm_Δx_prev > eps()
                θ = norm_Δx / norm_Δx_prev
            else
                θ = 0.0
            end

            if θ > ā
                return NewtonCorrectorResult(
                    CorrectorCode.NEWT_TERMINATED, norm_Δx, k + 1, ω, θ, μ_low, norm_Δx₀,
                )
            end
        end

        norm_Δx_sq = norm_Δx * norm_Δx
        if ω * norm_Δx_sq < 2.0 * μ * sqrt_1m2ha
            full_ext_branch = extended_precision && NC.full_extended_precision
            if full_ext_branch
                # Probe whether Float64 precision has recovered so `update_precision!`
                # can downgrade. Require both a small Float64 correction and a
                # well-conditioned Float64 Jacobian (a tiny residual at the root can
                # mask κ(J) ~ 1e16). `J` is overwritten by the probe, so recompute the
                # extended correction afterward.
                evaluate_and_jacobian!(NC.r̄, J.workspace.A, H, x̄, t)
                updated!(J)
                LA.ldiv!(Δx, J, NC.r̄, norm)
                μ_low = norm(Δx)
                κ = LA.cond(J.workspace)
                (isfinite(μ_low) && isfinite(κ) && κ < 1.0e12) || (μ_low = Inf)
                full_precision_correction!(NC, H, x̄, t, J)
                norm_Δx_next = norm(Δx)
            elseif unchanged && fresh_jac
                if extended_precision
                    LA.ldiv!(Δx, J, NC.r̄, norm)
                    μ_low = norm(Δx)
                    isfinite(μ_low) || (μ_low = Inf)
                end
                norm_Δx_next = norm_Δx
            else
                if !fresh_jac
                    # Polish x̄ with one cheap chord back-solve before the final Jacobian
                    # evaluation so J(x̄) and downstream predictor tangents are full precision.
                    evaluate_residual!(NC, H, x̄, t, false)
                    LA.ldiv!(Δx, J, r, norm)
                    norm_chord = norm(Δx)
                    if isfinite(norm_chord) && norm_chord < 0.5 * norm_Δx
                        @inbounds @simd for i in 1:n
                            x̄_mem[i] -= Δx_mem[i]
                        end
                    end
                end
                # Final accuracy solve without row scaling: the accuracy estimate
                # should reflect the unscaled residual, not the preconditioned one.
                evaluate_and_jacobian!(r, J.workspace.A, H, x̄, t)
                updated!(J)

                if extended_precision
                    LA.ldiv!(Δx, J, r, norm)
                    μ_low = norm(Δx)
                    isfinite(μ_low) || (μ_low = Inf)
                    evaluate_residual!(NC, H, x̄, t, true)
                end
                LA.ldiv!(Δx, J, r)
                if extended_precision
                    refine_newton_correction!(NC, H, x̄, t, J, norm, ā^2)
                    if !full_ext_branch && NC.full_extended_precision
                        μ_low = Inf
                    end
                end
                norm_Δx_next = norm(Δx)
            end

            if !isfinite(norm_Δx_next)
                return NewtonCorrectorResult(
                    CorrectorCode.NEWT_SINGULARITY, norm_Δx_next, k + 2, ω, θ, μ_low, norm_Δx₀,
                )
            end

            if norm_Δx_next > sqrt(norm_Δx)
                return NewtonCorrectorResult(
                    CorrectorCode.NEWT_TERMINATED,
                    norm_Δx_next,
                    k + 2,
                    ω,
                    θ,
                    μ_low,
                    norm_Δx₀,
                )
            end

            if full_ext_branch || !unchanged || !fresh_jac
                @inbounds @simd for i in 1:n
                    x̄_mem[i] -= Δx_mem[i]
                end

                if norm_Δx_next > 2.0 * μ && extended_precision
                    solve_newton_residual!(NC, H, x̄, t, J, norm, true, ā^2)
                    if !full_ext_branch && NC.full_extended_precision
                        μ_low = Inf
                    end
                    μ = norm(Δx)
                elseif norm_Δx_next > 2.0 * μ || accurate_μ
                    if extended_precision && NC.full_extended_precision
                        extended_residual_correction!(NC, H, x̄, t, J)
                    else
                        evaluate_residual!(NC, H, x̄, t, false)
                        LA.ldiv!(Δx, J, r, norm)
                    end
                    μ = norm(Δx)
                else
                    μ = norm_Δx_next
                end
            elseif extended_precision && !(norm_Δx_next > 2.0 * μ) && accurate_μ
                μ = μ_low
            else
                μ = norm_Δx_next
            end
            if !isfinite(μ)
                return NewtonCorrectorResult(
                    CorrectorCode.NEWT_SINGULARITY, μ, k + 2, ω, θ, μ_low, norm_Δx₀,
                )
            end

            if k == 0 && norm_Δx_sq > eps()^2
                ω_new = 2.0 * norm_Δx / (norm_Δx_next * norm_Δx_next)
                if ω_new < ω
                    ω = ω_new
                else
                    ω = max(0.25 * ω, 0.1)
                end
            end

            return NewtonCorrectorResult(
                CorrectorCode.NEWT_CONVERGED,
                max(μ, eps()),
                k + 2,
                ω,
                θ,
                μ_low,
                norm_Δx₀,
            )
        end

        norm_Δx_prev = norm_Δx
        if k >= 1
            ā = ā * ā
        end
    end

    return NewtonCorrectorResult(
        CorrectorCode.NEWT_MAX_ITERS, max(μ, eps()), NEWTON_MAX_ITERS, ω, θ, μ_low, norm_Δx₀,
    )
end

# Exact or near-exact start points give a vanishing Newton update, so ω and μ
# are estimated from a perturbed point.
function init_newton!(
        x̄::FSVec{ComplexF64},
        NC::NewtonCorrector,
        H::HomotopyEvaluator,
        x₀::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
        extended_precision::Bool = false,
    )::Tuple{Bool, Float64, Float64, Bool}
    a = NC.a
    Δx = NC.Δx
    r = NC.r
    n = length(x̄)
    (length(x₀) == n && length(Δx) == n && length(norm.weights) == n) ||
        throw_linalg_dim_mismatch()
    x̄_mem = x̄.mem
    x₀_mem = x₀.mem
    Δx_mem = Δx.mem
    w_mem = norm.weights.mem

    solve_newton_step!(NC, H, x₀, t, J, norm, extended_precision, 1.0e-8)
    v = norm(Δx) + eps()

    # Perturb from x₀ directly: using x₀ - Δx would couple the perturbation
    # direction to the Newton correction quality
    @inbounds @simd for i in 1:n
        x̄_mem[i] = x₀_mem[i]
    end

    ε = sqrt(v)
    ω = NaN
    μ = NaN
    valid = false
    jacobian_fresh = false

    for attempt in 1:3
        @inbounds @simd for i in 1:n
            x̄_mem[i] = x₀_mem[i] + ε * w_mem[i]
        end

        reused_x0_jac = attempt == 1 && isfinite(v) && ε <= 1.0e-4
        if reused_x0_jac
            solve_newton_residual!(NC, H, x̄, t, J, norm, extended_precision, 1.0e-8)
        else
            solve_newton_step!(NC, H, x̄, t, J, norm, extended_precision, 1.0e-8)
        end
        norm_Δx₀ = norm(Δx)

        if isnan(norm_Δx₀)
            ε = ε * sqrt(ε)
            continue
        end

        @inbounds @simd for i in 1:n
            x̄_mem[i] -= Δx_mem[i]
        end

        # The Jacobian of the first step is reused because it changes slowly over
        # small corrections.
        solve_newton_residual!(NC, H, x̄, t, J, norm, extended_precision, 1.0e-8)
        norm_Δx₁ = norm(Δx) + eps()  # prevent zero-division in ω estimate

        if norm_Δx₁ < a * norm_Δx₀
            @inbounds @simd for i in 1:n
                x̄_mem[i] -= Δx_mem[i]
            end

            ω = 2.0 * norm_Δx₁ / (norm_Δx₀^2)
            μ = norm_Δx₁

            if ω * μ > a^7
                result = newton!(
                    x̄, NC, H, x̄, t, J, norm, ω, a^7 / ω, true, extended_precision, true,
                )
                if result.return_code == CorrectorCode.NEWT_CONVERGED
                    ω = result.ω
                    μ = result.accuracy
                    valid = true
                    break
                else
                    valid = false
                end
            else
                valid = true
                jacobian_fresh = reused_x0_jac && ε <= 1.0e-7 && norm_Δx₀ <= 10.0 * ε
                break
            end
        else
            ε = ε * sqrt(ε)
        end
    end

    if !valid
        copyto!(x̄, x₀)
        return (false, NaN, NaN, false)
    end

    return (true, ω, μ, jacobian_fresh)
end
