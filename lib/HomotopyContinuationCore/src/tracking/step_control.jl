"""
    newton_convergence_h(a)

The Kantorovich quantity `h(a) = 2a(√(4a² + 1) - 2a)` of a Newton contraction factor `a`.
"""
@inline function newton_convergence_h(a::T)::T where {T <: AbstractFloat}
    return 2a * (sqrt(4a^2 + 1) - 2a)
end

"""
    NewtonIterate

Verdict on one Newton iterate: `CONTINUE` iterating, the iterate is `DIVERGING`, or it
has `CONTRACTED` so that one verification correction decides acceptance.
"""
@enumx NewtonIterate::Int8 begin
    CONTINUE
    DIVERGING
    CONTRACTED
end

"""
    newton_iterate(k, norm_Δx, norm_Δx_prev, ω, ā, μ, h_a, sqrt_1m2ha, first_correction,
        ω_floor) -> (verdict::NewtonIterate.T, ω, θ, ā)

Classify the Newton correction of norm `norm_Δx` at the zero-based iteration `k`, given
the previous correction norm, the curvature estimate `ω`, the contraction bound `ā`, the
accuracy target `μ`, `h_a = newton_convergence_h(a)` and `sqrt_1m2ha = √(1 - 2h_a)`.
`ω` is re-estimated at `k == 1` only when `norm_Δx_prev > ω_floor`, the size below which the
precision of the correction makes the estimate noise. Returns the updated `ω`, the
contraction ratio `θ` and the bound `ā` for the next iteration.
"""
@inline function newton_iterate(
        k::Integer, norm_Δx::T, norm_Δx_prev::T, ω::T, ā::T, μ::T, h_a::T, sqrt_1m2ha::T,
        first_correction::Bool, ω_floor::T,
    )::Tuple{NewtonIterate.T, T, T, T} where {T <: AbstractFloat}
    θ = zero(T)
    if k == 0
        if !first_correction && T(0.125) * norm_Δx * ω > h_a
            return (NewtonIterate.DIVERGING, ω, θ, ā)
        end
    else
        if k == 1 && norm_Δx_prev > ω_floor
            ω = 2 * norm_Δx / (norm_Δx_prev * norm_Δx_prev)
        end
        θ = norm_Δx_prev > eps(T) ? norm_Δx / norm_Δx_prev : zero(T)
        θ > ā && return (NewtonIterate.DIVERGING, ω, θ, ā)
    end
    if ω * (norm_Δx * norm_Δx) < 2 * μ * sqrt_1m2ha
        return (NewtonIterate.CONTRACTED, ω, θ, ā)
    end
    return (NewtonIterate.CONTINUE, ω, θ, k >= 1 ? ā * ā : ā)
end

"""
    verify_newton(k, norm_Δx, norm_Δx_next, ω) -> (verified::Bool, ω)

Accept the iterate that contracted at iteration `k` with correction norm `norm_Δx` when the
finite verification correction `norm_Δx_next` satisfies `norm_Δx_next ≤ √norm_Δx`. Returns
the curvature estimate refined by the verification.
"""
@inline function verify_newton(
        k::Integer, norm_Δx::T, norm_Δx_next::T, ω::T,
    )::Tuple{Bool, T} where {T <: AbstractFloat}
    norm_Δx_next > sqrt(norm_Δx) && return (false, ω)
    if k == 0 && norm_Δx * norm_Δx > eps(T)^2
        ω_new = 2 * norm_Δx / (norm_Δx_next * norm_Δx_next)
        ω = ω_new < ω ? ω_new : max(T(0.25) * ω, T(0.1))
    end
    return (true, ω)
end

"""
    use_chord(k, first_correction, ω, norm_Δx_prev, θ, ā, a)

Whether the Newton correction at the zero-based iteration `k` may reuse the factored
Jacobian of the previous iteration, because the iteration is deep in the quadratic basin.
"""
@inline function use_chord(
        k::Integer, first_correction::Bool, ω::T, norm_Δx_prev::T, θ::T, ā::T, a::T,
    )::Bool where {T <: AbstractFloat}
    return (!first_correction && k == 1 && isfinite(ω) && ω * norm_Δx_prev < T(0.05) * a) ||
        (k >= 2 && isfinite(θ) && θ < T(0.05) * ā && norm_Δx_prev > eps(T))
end

"""
    chord_rejected(norm_Δx, norm_Δx_prev, ā)

Whether a chord correction of norm `norm_Δx` contracts too weakly to be kept, so the
correction is recomputed with a fresh Jacobian.
"""
@inline function chord_rejected(norm_Δx::T, norm_Δx_prev::T, ā::T)::Bool where {T <: AbstractFloat}
    return !isfinite(norm_Δx) || (norm_Δx_prev > eps(T) && norm_Δx > T(0.1) * ā * norm_Δx_prev)
end

"""
    accepted_ω(ω_newton, ω)

The curvature estimate kept after an accepted step whose corrector returned `ω_newton`
while the path carried `ω`.
"""
@inline accepted_ω(ω_newton::T, ω::T) where {T <: AbstractFloat} = max(ω_newton, T(0.5) * ω, T(0.1))

"""
    trust_region_step(τ, dist_to_target, β_τ, strict_β_τ, max_step_size)

The step allowed by the predictor's trust region `τ`, with the stricter `strict_β_τ` once the
target lies within `β_τ τ`.
"""
@inline function trust_region_step(
        τ::T, dist_to_target::T, β_τ::T, strict_β_τ::T, max_step_size::T,
    )::T where {T <: AbstractFloat}
    β = dist_to_target < β_τ * τ ? strict_β_τ : β_τ
    return nanmin(β * τ, max_step_size)
end

"""
    accepted_step_size(ω, ω_prev, e, p, τ_step, Δs_prev, last_failed, h_a_step, β_ω)

The next step after an accepted step of length `Δs_prev`, from the curvature `ω` (extrapolated
from `ω_prev`), the local error coefficient `e` of the order-`p` predictor, the trust-region
step `τ_step` and whether the steps before the accepted one failed.
"""
@inline function accepted_step_size(
        ω::T, ω_prev::T, e::T, p::Integer, τ_step::T, Δs_prev::T, last_failed::Bool,
        h_a_step::T, β_ω::T,
    )::T where {T <: AbstractFloat}
    ω̂ = clamp(ω + 2 * (ω - ω_prev), ω, 8 * ω)
    Δs₁ = isfinite(e) && e > 0 && isfinite(ω̂) ? nthroot(h_a_step / (ω̂ * e), p) / β_ω : T(Inf)
    Δs = nanmin(Δs₁, τ_step)
    Δs_prev > 0 && (Δs = min(Δs, 10 * Δs_prev))
    last_failed && (Δs = min(Δs, Δs_prev))
    return Δs
end

"""
    rejected_step_size(Δs, θ, iters, singular, p, a, β_a)

The next step after a rejected step of length `Δs` whose corrector stopped after `iters`
corrections with contraction ratio `θ`; `singular` marks a corrector that broke down.
"""
@inline function rejected_step_size(
        Δs::T, θ::T, iters::Integer, singular::Bool, p::Integer, a::T, β_a::T,
    )::T where {T <: AbstractFloat}
    j = iters - 2
    Θ_j = j > 0 ? nthroot(θ, 1 << j) : θ
    h_Θ_j = newton_convergence_h(Θ_j)
    h_half_a = newton_convergence_h(T(0.5) * β_a * a)
    if !isfinite(h_Θ_j) || singular || iters <= 1 || h_Θ_j < h_half_a
        return T(0.25) * Δs
    end
    return nthroot((sqrt(1 + 2 * h_half_a) - 1) / (sqrt(1 + 2 * h_Θ_j) - 1), p) * Δs
end
