@enumx PredictionMethod::Int8 begin
    PADE21
    HERMITE
end

mutable struct Predictor
    method::PredictionMethod.T
    const order::Int
    trust_region::Float64
    local_error::Float64
    cond_H_x::Float64
    const tx3::TaylorVector{4, ComplexF64}        # rows 1-4 = x0,x1,x2,x3
    const tv2::TaylorVector{3, ComplexF64}
    t::ComplexF64
    tx_norm::NTuple{4, Float64}
    const xtemp::FSVec{ComplexF64}
    const u::FSVec{ComplexF64}
    const prev_tx1::TaylorVector{2, ComplexF64}   # Previous [x, dx] for Hermite
    prev_t::ComplexF64
    winding_number::Int
end

function Predictor(m::Int, n::Int)
    return Predictor(
        PredictionMethod.PADE21,
        4,
        Inf,
        NaN,
        NaN,
        TaylorVector{4, ComplexF64}(n),
        TaylorVector{3, ComplexF64}(n),
        complex(NaN),
        (NaN, NaN, NaN, NaN),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        TaylorVector{2, ComplexF64}(n),
        complex(NaN),
        1,
    )
end

function reset_history!(pred::Predictor)::Nothing
    pred.t = complex(NaN)
    pred.prev_t = complex(NaN)
    pred.winding_number = 1
    pred.local_error = NaN
    return nothing
end

function update!(
        pred::Predictor,
        H::HomotopyEvaluator,
        x::FSVec{ComplexF64},
        t::ComplexF64,
        J::Jacobian,
        norm::WeightedNorm,
    )::Nothing
    u = pred.u
    xtemp = pred.xtemp
    n = length(x)

    m = pred.winding_number

    if !isnan(pred.t)
        @inbounds for i in 1:n
            pred.prev_tx1.data[1, i] = pred.tx3.data[1, i]
            pred.prev_tx1.data[2, i] = pred.tx3.data[2, i]
        end
        pred.prev_t = pred.t
    end
    pred.t = t

    @inbounds for i in 1:n
        pred.tx3.data[1, i] = x[i]
    end
    n0 = norm(x)

    taylor!(u, Val(1), H, x, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    δ = refinement_step!(xtemp, J.workspace, u, norm, false)
    pred.cond_H_x = δ / eps()
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, InfNorm(), 1.0e-10, 5)
    end
    @inbounds for i in 1:n
        pred.tx3.data[2, i] = xtemp[i]
    end
    n1 = norm(xtemp)

    if m > 1
        pred.tx_norm = (n0, n1, 0.0, 0.0)
        pred.method = PredictionMethod.HERMITE
        τ = n0 / max(n1, 1.0e-30)
        pred.trust_region = isfinite(τ) && τ > 0 ? τ : 1.0
        if isnan(pred.local_error)
            # Hermite-mode bootstrap: seed the initial local-error estimate from
            # the first-derivative scale rather than the Padé trust-region formula.
            pred.local_error = (n1 / max(n0, 1.0e-30))^3
        end
        return nothing
    end

    pred.method = PredictionMethod.PADE21

    @inbounds for i in 1:n
        pred.tv2.data[1, i] = pred.tx3.data[1, i]
        pred.tv2.data[2, i] = pred.tx3.data[2, i]
        pred.tv2.data[3, i] = zero(ComplexF64)
    end
    taylor!(u, Val(2), H, pred.tv2, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-10
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-10, 4)
    end
    @inbounds for i in 1:n
        pred.tx3.data[3, i] = xtemp[i]
    end
    n2 = norm(xtemp)

    # tx3 already has [x0, x1, x2, ?]; row 4 must be zero
    @inbounds for i in 1:n
        pred.tx3.data[4, i] = zero(ComplexF64)
    end
    taylor!(u, Val(3), H, pred.tx3, t)
    @inbounds for i in eachindex(u)
        u[i] = -u[i]
    end
    LA.ldiv!(xtemp, J, u)
    if δ > 1.0e-4
        iterative_refinement!(xtemp, J.workspace, u, norm, 1.0e-4, 3)
    end
    @inbounds for i in 1:n
        pred.tx3.data[4, i] = xtemp[i]
    end
    n3 = norm(xtemp)

    pred.tx_norm = (n0, n1, n2, n3)

    compute_trust_region!(pred)
    return nothing
end

function compute_trust_region!(pred::Predictor)::Nothing
    n = size(pred.tx3.data, 2)
    tau = Inf
    tol = 1.0e-14

    @inbounds for i in 1:n
        c1 = fast_abs(pred.tx3.data[2, i])
        c2 = fast_abs(pred.tx3.data[3, i])
        c3 = fast_abs(pred.tx3.data[4, i])

        lambda = max(1.0e-6, c1)
        c1n = c1 / lambda
        c2n = c2 / lambda^2
        c3n = c3 / lambda^3

        thresh = tol * max(c1n, c2n, c3n)
        if c1n <= thresh && c2n <= thresh && c3n <= thresh
            continue
        end
        if c2n <= thresh
            continue
        end
        if c3n > thresh
            tau_i = c2n / c3n / lambda
            tau = min(tau, tau_i)
        end
    end

    if !isfinite(tau)
        if pred.tx_norm[3] > 0 && pred.tx_norm[4] > 0
            tau = pred.tx_norm[3] / pred.tx_norm[4]
        else
            # A state-magnitude fallback collapses to zero on paths crossing x = 0 and
            # makes the local-error bootstrap infinite, so the radius is 1.
            tau = 1.0
        end
    end

    pred.trust_region = isfinite(tau) && tau > 0 ? tau : 1.0
    if isnan(pred.local_error)
        inv_tau = inv(pred.trust_region)
        pred.local_error = (inv_tau * inv_tau)^2
    end
    return nothing
end

function compute_local_error!(
        pred::Predictor,
        x_hat::FSVec{ComplexF64},
        x::FSVec{ComplexF64},
        norm::WeightedNorm,
        ds::Float64,
    )::Nothing
    if isnan(ds) || ds == 0.0
        pred.local_error = NaN
        return nothing
    end
    err = norm(x, x_hat)
    pred.local_error = err / ds^pred.order
    return nothing
end

function predict!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    if pred.method == PredictionMethod.HERMITE
        predict_hermite!(x_hat, pred, dt)
    else
        predict_pade21!(x_hat, pred, dt)
    end
    return nothing
end

function predict_pade21!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    n = length(x_hat)
    data = pred.tx3.data
    λ = pred.trust_region
    λ = isfinite(λ) && λ > 0 ? λ : 1.0
    λ2 = λ * λ
    λ3 = λ2 * λ
    tol = 1.0e-12
    tol2 = tol * tol

    @inbounds for i in 1:n
        x0 = data[1, i]
        x1 = data[2, i]
        x2 = data[3, i]
        x3 = data[4, i]

        c = fast_abs(x0)
        c1 = fast_abs(x1)
        c2 = fast_abs(x2)
        c3 = fast_abs(x3)
        τ = tol * sqrt(c * c + (c1 * λ)^2 + (c2 * λ2)^2 + (c3 * λ3)^2)

        if c3 * λ3 <= τ || c2 * λ2 <= τ
            x_hat[i] = x0 + dt * (x1 + dt * x2)
        else
            delta = 1 - dt * x3 / x2
            if abs2(delta) < tol2
                x_hat[i] = x0 + dt * (x1 + dt * x2)
            else
                x_hat[i] = x0 + dt * (x1 + dt * x2 / delta)
            end
        end
    end
    return nothing
end

# Singular paths (winding number m > 1) are predicted in the s-plane, s = t^{1/m}.
function predict_hermite!(
        x_hat::FSVec{ComplexF64},
        pred::Predictor,
        dt::ComplexF64,
    )::Nothing
    m = pred.winding_number
    t = pred.t
    prev_t = pred.prev_t
    t_target = t + dt

    prev_s = t_to_s(prev_t, m)
    s = t_to_s(t, m)
    s_target = t_to_s(t_target, m)

    prev_μ = m > 2 ? m * prev_s^(m - 1) : (m == 2 ? 2 * prev_s : 1.0 + 0.0im)
    μ = m > 2 ? m * s^(m - 1) : (m == 2 ? 2 * s : 1.0 + 0.0im)

    cubic_hermite!(x_hat, pred.prev_tx1, prev_s, prev_μ, pred.tx3, s, μ, s_target)
    return nothing
end

@inline function cubic_hermite(
        y0::ComplexF64, dy0::ComplexF64, s0::S,
        y1::ComplexF64, dy1::ComplexF64, s1::S,
        s_target::S,
    )::ComplexF64 where {S <: Union{Float64, ComplexF64}}
    u = (s_target - s0) / (s1 - s0)
    return (1 + 2u) * (1 - u)^2 * y0 + (s_target - s0) * (1 - u)^2 * dy0 +
        u^2 * (3 - 2u) * y1 + (s_target - s0) * u * (u - 1) * dy1
end

function cubic_hermite!(
        x_hat::FSVec{ComplexF64},
        ty0::TaylorVector{N0, ComplexF64}, s0::S, μ0::M,
        ty1::TaylorVector{N1, ComplexF64}, s1::S, μ1::M,
        s_target::S,
    )::Nothing where {N0, N1, S <: Union{Float64, ComplexF64}, M <: Union{Float64, ComplexF64}}
    @inbounds for i in eachindex(x_hat)
        x_hat[i] = cubic_hermite(
            ty0.data[1, i], μ0 * ty0.data[2, i], s0,
            ty1.data[1, i], μ1 * ty1.data[2, i], s1,
            s_target,
        )
    end
    return nothing
end

# Real positive t maps to the positive real root.
@inline function t_to_s(t::ComplexF64, m::Int)::ComplexF64
    r = fast_abs(t)
    if isreal(t) && real(t) > 0
        return complex(nthroot(r, m))
    else
        θ = mod(angle(t), 2π)
        return nthroot(r, m) * cis(θ / m)
    end
end
