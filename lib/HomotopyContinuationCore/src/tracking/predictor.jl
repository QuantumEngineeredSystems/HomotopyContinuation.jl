@enumx PredictionMethod::Int8 begin
    PADE21
    HERMITE
end

struct ExtendedPredictorWorkspace
    linear::ExtendedLinearWorkspace
    base::FSVec{ComplexDF64}
    tx3::TaylorVector{4, ComplexDF64}
    tv2::TaylorVector{3, ComplexDF64}
end

function ExtendedPredictorWorkspace(
        n::Int, linear::ExtendedLinearWorkspace,
    )::ExtendedPredictorWorkspace
    tx3 = TaylorVector{4, ComplexDF64}(n)
    tv2 = TaylorVector{3, ComplexDF64}(tx3.data)
    return ExtendedPredictorWorkspace(
        linear,
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        tx3,
        tv2,
    )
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
    const extended::ExtendedPredictorWorkspace
    used_extended_precision::Bool
end

function Predictor(
        m::Int, n::Int,
        ext_linear::ExtendedLinearWorkspace = ExtendedLinearWorkspace(m == n ? n : 0),
    )
    ext_n = size(ext_linear.A, 1)
    tx3 = TaylorVector{4, ComplexF64}(n)
    tv2 = TaylorVector{3, ComplexF64}(tx3.data)
    return Predictor(
        PredictionMethod.PADE21,
        4,
        Inf,
        NaN,
        NaN,
        tx3,
        tv2,
        complex(NaN),
        (NaN, NaN, NaN, NaN),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        TaylorVector{2, ComplexF64}(n),
        complex(NaN),
        1,
        ExtendedPredictorWorkspace(ext_n, ext_linear),
        false,
    )
end

function reset_history!(pred::Predictor)::Nothing
    pred.t = complex(NaN)
    pred.prev_t = complex(NaN)
    pred.winding_number = 1
    pred.local_error = NaN
    pred.used_extended_precision = false
    return nothing
end

function predictor_is_finite(pred::Predictor)::Bool
    tx3_mem = pred.tx3.data.mem
    n = size(pred.tx3.data, 2)
    if pred.winding_number > 1
        @inbounds for i in 1:n
            isfinite(tx3_mem[4 * i - 3]) && isfinite(tx3_mem[4 * i - 2]) || return false
        end
    else
        @inbounds for idx in eachindex(tx3_mem)
            isfinite(tx3_mem[idx]) || return false
        end
    end
    return true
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
        inv_λ = inv(lambda)
        c1n = c1 * inv_λ
        c2n = (c2 * inv_λ) * inv_λ
        c3n = (c3 * inv_λ) * inv_λ * inv_λ

        thresh = tol * max(c1n, c2n, c3n)
        if c1n <= thresh && c2n <= thresh && c3n <= thresh
            continue
        end
        if c2n <= thresh
            continue
        end
        if c3n > thresh
            tau_i = c2 / c3
            tau = min(tau, tau_i)
        end
    end

    if !isfinite(tau)
        if pred.tx_norm[3] > 0 && pred.tx_norm[4] > 0
            tau = pred.tx_norm[3] / pred.tx_norm[4]
        elseif iszero(pred.tx_norm[2]) && iszero(pred.tx_norm[3]) && iszero(pred.tx_norm[4])
            # A constant path has zero drift and curvature; keep `tau` finite so the
            # local-error bootstrap `inv(tau)^4` stays positive and does not fall back.
            tau = inv(eps())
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

@noinline function predict_pade21_scaled(
        x0::ComplexF64,
        x1::ComplexF64,
        x2::ComplexF64,
        x3::ComplexF64,
        dt::ComplexF64,
        λ::Float64,
        tol::Float64,
        tol2::Float64,
    )::ComplexF64
    c0 = fast_abs(x0)
    a1 = fast_abs(x1)
    a2 = fast_abs(x2)
    a3 = fast_abs(x3)
    isnan(c0 + a1 + a2 + a3) && return complex(NaN, NaN)
    c1 = a1 * λ
    c2 = (a2 * λ) * λ
    c3 = ((a3 * λ) * λ) * λ
    scale = max(c0, c1, c2, c3)
    if !isfinite(scale) || iszero(scale)
        return x0 + dt * (x1 + dt * x2)
    end
    inv_s = inv(scale)
    τ = tol * scale * sqrt((c0 * inv_s)^2 + (c1 * inv_s)^2 + (c2 * inv_s)^2 + (c3 * inv_s)^2)
    if c3 <= τ || c2 <= τ
        return x0 + dt * (x1 + dt * x2)
    end
    delta = 1.0 - (dt * x3) * op_inv(x2)
    if !(isfinite(delta) && abs2(delta) >= tol2)
        return x0 + dt * (x1 + dt * x2)
    end
    return x0 + dt * (x1 + dt * (x2 * op_inv(delta)))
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
    tol = 1.0e-12
    tol2 = tol * tol
    if !(1.0e-45 <= λ <= 1.0e45)
        @inbounds for i in 1:n
            x_hat[i] = predict_pade21_scaled(
                data[1, i], data[2, i], data[3, i], data[4, i], dt, λ, tol, tol2,
            )
        end
        return nothing
    end
    λ2 = λ * λ
    λ4 = λ2 * λ2
    λ6 = λ4 * λ2

    @inbounds for i in 1:n
        x0 = data[1, i]
        x1 = data[2, i]
        x2 = data[3, i]
        x3 = data[4, i]

        c2_sq = abs2(x2) * λ4
        c3_sq = abs2(x3) * λ6
        sum_sq = abs2(x0) + abs2(x1) * λ2 + c2_sq + c3_sq

        if isnan(sum_sq)
            x_hat[i] = complex(NaN, NaN)
        elseif sum_sq < 1.0e-270 || isinf(sum_sq)
            x_hat[i] = predict_pade21_scaled(x0, x1, x2, x3, dt, λ, tol, tol2)
        else
            τ_sq = tol2 * sum_sq
            if c3_sq <= τ_sq || c2_sq <= τ_sq
                x_hat[i] = x0 + dt * (x1 + dt * x2)
            else
                delta = 1.0 - (dt * x3) * op_inv(x2)
                if !(isfinite(delta) && abs2(delta) >= tol2)
                    x_hat[i] = x0 + dt * (x1 + dt * x2)
                else
                    x_hat[i] = x0 + dt * (x1 + dt * (x2 * op_inv(delta)))
                end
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
    ds_t = s_target - s0
    u = ds_t / (s1 - s0)
    om_u = 1 - u
    om_u2 = om_u * om_u
    return (1 + 2u) * om_u2 * y0 + (ds_t * om_u2) * dy0 +
        (u * u) * (3 - 2u) * y1 + (ds_t * u * (u - 1)) * dy1
end

function cubic_hermite!(
        x_hat::FSVec{ComplexF64},
        ty0::TaylorVector{N0, ComplexF64}, s0::S, μ0::M,
        ty1::TaylorVector{N1, ComplexF64}, s1::S, μ1::M,
        s_target::S,
    )::Nothing where {N0, N1, S <: Union{Float64, ComplexF64}, M <: Union{Float64, ComplexF64}}
    ds_t = s_target - s0
    u = ds_t / (s1 - s0)
    om_u = 1 - u
    om_u2 = om_u * om_u
    h00 = (1 + 2u) * om_u2
    h10 = (ds_t * om_u2) * μ0
    h01 = (u * u) * (3 - 2u)
    h11 = (ds_t * u * (u - 1)) * μ1
    @inbounds for i in eachindex(x_hat)
        x_hat[i] = h00 * ty0.data[1, i] + h10 * ty0.data[2, i] +
            h01 * ty1.data[1, i] + h11 * ty1.data[2, i]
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
