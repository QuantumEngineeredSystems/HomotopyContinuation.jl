mutable struct Valuation
    const val_x::FSVec{Float64}
    const val_tẋ::FSVec{Float64}
    const Δval_x::FSVec{Float64}
    const Δval_tẋ::FSVec{Float64}
    # Slot 1 is older, slot 2 newer; rotated each update.
    const val_x_1::FSVec{Float64}
    const val_x_2::FSVec{Float64}
    const val_ẋ_1::FSVec{Float64}
    const val_ẋ_2::FSVec{Float64}
    const logẋ_1::FSVec{Float64}
    const logẋ_2::FSVec{Float64}
    logt_1::Float64
    logt_2::Float64
    samples::Int
end

function Valuation(n::Int)
    nanvec() = FSVec{Float64}(fill(NaN, n))
    return Valuation(
        nanvec(), nanvec(), nanvec(), nanvec(),
        nanvec(), nanvec(),
        nanvec(), nanvec(),
        nanvec(), nanvec(),
        NaN, NaN,
        0,
    )
end

function init!(val::Valuation)::Nothing
    for v in (
            val.val_x, val.val_tẋ, val.Δval_x, val.Δval_tẋ,
            val.val_x_1, val.val_x_2, val.val_ẋ_1, val.val_ẋ_2,
            val.logẋ_1, val.logẋ_2,
        )
        fill!(v, NaN)
    end
    val.logt_1 = NaN
    val.logt_2 = NaN
    val.samples = 0
    return nothing
end

@inline function finite_diff(
        f3::Float64, s3::Float64, f2::Float64, s2::Float64, f1::Float64, s1::Float64,
    )::Float64
    Δ1 = s3 - s1
    Δ2 = s3 - s2
    Δ12 = s1 - s2
    return (Δ2 * f1) / (Δ12 * Δ1) - ((Δ12 + Δ2) * f2) / (Δ12 * Δ2) - (Δ12 * f3) / (Δ1 * Δ2)
end

@inline function valuation_term(x::ComplexF64, ẋ::ComplexF64, t::Float64)::Float64
    r2 = abs2(x)
    r2 == 0.0 && return 0.0
    return t * (real(x) * real(ẋ) + imag(x) * imag(ẋ)) / r2
end

# ν = t l with l = Re(x̄ẋ)/|x|², dν/dt = l + t dl/dt, x̃2 = 2x₂ and
# dl/dt = (|ẋ|² + Re(x̄ x̃2) - 2 Re(x̄ẋ)²/|x|²) / |x|².
@inline function val_dval(
        x::ComplexF64, ẋ::ComplexF64, x̃2::ComplexF64, t::Float64,
    )::Tuple{Float64, Float64}
    r2 = abs2(x)
    r2 == 0.0 && return (0.0, 0.0)
    xẋ = real(x) * real(ẋ) + imag(x) * imag(ẋ)
    l = xẋ / r2
    ν = t * l
    xx̃2 = real(x) * real(x̃2) + imag(x) * imag(x̃2)
    ẋẋ = abs2(ẋ)
    dl_dt = (ẋẋ + xx̃2) / r2 - 2.0 * (l * l)
    dν_dt = l + t * dl_dt
    return (ν, dν_dt)
end

function estimate_winding_number(val::Valuation, n::Int, max_m::Int)::Tuple{Int, Float64}
    best_m = 1
    best_err = Inf
    @inbounds for m in 1:max_m
        err = check_winding_number(val, m, n)
        if err < best_err
            best_m = m
            best_err = err
        end
    end
    return (best_m, best_err)
end

function check_winding_number(val::Valuation, m::Int, n::Int)::Float64
    err = 0.0
    @inbounds for i in 1:n
        mv = m * val.val_tẋ[i]
        err = max(err, abs(round(mv) - mv))
    end
    return err
end

function is_finite(
        val::Valuation;
        finite_tol::Float64,
        zero_is_finite::Bool,
        max_winding_number::Int,
    )::Bool
    δ = inv(max_winding_number)
    n = length(val.val_x)
    @inbounds for i in 1:n
        val_xi = val.val_x[i]
        val_tẋi = val.val_tẋ[i]

        if abs(val_xi) < finite_tol
            if !(abs(val.Δval_x[i]) < finite_tol) || val_tẋi < 0.5 * δ
                return false
            end
        elseif zero_is_finite && val_xi > (δ - finite_tol)
            ε∞ = at_infinity_tol(val_xi, val_tẋi, val.Δval_x[i], val.Δval_tẋ[i])
            if !(ε∞ < finite_tol)
                return false
            end
        else
            return false
        end
    end
    return true
end

function update!(val::Valuation, pred::Predictor, t::Float64)::Nothing
    n = size(pred.tx3.data, 2)
    logt = log(t)
    use_fd = pred.winding_number > 1 && !isnan(val.logt_2)

    @inbounds for i in 1:n
        xi = pred.tx3.data[1, i]
        ẋi = pred.tx3.data[2, i]
        x2i = pred.tx3.data[3, i]
        x3i = pred.tx3.data[4, i]

        logẋi = log(abs(ẋi))

        if use_fd
            νi = valuation_term(xi, ẋi, t)
            Δνi = finite_diff(
                νi, logt, val.val_x_2[i], val.logt_2,
                val.val_x_1[i], val.logt_1
            )
            val.val_x[i] = νi
            val.Δval_x[i] = Δνi

            if iszero(ẋi)
                val.val_tẋ[i] = 1.0
                val.Δval_tẋ[i] = 0.0
            else
                val_ẋi = finite_diff(
                    logẋi, logt, val.logẋ_2[i], val.logt_2,
                    val.logẋ_1[i], val.logt_1
                )
                Δval_ẋi = finite_diff(
                    val_ẋi, logt, val.val_ẋ_2[i], val.logt_2,
                    val.val_ẋ_1[i], val.logt_1
                )
                val.val_tẋ[i] = val_ẋi + 1.0
                val.Δval_tẋ[i] = Δval_ẋi
            end
        else
            νi, ν1i = val_dval(xi, ẋi, 2.0 * x2i, t)
            val.val_x[i] = νi
            val.Δval_x[i] = t * ν1i

            val_ẋi, ν1_ẋi = val_dval(ẋi, 2.0 * x2i, 6.0 * x3i, t)
            val.val_tẋ[i] = val_ẋi + 1.0
            val.Δval_tẋ[i] = t * ν1_ẋi
        end

        val.val_x_1[i] = val.val_x_2[i]
        val.val_x_2[i] = val.val_x[i]
        val.val_ẋ_1[i] = val.val_ẋ_2[i]
        val.val_ẋ_2[i] = val.val_tẋ[i] - 1.0
        val.logẋ_1[i] = val.logẋ_2[i]
        val.logẋ_2[i] = logẋi
    end

    val.logt_1 = val.logt_2
    val.logt_2 = logt
    val.samples += 1
    return nothing
end
