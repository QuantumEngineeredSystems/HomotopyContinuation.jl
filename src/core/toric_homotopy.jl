# H(x,t) = F(x; p(t)) with p_j(t) = c_j t^{w_j}; at t = 0 only w = 0 monomials survive.

struct ToricHomotopy <: AbstractHomotopy
    system::SystemEvaluator
    system_coeffs::FSVec{ComplexF64}
    weights::FSVec{Float64}
    d2_weights::FSVec{Float64}
    d3_weights::FSVec{Float64}
    nonzero_indices::FSVec{Int}
    n_nonzero::Base.RefValue{Int}
    coeffs::FSVec{ComplexF64}            # p₀ = c_j * t^{w_j}
    dt_coeffs::FSVec{ComplexF64}         # p₁ = w_j * c_j * t^{w_j-1}
    d2t_coeffs::FSVec{ComplexF64}        # p₂ = w(w-1)/2 * c_j * t^{w_j-2}
    d3t_coeffs::FSVec{ComplexF64}        # p₃ = w(w-1)(w-2)/6 * c_j * t^{w_j-3}
    t_cache::Base.RefValue{ComplexF64}
    dt_cache::Base.RefValue{ComplexF64}
    d2t_cache::Base.RefValue{ComplexF64}
    d3t_cache::Base.RefValue{ComplexF64}
    tp2::TaylorVector{3, ComplexF64}
    tp3::TaylorVector{4, ComplexF64}
end

function ToricHomotopy(
        system::SystemEvaluator,
        system_coeffs::AbstractVector{<:AbstractVector{ComplexF64}},
    )
    nparams = sum(length, system_coeffs)
    nparams == nparameters(system) || throw(
        ArgumentError(
            "the coefficient blocks hold $nparams values, but the system has " *
                "$(nparameters(system)) parameter(s).",
        ),
    )

    flat_coeffs = ComplexF64[]
    for c in system_coeffs
        append!(flat_coeffs, c)
    end

    tp2 = TaylorVector{3, ComplexF64}(nparams)
    tp3 = TaylorVector{4, ComplexF64}(nparams)
    @inbounds for i in 1:nparams
        ci = flat_coeffs[i]
        tp2.data[1, i] = ci
        tp3.data[1, i] = ci
    end

    return ToricHomotopy(
        system,
        FSVec{ComplexF64}(flat_coeffs),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Int}(zeros(Int, nparams)),
        Ref(0),
        FSVec{ComplexF64}(copy(flat_coeffs)),
        FSVec{ComplexF64}(zeros(ComplexF64, nparams)),
        FSVec{ComplexF64}(zeros(ComplexF64, nparams)),
        FSVec{ComplexF64}(zeros(ComplexF64, nparams)),
        Ref(complex(NaN)),
        Ref(complex(NaN)),
        Ref(complex(NaN)),
        Ref(complex(NaN)),
        tp2,
        tp3,
    )
end

Base.size(H::ToricHomotopy) = size(H.system)

function update_weights!(
        H::ToricHomotopy,
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        cell::MixedSubdivisions.MixedCell,
        min_weight::Float64,
        max_weight::Float64,
    )::Tuple{Float64, Float64}
    l = 1
    s_max = 0.0
    s_min = Inf
    n = length(cell.normal)

    for (i, Ai) in enumerate(support)
        wi = lifting[i]
        betai = cell.β[i]
        mi = size(Ai, 2)
        ai, bi = cell.indices[i]
        for j in 1:mi
            if j == ai || j == bi
                H.weights[l] = 0.0
            else
                sij = Float64(wi[j]) - betai
                @inbounds for k in 1:n
                    sij += Float64(Ai[k, j]) * cell.normal[k]
                end
                H.weights[l] = sij
                s_max = max(s_max, sij)
                s_min = min(s_min, sij)
            end
            l += 1
        end
    end

    # s_min stays Inf when all weights are zero; there is nothing to normalize.
    if !isnan(min_weight) && isfinite(s_min)
        lambda = s_min / min_weight
        inv_lambda = inv(lambda)
        @inbounds for i in eachindex(H.weights)
            H.weights[i] *= inv_lambda
        end
        s_min, s_max = min_weight, s_max * inv_lambda
    elseif !isnan(max_weight) && s_max > 0.0
        lambda = s_max / max_weight
        inv_lambda = inv(lambda)
        @inbounds for i in eachindex(H.weights)
            H.weights[i] *= inv_lambda
        end
        s_min, s_max = s_min * inv_lambda, max_weight
    end

    nnz = 0
    @inbounds for i in eachindex(H.weights)
        w = H.weights[i]
        if iszero(w)
            c = H.system_coeffs[i]
            H.d2_weights[i] = 0.0
            H.d3_weights[i] = 0.0
            H.coeffs[i] = c
            H.dt_coeffs[i] = zero(ComplexF64)
            H.d2t_coeffs[i] = zero(ComplexF64)
            H.d3t_coeffs[i] = zero(ComplexF64)
            H.tp2.data[1, i] = c
            H.tp2.data[2, i] = zero(ComplexF64)
            H.tp2.data[3, i] = zero(ComplexF64)
            H.tp3.data[1, i] = c
            H.tp3.data[2, i] = zero(ComplexF64)
            H.tp3.data[3, i] = zero(ComplexF64)
            H.tp3.data[4, i] = zero(ComplexF64)
        else
            nnz += 1
            H.nonzero_indices[nnz] = i
            H.d2_weights[i] = isone(w) ? 0.0 : 0.5 * w * (w - 1.0)
            H.d3_weights[i] = (isone(w) || w == 2.0) ? 0.0 : (w * (w - 1.0) * (w - 2.0)) / 6.0
        end
    end
    H.n_nonzero[] = nnz

    H.t_cache[] = complex(NaN)
    H.dt_cache[] = complex(NaN)
    H.d2t_cache[] = complex(NaN)
    H.d3t_cache[] = complex(NaN)

    return s_min, s_max
end

function update_toric_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    if H.t_cache[] == t
        return nothing
    end
    nnz = H.n_nonzero[]
    tr = real(t)
    if tr > 0 && isreal(t)
        log_tr = log(tr)
        tr2 = tr * tr
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            w = H.weights[i]
            tw = isone(w) ? tr : (w == 2.0 ? tr2 : exp(w * log_tr))
            H.coeffs[i] = H.system_coeffs[i] * tw
        end
    elseif tr == 0.0 && isreal(t)
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            H.coeffs[i] = zero(ComplexF64)
        end
    else
        log_t = log(t)
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            H.coeffs[i] = H.system_coeffs[i] * exp(H.weights[i] * log_t)
        end
    end
    H.t_cache[] = t
    return nothing
end

function update_toric_dt_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    if H.dt_cache[] == t
        return nothing
    end
    update_toric_coeffs!(H, t)
    nnz = H.n_nonzero[]
    tr = real(t)
    if tr > 0 && isreal(t)
        t_inv = op_inv(tr)
        if isfinite(t_inv)
            log_tr = NaN
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                w = H.weights[i]
                if isone(w)
                    H.dt_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(log_tr) && (log_tr = log(tr))
                        H.dt_coeffs[i] = H.system_coeffs[i] * (w * exp((w - 1.0) * log_tr))
                    else
                        H.dt_coeffs[i] = (w * t_inv) * ci
                    end
                end
            end
        else
            log_tr = log(tr)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                w = H.weights[i]
                H.dt_coeffs[i] = isone(w) ? H.system_coeffs[i] :
                    H.system_coeffs[i] * (w * exp((w - 1.0) * log_tr))
            end
        end
    elseif tr == 0.0 && isreal(t)
        # At t=0 only w=1 terms contribute, since t^{w-1} -> 0 for w>1.
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            w = H.weights[i]
            H.dt_coeffs[i] = isone(w) ? H.system_coeffs[i] : zero(ComplexF64)
        end
    else
        t_inv = op_inv(t)
        if isfinite(t_inv)
            log_t = complex(NaN, NaN)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                w = H.weights[i]
                if isone(w)
                    H.dt_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(real(log_t)) && (log_t = log(t))
                        H.dt_coeffs[i] = H.system_coeffs[i] * (w * exp((w - 1.0) * log_t))
                    else
                        H.dt_coeffs[i] = (w * ci) * t_inv
                    end
                end
            end
        else
            log_t = log(t)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                w = H.weights[i]
                H.dt_coeffs[i] = isone(w) ? H.system_coeffs[i] :
                    H.system_coeffs[i] * (w * exp((w - 1.0) * log_t))
            end
        end
    end
    H.dt_cache[] = t
    return nothing
end

function update_toric_d2t_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    if H.d2t_cache[] == t
        return nothing
    end
    update_toric_coeffs!(H, t)
    nnz = H.n_nonzero[]
    tr = real(t)
    if tr > 0 && isreal(t)
        t_inv = op_inv(tr)
        t_inv2 = t_inv * t_inv
        if isfinite(t_inv2)
            log_tr = NaN
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d2 = H.d2_weights[i]
                w = H.weights[i]
                if iszero(d2)
                    H.d2t_coeffs[i] = zero(ComplexF64)
                elseif w == 2.0
                    H.d2t_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(log_tr) && (log_tr = log(tr))
                        H.d2t_coeffs[i] = H.system_coeffs[i] * (d2 * exp((w - 2.0) * log_tr))
                    else
                        H.d2t_coeffs[i] = (d2 * t_inv2) * ci
                    end
                end
            end
        else
            log_tr = log(tr)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d2 = H.d2_weights[i]
                w = H.weights[i]
                H.d2t_coeffs[i] = iszero(d2) ? zero(ComplexF64) :
                    (w == 2.0 ? H.system_coeffs[i] : H.system_coeffs[i] * (d2 * exp((w - 2.0) * log_tr)))
            end
        end
    elseif tr == 0.0 && isreal(t)
        # At t=0: only w=2 gives finite nonzero (t^0 = 1)
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            H.d2t_coeffs[i] = (H.weights[i] == 2.0) ? H.system_coeffs[i] : zero(ComplexF64)
        end
    else
        t_inv = op_inv(t)
        t_inv2 = t_inv * t_inv
        if isfinite(t_inv2)
            log_t = complex(NaN, NaN)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d2 = H.d2_weights[i]
                w = H.weights[i]
                if iszero(d2)
                    H.d2t_coeffs[i] = zero(ComplexF64)
                elseif w == 2.0
                    H.d2t_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(real(log_t)) && (log_t = log(t))
                        H.d2t_coeffs[i] = H.system_coeffs[i] * (d2 * exp((w - 2.0) * log_t))
                    else
                        H.d2t_coeffs[i] = (d2 * ci) * t_inv2
                    end
                end
            end
        else
            log_t = log(t)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d2 = H.d2_weights[i]
                w = H.weights[i]
                H.d2t_coeffs[i] = iszero(d2) ? zero(ComplexF64) :
                    (w == 2.0 ? H.system_coeffs[i] : H.system_coeffs[i] * (d2 * exp((w - 2.0) * log_t)))
            end
        end
    end
    H.d2t_cache[] = t
    return nothing
end

function update_toric_d3t_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    if H.d3t_cache[] == t
        return nothing
    end
    update_toric_coeffs!(H, t)
    nnz = H.n_nonzero[]
    tr = real(t)
    if tr > 0 && isreal(t)
        t_inv = op_inv(tr)
        t_inv3 = (t_inv * t_inv) * t_inv
        if isfinite(t_inv3)
            log_tr = NaN
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d3 = H.d3_weights[i]
                w = H.weights[i]
                if iszero(d3)
                    H.d3t_coeffs[i] = zero(ComplexF64)
                elseif w == 3.0
                    H.d3t_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(log_tr) && (log_tr = log(tr))
                        H.d3t_coeffs[i] = H.system_coeffs[i] * (d3 * exp((w - 3.0) * log_tr))
                    else
                        H.d3t_coeffs[i] = (d3 * t_inv3) * ci
                    end
                end
            end
        else
            log_tr = log(tr)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d3 = H.d3_weights[i]
                w = H.weights[i]
                H.d3t_coeffs[i] = iszero(d3) ? zero(ComplexF64) :
                    (w == 3.0 ? H.system_coeffs[i] : H.system_coeffs[i] * (d3 * exp((w - 3.0) * log_tr)))
            end
        end
    elseif tr == 0.0 && isreal(t)
        # At t=0: only w=3 gives finite nonzero (t^0 = 1)
        @inbounds for k in 1:nnz
            i = H.nonzero_indices[k]
            H.d3t_coeffs[i] = (H.weights[i] == 3.0) ? H.system_coeffs[i] : zero(ComplexF64)
        end
    else
        t_inv = op_inv(t)
        t_inv3 = (t_inv * t_inv) * t_inv
        if isfinite(t_inv3)
            log_t = complex(NaN, NaN)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d3 = H.d3_weights[i]
                w = H.weights[i]
                if iszero(d3)
                    H.d3t_coeffs[i] = zero(ComplexF64)
                elseif w == 3.0
                    H.d3t_coeffs[i] = H.system_coeffs[i]
                else
                    ci = H.coeffs[i]
                    if iszero(ci) && !iszero(H.system_coeffs[i])
                        isnan(real(log_t)) && (log_t = log(t))
                        H.d3t_coeffs[i] = H.system_coeffs[i] * (d3 * exp((w - 3.0) * log_t))
                    else
                        H.d3t_coeffs[i] = (d3 * ci) * t_inv3
                    end
                end
            end
        else
            log_t = log(t)
            @inbounds for k in 1:nnz
                i = H.nonzero_indices[k]
                d3 = H.d3_weights[i]
                w = H.weights[i]
                H.d3t_coeffs[i] = iszero(d3) ? zero(ComplexF64) :
                    (w == 3.0 ? H.system_coeffs[i] : H.system_coeffs[i] * (d3 * exp((w - 3.0) * log_t)))
            end
        end
    end
    H.d3t_cache[] = t
    return nothing
end

# A double-double output needs a double-double point.
function evaluate!(
        u::FSVec{U}, H::ToricHomotopy, x::FSVec{X}, t::ComplexF64,
    )::Nothing where {X <: Union{ComplexF64, ComplexDF64}, U <: Union{ComplexF64, X}}
    update_toric_coeffs!(H, t)
    evaluate!(u, H.system, x, H.coeffs)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::ToricHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_toric_coeffs!(H, t)
    evaluate_and_jacobian!(u, U, H.system, x, H.coeffs)
    return nothing
end

# F is linear in its parameters, so dH/dt = F(x; dp/dt).
function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::ToricHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_toric_dt_coeffs!(H, t)
    evaluate!(u, H.system, x, H.dt_coeffs)
    return nothing
end

@inline function pack_param_taylor!(
        H::ToricHomotopy, t::ComplexF64, ::Val{2},
    )::Nothing
    update_toric_coeffs!(H, t)
    update_toric_dt_coeffs!(H, t)
    update_toric_d2t_coeffs!(H, t)
    nnz = H.n_nonzero[]
    @inbounds for k in 1:nnz
        i = H.nonzero_indices[k]
        H.tp2.data[1, i] = H.coeffs[i]
        H.tp2.data[2, i] = H.dt_coeffs[i]
        H.tp2.data[3, i] = H.d2t_coeffs[i]
    end
    return nothing
end

@inline function pack_param_taylor!(
        H::ToricHomotopy, t::ComplexF64, ::Val{3},
    )::Nothing
    update_toric_coeffs!(H, t)
    update_toric_dt_coeffs!(H, t)
    update_toric_d2t_coeffs!(H, t)
    update_toric_d3t_coeffs!(H, t)
    nnz = H.n_nonzero[]
    @inbounds for k in 1:nnz
        i = H.nonzero_indices[k]
        H.tp3.data[1, i] = H.coeffs[i]
        H.tp3.data[2, i] = H.dt_coeffs[i]
        H.tp3.data[3, i] = H.d2t_coeffs[i]
        H.tp3.data[4, i] = H.d3t_coeffs[i]
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::ToricHomotopy,
        tx::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    pack_param_taylor!(H, t, Val(2))
    taylor!(u, Val(2), H.system, tx, H.tp2)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::ToricHomotopy,
        tx::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    pack_param_taylor!(H, t, Val(3))
    taylor!(u, Val(3), H.system, tx, H.tp3)
    return nothing
end
