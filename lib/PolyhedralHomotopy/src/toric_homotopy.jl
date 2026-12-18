# H(x,t) = F(x; p(t)) with p_j(t) = c_j t^{w_j}; at t = 0 only w = 0 monomials survive.
mutable struct ToricHomotopy <: AbstractHomotopy
    const system::Evaluator
    const system_coeffs::FSVec{ComplexF64}
    const weights::FSVec{Float64}
    # Packed nonzero terms sorted by ascending weight for contiguous access and
    # underflow early-exit when `w * log(t) < -746.0`.
    const nonzero_indices::FSVec{Int}
    const nz_weights::FSVec{Float64}
    const nz_d2_weights::FSVec{Float64}
    const nz_d3_weights::FSVec{Float64}
    const nz_sys_coeffs::FSVec{ComplexF64}
    const sort_buf::Vector{Int}
    n_nonzero::Int
    const coeffs::FSVec{ComplexF64}            # p₀ = c_j * t^{w_j}
    const dt_coeffs::FSVec{ComplexF64}         # p₁ = w_j * c_j * t^{w_j-1}
    t_cache::ComplexF64
    dt_cache::ComplexF64
    tp_cache::ComplexF64
    const tp2::TaylorVector{3, ComplexF64}
    const tp3::TaylorVector{4, ComplexF64}
end

function ToricHomotopy(
        system::Evaluator,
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

    tp3 = TaylorVector{4, ComplexF64}(nparams)
    tp2 = TaylorVector{3, ComplexF64}(tp3.data)
    @inbounds for i in 1:nparams
        tp3.data[1, i] = flat_coeffs[i]
    end

    nan_c = complex(NaN, NaN)
    return ToricHomotopy(
        system,
        FSVec{ComplexF64}(flat_coeffs),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Int}(zeros(Int, nparams)),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Float64}(zeros(nparams)),
        FSVec{Float64}(zeros(nparams)),
        FSVec{ComplexF64}(zeros(ComplexF64, nparams)),
        Int[],
        0,
        FSVec{ComplexF64}(copy(flat_coeffs)),
        FSVec{ComplexF64}(zeros(ComplexF64, nparams)),
        nan_c,
        nan_c,
        nan_c,
        tp2,
        tp3,
    )
end

Base.size(H::ToricHomotopy) = size(H.system)
residual_in_double_double(::ToricHomotopy)::Bool = true

function update_weights!(
        H::ToricHomotopy,
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        normal::Vector{Float64},
        β::Vector{Float64},
        indices::Vector{Tuple{Int, Int}},
        min_weight::Float64,
        max_weight::Float64,
    )::Tuple{Float64, Float64}
    l = 1
    s_max = 0.0
    s_min = Inf
    n = length(normal)

    for (i, Ai) in enumerate(support)
        wi = lifting[i]
        betai = β[i]
        size(Ai, 1) == n || throw(
            DimensionMismatch(
                "support matrix row count $(size(Ai, 1)) does not match normal length $n",
            ),
        )
        mi = size(Ai, 2)
        ai, bi = indices[i]
        for j in 1:mi
            if j == ai || j == bi
                H.weights[l] = 0.0
            else
                sij = Float64(wi[j]) - betai
                @inbounds for k in 1:n
                    sij += Float64(Ai[k, j]) * normal[k]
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

    sort_buf = H.sort_buf
    empty!(sort_buf)
    @inbounds for i in eachindex(H.weights)
        w = H.weights[i]
        if iszero(w)
            c = H.system_coeffs[i]
            H.coeffs[i] = c
            H.dt_coeffs[i] = zero(ComplexF64)
            H.tp3.data[1, i] = c
            H.tp3.data[2, i] = zero(ComplexF64)
            H.tp3.data[3, i] = zero(ComplexF64)
            H.tp3.data[4, i] = zero(ComplexF64)
        else
            push!(sort_buf, i)
        end
    end
    nnz = length(sort_buf)
    if nnz > 1
        ws = H.weights
        stable_sort!(sort_buf, (a, b) -> @inbounds(ws[a] < ws[b]))
    end
    @inbounds for k in 1:nnz
        i = sort_buf[k]
        w = H.weights[i]
        H.nonzero_indices[k] = i
        H.nz_weights[k] = w
        H.nz_d2_weights[k] = isone(w) ? 0.0 : 0.5 * w * (w - 1.0)
        H.nz_d3_weights[k] = (isone(w) || w == 2.0) ? 0.0 : (w * (w - 1.0) * (w - 2.0)) / 6.0
        H.nz_sys_coeffs[k] = H.system_coeffs[i]
    end
    H.n_nonzero = nnz

    nan_c = complex(NaN, NaN)
    H.t_cache = nan_c
    H.dt_cache = nan_c
    H.tp_cache = nan_c

    return s_min, s_max
end

function rescale_weights!(H::ToricHomotopy, scale::Float64)::Nothing
    (isfinite(scale) && scale > 0.0) ||
        throw(DomainError(scale, "`scale` must be positive and finite."))
    nnz = H.n_nonzero
    nzw = H.nz_weights
    if nnz > 0 && iszero(@inbounds(nzw[1]) * scale)
        throw(DomainError(scale, "`scale` underflows the smallest nonzero weight to zero."))
    end
    nz = H.nonzero_indices
    w_all = H.weights
    d2 = H.nz_d2_weights
    d3 = H.nz_d3_weights
    @inbounds for k in 1:nnz
        w = nzw[k] * scale
        nzw[k] = w
        w_all[nz[k]] = w
        d2[k] = isone(w) ? 0.0 : 0.5 * w * (w - 1.0)
        d3[k] = (isone(w) || w == 2.0) ? 0.0 : (w * (w - 1.0) * (w - 2.0)) / 6.0
    end
    nan_c = complex(NaN, NaN)
    H.t_cache = nan_c
    H.dt_cache = nan_c
    H.tp_cache = nan_c
    return nothing
end

function restore_weights!(H::ToricHomotopy, src::Vector{Float64})::Nothing
    nnz = H.n_nonzero
    length(src) >= nnz || throw(
        DimensionMismatch(
            "expected at least $nnz saved weights, got $(length(src)).",
        ),
    )
    nz = H.nonzero_indices
    w_all = H.weights
    nzw = H.nz_weights
    d2 = H.nz_d2_weights
    d3 = H.nz_d3_weights
    @inbounds for k in 1:nnz
        w = src[k]
        nzw[k] = w
        w_all[nz[k]] = w
        d2[k] = isone(w) ? 0.0 : 0.5 * w * (w - 1.0)
        d3[k] = (isone(w) || w == 2.0) ? 0.0 : (w * (w - 1.0) * (w - 2.0)) / 6.0
    end
    nan_c = complex(NaN, NaN)
    H.t_cache = nan_c
    H.dt_cache = nan_c
    H.tp_cache = nan_c
    return nothing
end

# exp(-746.0) flushes identically to 0.0 in IEEE Float64.
const TORIC_LOG_UNDERFLOW = -746.0

@noinline function compute_toric_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    nnz = H.n_nonzero
    nzmem = H.nonzero_indices.mem
    wmem = H.nz_weights.mem
    scmem = H.nz_sys_coeffs.mem
    cmem = H.coeffs.mem
    tr = real(t)
    if tr > 0 && isreal(t)
        log_tr = log(tr)
        tr2 = tr * tr
        w_cut = log_tr < 0.0 ? (TORIC_LOG_UNDERFLOW / log_tr) : Inf
        @inbounds for k in 1:nnz
            w = wmem[k]
            if w > w_cut
                for k2 in k:nnz
                    cmem[nzmem[k2]] = zero(ComplexF64)
                end
                break
            end
            tw = isone(w) ? tr : (w == 2.0 ? tr2 : exp(w * log_tr))
            cmem[nzmem[k]] = scmem[k] * tw
        end
    elseif tr == 0.0 && isreal(t)
        @inbounds for k in 1:nnz
            cmem[nzmem[k]] = zero(ComplexF64)
        end
    else
        log_t = log(t)
        re_log_t = real(log_t)
        w_cut = re_log_t < 0.0 ? (TORIC_LOG_UNDERFLOW / re_log_t) : Inf
        @inbounds for k in 1:nnz
            w = wmem[k]
            if w > w_cut
                for k2 in k:nnz
                    cmem[nzmem[k2]] = zero(ComplexF64)
                end
                break
            end
            cmem[nzmem[k]] = scmem[k] * exp(w * log_t)
        end
    end
    H.t_cache = t
    return nothing
end

@inline function update_toric_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    H.t_cache == t || compute_toric_coeffs!(H, t)
    return nothing
end

@noinline function compute_toric_dt_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    update_toric_coeffs!(H, t)
    nnz = H.n_nonzero
    nzmem = H.nonzero_indices.mem
    wmem = H.nz_weights.mem
    scmem = H.nz_sys_coeffs.mem
    cmem = H.coeffs.mem
    dtmem = H.dt_coeffs.mem
    tr = real(t)
    if tr > 0 && isreal(t)
        t_inv = op_inv(tr)
        if isfinite(t_inv)
            log_tr = tr < 1.0 ? log(tr) : NaN
            w_cut = tr < 1.0 ? (1.0 + TORIC_LOG_UNDERFLOW / log_tr) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    for k2 in k:nnz
                        dtmem[nzmem[k2]] = zero(ComplexF64)
                    end
                    break
                end
                i = nzmem[k]
                if isone(w)
                    dtmem[i] = scmem[k]
                else
                    ci = cmem[i]
                    if iszero(ci) && !iszero(scmem[k])
                        isnan(log_tr) && (log_tr = log(tr))
                        dtmem[i] = scmem[k] * (w * exp((w - 1.0) * log_tr))
                    else
                        dtmem[i] = (w * t_inv) * ci
                    end
                end
            end
        else
            log_tr = log(tr)
            w_cut = log_tr < 0.0 ? (1.0 + TORIC_LOG_UNDERFLOW / log_tr) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    for k2 in k:nnz
                        dtmem[nzmem[k2]] = zero(ComplexF64)
                    end
                    break
                end
                i = nzmem[k]
                dtmem[i] = isone(w) ? scmem[k] :
                    scmem[k] * (w * exp((w - 1.0) * log_tr))
            end
        end
    elseif tr == 0.0 && isreal(t)
        # At t=0 only w=1 terms contribute, since t^{w-1} -> 0 for w>1.
        @inbounds for k in 1:nnz
            dtmem[nzmem[k]] = isone(wmem[k]) ? scmem[k] : zero(ComplexF64)
        end
    else
        t_inv = op_inv(t)
        if isfinite(t_inv)
            log_t = complex(NaN, NaN)
            w_cut = Inf
            if abs2(t) < 1.0
                log_t = log(t)
                re_log_t = real(log_t)
                re_log_t < 0.0 && (w_cut = 1.0 + TORIC_LOG_UNDERFLOW / re_log_t)
            end
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    for k2 in k:nnz
                        dtmem[nzmem[k2]] = zero(ComplexF64)
                    end
                    break
                end
                i = nzmem[k]
                if isone(w)
                    dtmem[i] = scmem[k]
                else
                    ci = cmem[i]
                    if iszero(ci) && !iszero(scmem[k])
                        isnan(real(log_t)) && (log_t = log(t))
                        dtmem[i] = scmem[k] * (w * exp((w - 1.0) * log_t))
                    else
                        dtmem[i] = (w * ci) * t_inv
                    end
                end
            end
        else
            log_t = log(t)
            re_log_t = real(log_t)
            w_cut = re_log_t < 0.0 ? (1.0 + TORIC_LOG_UNDERFLOW / re_log_t) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    for k2 in k:nnz
                        dtmem[nzmem[k2]] = zero(ComplexF64)
                    end
                    break
                end
                i = nzmem[k]
                dtmem[i] = isone(w) ? scmem[k] :
                    scmem[k] * (w * exp((w - 1.0) * log_t))
            end
        end
    end
    H.dt_cache = t
    return nothing
end

@inline function update_toric_dt_coeffs!(H::ToricHomotopy, t::ComplexF64)::Nothing
    H.dt_cache == t || compute_toric_dt_coeffs!(H, t)
    return nothing
end

@noinline function compute_toric_taylor!(H::ToricHomotopy, t::ComplexF64)::Nothing
    update_toric_coeffs!(H, t)
    update_toric_dt_coeffs!(H, t)
    nnz = H.n_nonzero
    nzmem = H.nonzero_indices.mem
    wmem = H.nz_weights.mem
    d2wmem = H.nz_d2_weights.mem
    d3wmem = H.nz_d3_weights.mem
    scmem = H.nz_sys_coeffs.mem
    cmem = H.coeffs.mem
    dtmem = H.dt_coeffs.mem
    tp3mem = H.tp3.data.mem
    tr = real(t)
    if tr > 0 && isreal(t)
        t_inv = op_inv(tr)
        t_inv2 = t_inv * t_inv
        t_inv3 = t_inv2 * t_inv
        if isfinite(t_inv3)
            log_tr = tr < 1.0 ? log(tr) : NaN
            w_cut = tr < 1.0 ? (3.0 + TORIC_LOG_UNDERFLOW / log_tr) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    z = zero(ComplexF64)
                    for k2 in k:nnz
                        base = (nzmem[k2] - 1) * 4
                        tp3mem[base + 1] = z
                        tp3mem[base + 2] = z
                        tp3mem[base + 3] = z
                        tp3mem[base + 4] = z
                    end
                    break
                end
                i = nzmem[k]
                ci = cmem[i]
                dti = dtmem[i]
                d2 = d2wmem[k]
                if iszero(d2)
                    d2ti = zero(ComplexF64)
                    d3ti = zero(ComplexF64)
                elseif w == 2.0
                    d2ti = scmem[k]
                    d3ti = zero(ComplexF64)
                else
                    sci = scmem[k]
                    underflow = iszero(ci) && !iszero(sci)
                    if underflow
                        isnan(log_tr) && (log_tr = log(tr))
                        d2ti = sci * (d2 * exp((w - 2.0) * log_tr))
                    else
                        d2ti = (d2 * t_inv2) * ci
                    end
                    d3 = d3wmem[k]
                    if iszero(d3)
                        d3ti = zero(ComplexF64)
                    elseif w == 3.0
                        d3ti = sci
                    elseif underflow
                        d3ti = sci * (d3 * exp((w - 3.0) * log_tr))
                    else
                        d3ti = (d3 * t_inv3) * ci
                    end
                end
                base = (i - 1) * 4
                tp3mem[base + 1] = ci
                tp3mem[base + 2] = dti
                tp3mem[base + 3] = d2ti
                tp3mem[base + 4] = d3ti
            end
        else
            log_tr = log(tr)
            w_cut = log_tr < 0.0 ? (3.0 + TORIC_LOG_UNDERFLOW / log_tr) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    z = zero(ComplexF64)
                    for k2 in k:nnz
                        base = (nzmem[k2] - 1) * 4
                        tp3mem[base + 1] = z
                        tp3mem[base + 2] = z
                        tp3mem[base + 3] = z
                        tp3mem[base + 4] = z
                    end
                    break
                end
                i = nzmem[k]
                ci = cmem[i]
                dti = dtmem[i]
                d2 = d2wmem[k]
                d3 = d3wmem[k]
                sci = scmem[k]
                if iszero(d2)
                    d2ti = zero(ComplexF64)
                elseif w == 2.0
                    d2ti = sci
                elseif isfinite(t_inv2) && !(iszero(ci) && !iszero(sci))
                    d2ti = (d2 * t_inv2) * ci
                else
                    d2ti = sci * (d2 * exp((w - 2.0) * log_tr))
                end
                d3ti = iszero(d3) ? zero(ComplexF64) :
                    (w == 3.0 ? sci : sci * (d3 * exp((w - 3.0) * log_tr)))
                base = (i - 1) * 4
                tp3mem[base + 1] = ci
                tp3mem[base + 2] = dti
                tp3mem[base + 3] = d2ti
                tp3mem[base + 4] = d3ti
            end
        end
    elseif tr == 0.0 && isreal(t)
        @inbounds for k in 1:nnz
            i = nzmem[k]
            w = wmem[k]
            sci = scmem[k]
            base = (i - 1) * 4
            tp3mem[base + 1] = cmem[i]
            tp3mem[base + 2] = dtmem[i]
            tp3mem[base + 3] = (w == 2.0) ? sci : zero(ComplexF64)
            tp3mem[base + 4] = (w == 3.0) ? sci : zero(ComplexF64)
        end
    else
        t_inv = op_inv(t)
        t_inv2 = t_inv * t_inv
        t_inv3 = t_inv2 * t_inv
        if isfinite(t_inv3)
            log_t = complex(NaN, NaN)
            w_cut = Inf
            if abs2(t) < 1.0
                log_t = log(t)
                re_log_t = real(log_t)
                re_log_t < 0.0 && (w_cut = 3.0 + TORIC_LOG_UNDERFLOW / re_log_t)
            end
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    z = zero(ComplexF64)
                    for k2 in k:nnz
                        base = (nzmem[k2] - 1) * 4
                        tp3mem[base + 1] = z
                        tp3mem[base + 2] = z
                        tp3mem[base + 3] = z
                        tp3mem[base + 4] = z
                    end
                    break
                end
                i = nzmem[k]
                ci = cmem[i]
                dti = dtmem[i]
                d2 = d2wmem[k]
                if iszero(d2)
                    d2ti = zero(ComplexF64)
                    d3ti = zero(ComplexF64)
                elseif w == 2.0
                    d2ti = scmem[k]
                    d3ti = zero(ComplexF64)
                else
                    sci = scmem[k]
                    underflow = iszero(ci) && !iszero(sci)
                    if underflow
                        isnan(real(log_t)) && (log_t = log(t))
                        d2ti = sci * (d2 * exp((w - 2.0) * log_t))
                    else
                        d2ti = (d2 * ci) * t_inv2
                    end
                    d3 = d3wmem[k]
                    if iszero(d3)
                        d3ti = zero(ComplexF64)
                    elseif w == 3.0
                        d3ti = sci
                    elseif underflow
                        d3ti = sci * (d3 * exp((w - 3.0) * log_t))
                    else
                        d3ti = (d3 * ci) * t_inv3
                    end
                end
                base = (i - 1) * 4
                tp3mem[base + 1] = ci
                tp3mem[base + 2] = dti
                tp3mem[base + 3] = d2ti
                tp3mem[base + 4] = d3ti
            end
        else
            log_t = log(t)
            re_log_t = real(log_t)
            w_cut = re_log_t < 0.0 ? (3.0 + TORIC_LOG_UNDERFLOW / re_log_t) : Inf
            @inbounds for k in 1:nnz
                w = wmem[k]
                if w > w_cut
                    z = zero(ComplexF64)
                    for k2 in k:nnz
                        base = (nzmem[k2] - 1) * 4
                        tp3mem[base + 1] = z
                        tp3mem[base + 2] = z
                        tp3mem[base + 3] = z
                        tp3mem[base + 4] = z
                    end
                    break
                end
                i = nzmem[k]
                ci = cmem[i]
                dti = dtmem[i]
                d2 = d2wmem[k]
                d3 = d3wmem[k]
                sci = scmem[k]
                if iszero(d2)
                    d2ti = zero(ComplexF64)
                elseif w == 2.0
                    d2ti = sci
                elseif isfinite(t_inv2) && !(iszero(ci) && !iszero(sci))
                    d2ti = (d2 * ci) * t_inv2
                else
                    d2ti = sci * (d2 * exp((w - 2.0) * log_t))
                end
                d3ti = iszero(d3) ? zero(ComplexF64) :
                    (w == 3.0 ? sci : sci * (d3 * exp((w - 3.0) * log_t)))
                base = (i - 1) * 4
                tp3mem[base + 1] = ci
                tp3mem[base + 2] = dti
                tp3mem[base + 3] = d2ti
                tp3mem[base + 4] = d3ti
            end
        end
    end
    H.tp_cache = t
    return nothing
end

@inline function ensure_toric_taylor!(H::ToricHomotopy, t::ComplexF64)::Nothing
    H.tp_cache == t || compute_toric_taylor!(H, t)
    return nothing
end

# A double-double output needs a double-double point.
@noinline function evaluate!(
        u::FSVec{U}, H::ToricHomotopy, x::FSVec{X}, t::ComplexF64,
    )::Nothing where {X <: Union{ComplexF64, ComplexDF64}, U <: Union{ComplexF64, X}}
    update_toric_coeffs!(H, t)
    evaluate!(u, H.system, x, H.coeffs)
    return nothing
end

@noinline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::ToricHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_toric_coeffs!(H, t)
    evaluate_and_jacobian!(u, U, H.system, x, H.coeffs)
    return nothing
end

# F is linear in its parameters, so dH/dt = F(x; dp/dt).
@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::ToricHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_toric_dt_coeffs!(H, t)
    evaluate!(u, H.system, x, H.dt_coeffs)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::ToricHomotopy,
        tx::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    ensure_toric_taylor!(H, t)
    taylor!(u, Val(2), H.system, tx, H.tp2)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::ToricHomotopy,
        tx::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    ensure_toric_taylor!(H, t)
    taylor!(u, Val(3), H.system, tx, H.tp3)
    return nothing
end
