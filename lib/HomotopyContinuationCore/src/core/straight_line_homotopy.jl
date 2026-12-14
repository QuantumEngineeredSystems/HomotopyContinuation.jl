# Loops writing `u` run over the scratch buffers: a wrapper such as `AffineChartHomotopy`
# passes a `u` with extra rows, so `eachindex(u)` would read out of bounds.

mutable struct StraightLineHomotopy <: AbstractHomotopy
    const start::SystemEvaluator
    const target::SystemEvaluator
    const γ::ComplexF64
    const u_start::FSVec{ComplexF64}
    const u_target::FSVec{ComplexF64}
    const u_cross_start::FSVec{ComplexF64}
    const u_cross_target::FSVec{ComplexF64}
    const ū_start::FSVec{ComplexDF64}
    const ū_target::FSVec{ComplexDF64}
    const ū_cross_start::FSVec{ComplexDF64}
    const ū_cross_target::FSVec{ComplexDF64}
    const U_start::FSMat{ComplexF64}
    const Ū_start::FSMat{ComplexDF64}
end

function StraightLineHomotopy(
        start::SystemEvaluator, target::SystemEvaluator, γ::ComplexF64,
    )
    m, n = size(target)
    size(start) == (m, n) || throw(
        ArgumentError(
            "the start system has size $(size(start)), but the target system has " *
                "size $((m, n)); a homotopy needs both to agree.",
        ),
    )
    # `TotalDegreeStart` fuses start evaluation inline and never uses `start` scratch buffers.
    ms, ns = @match start begin
        SystemBackend.TotalDegreeStart(_) => (0, 0)
        _ => (m, n)
    end
    return StraightLineHomotopy(
        start, target, γ,
        FSVec{ComplexF64}(zeros(ComplexF64, ms)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, ms)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, ms)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, ms)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSMat{ComplexF64}(zeros(ComplexF64, ms, ns)),
        FSMat{ComplexDF64}(zeros(ComplexDF64, ms, ns)),
    )
end

"""
    StraightLineHomotopy(G => F; gamma)

The homotopy ``H(x, t) = γ t G(x) + (1 - t) F(x)`` from the start system `G` (at
`t = 1`) to the target system `F` (at `t = 0`), evaluated through the compiled
systems without generating new code. `G` and `F` must be parameter-free, with the same
variables and the same size. `gamma` is ``γ``, any nonzero finite number; the default
is the fixed unit constant the subspace homotopies use.
"""
function StraightLineHomotopy(
        GF::Pair{System, System}; gamma::Number = DEFAULT_GAMMA,
    )::StraightLineHomotopy
    G, F = GF
    nparameters(G) == 0 && nparameters(F) == 0 || throw(
        ArgumentError(
            "A straight-line homotopy needs parameter-free systems; fix the " *
                "parameters first with `fix_parameters`.",
        ),
    )
    variables(G) == variables(F) || throw(
        ArgumentError("The start and target systems have different variables."),
    )
    γ = ComplexF64(gamma)
    (iszero(γ) || !isfinite(γ)) &&
        throw(ArgumentError("`gamma` must be a nonzero finite number, got $gamma."))
    return StraightLineHomotopy(system_evaluator(G), system_evaluator(F), γ)
end

Base.size(H::StraightLineHomotopy) = size(H.target)
extended_jacobian_supported(H::StraightLineHomotopy)::Bool =
    extended_jacobian_supported(H.start) && extended_jacobian_supported(H.target)

clone_homotopy(H::StraightLineHomotopy)::StraightLineHomotopy =
    StraightLineHomotopy(
    system_evaluator(H.start), system_evaluator(H.target), H.γ,
)

@inline function combine_total_degree_eval!(
        u::FSVec{U}, start_sys::TotalDegreeStartSystem, u_target::FSVec{VT},
        x::FSVec{X}, γt::GT, t1::T,
    )::Nothing where {
        X <: Union{ComplexF64, ComplexDF64},
        VT <: Union{ComplexF64, ComplexDF64},
        U <: Union{ComplexF64, X},
        GT <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    utmem = u_target.mem
    xmem = x.mem
    smem = start_sys.scales.mem
    degs = start_sys.degrees
    m = length(utmem)
    @inbounds for i in 1:m
        g_i = smem[i] * total_degree_value(xmem[i], degs[i])
        umem[i] = U(γt * g_i + t1 * utmem[i])
    end
    return nothing
end

@inline function combine_eval!(
        u::FSVec{U}, u_start::FSVec{VT}, u_target::FSVec{VT},
        γt::GT, t1::T,
    )::Nothing where {
        VT <: Union{ComplexF64, ComplexDF64},
        U <: Union{ComplexF64, VT},
        GT <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    usmem = u_start.mem
    utmem = u_target.mem
    m = length(utmem)
    @inbounds @simd for i in 1:m
        umem[i] = U(γt * usmem[i] + t1 * utmem[i])
    end
    return nothing
end

@noinline function evaluate_generic_start!(
        u::FSVec{ComplexF64}, H::StraightLineHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate!(H.u_start, H.start, x, EMPTY_PARAMS)
    if isreal(t)
        tr = real(t)
        combine_eval!(u, H.u_start, H.u_target, H.γ * tr, 1.0 - tr)
    else
        combine_eval!(u, H.u_start, H.u_target, H.γ * t, one(ComplexF64) - t)
    end
    return nothing
end

@noinline function evaluate!(
        u::FSVec{ComplexF64}, H::StraightLineHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    if iszero(t)
        evaluate!(u, H.target, x, EMPTY_PARAMS)
        return nothing
    elseif isone(t)
        γ = H.γ
        @match H.start begin
            SystemBackend.TotalDegreeStart(start_sys) => begin
                umem = u.mem
                xmem = x.mem
                smem = start_sys.scales.mem
                degs = start_sys.degrees
                @inbounds for i in 1:length(degs)
                    umem[i] = γ * (smem[i] * total_degree_value(xmem[i], degs[i]))
                end
            end
            _ => begin
                evaluate!(u, H.start, x, EMPTY_PARAMS)
                if !isone(γ)
                    umem = u.mem
                    m = length(H.u_target)
                    @inbounds @simd for i in 1:m
                        umem[i] *= γ
                    end
                end
            end
        end
        return nothing
    end
    evaluate!(H.u_target, H.target, x, EMPTY_PARAMS)
    @match H.start begin
        SystemBackend.TotalDegreeStart(start_sys) => begin
            if isreal(t)
                tr = real(t)
                combine_total_degree_eval!(u, start_sys, H.u_target, x, H.γ * tr, 1.0 - tr)
            else
                combine_total_degree_eval!(
                    u, start_sys, H.u_target, x, H.γ * t, one(ComplexF64) - t,
                )
            end
        end
        _ => evaluate_generic_start!(u, H, x, t)
    end
    return nothing
end

@noinline function evaluate_df64_generic_start!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::StraightLineHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    evaluate!(H.ū_start, H.start, x, EMPTY_PARAMS)
    τ = ComplexDF64(t)
    combine_eval!(u, H.ū_start, H.ū_target, ComplexDF64(H.γ) * τ, one(ComplexDF64) - τ)
    return nothing
end

# The two terms cancel along the path (H(x,t) ≈ 0), so evaluate both systems
# with DF64 output and combine in extended precision, rounding only on store.
@noinline function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::StraightLineHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    if iszero(t)
        evaluate!(u, H.target, x, EMPTY_PARAMS)
        return nothing
    elseif isone(t)
        γ = ComplexDF64(H.γ)
        U = eltype(u)
        @match H.start begin
            SystemBackend.TotalDegreeStart(start_sys) => begin
                umem = u.mem
                xmem = x.mem
                smem = start_sys.scales.mem
                degs = start_sys.degrees
                @inbounds for i in 1:length(degs)
                    umem[i] = U(γ * (smem[i] * total_degree_value(xmem[i], degs[i])))
                end
            end
            _ => begin
                if isone(H.γ)
                    evaluate!(u, H.start, x, EMPTY_PARAMS)
                else
                    evaluate!(H.ū_start, H.start, x, EMPTY_PARAMS)
                    umem = u.mem
                    usmem = H.ū_start.mem
                    @inbounds for i in eachindex(usmem)
                        umem[i] = U(γ * usmem[i])
                    end
                end
            end
        end
        return nothing
    end
    evaluate!(H.ū_target, H.target, x, EMPTY_PARAMS)
    @match H.start begin
        SystemBackend.TotalDegreeStart(start_sys) => begin
            τ = ComplexDF64(t)
            combine_total_degree_eval!(
                u, start_sys, H.ū_target, x, ComplexDF64(H.γ) * τ, one(ComplexDF64) - τ,
            )
        end
        _ => evaluate_df64_generic_start!(u, H, x, t)
    end
    return nothing
end

@inline sl_u_start(H::StraightLineHomotopy, ::Type{ComplexF64}) = H.u_start
@inline sl_u_start(H::StraightLineHomotopy, ::Type{ComplexDF64}) = H.ū_start
@inline sl_u_target(H::StraightLineHomotopy, ::Type{ComplexF64}) = H.u_target
@inline sl_u_target(H::StraightLineHomotopy, ::Type{ComplexDF64}) = H.ū_target
@inline sl_u_cross_start(H::StraightLineHomotopy, ::Type{ComplexF64}) = H.u_cross_start
@inline sl_u_cross_start(H::StraightLineHomotopy, ::Type{ComplexDF64}) = H.ū_cross_start
@inline sl_u_cross_target(H::StraightLineHomotopy, ::Type{ComplexF64}) = H.u_cross_target
@inline sl_u_cross_target(H::StraightLineHomotopy, ::Type{ComplexDF64}) = H.ū_cross_target
@inline sl_U_start(H::StraightLineHomotopy, ::Type{ComplexF64}) = H.U_start
@inline sl_U_start(H::StraightLineHomotopy, ::Type{ComplexDF64}) = H.Ū_start

@inline function combine_total_degree_jac!(
        u::FSVec{V}, U::FSMat{V},
        start_sys::TotalDegreeStartSystem,
        u_target::FSVec{V}, x::FSVec{V}, γt::V, t1::T,
    )::Nothing where {
        V <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    Umem = U.mem
    m = length(u_target)
    n = size(U, 2)
    strideU = size(U, 1)
    if strideU == m
        @inbounds @simd for idx in 1:(m * n)
            Umem[idx] = t1 * Umem[idx]
        end
    else
        @inbounds for j in 1:n
            colU = (j - 1) * strideU
            @simd for i in 1:m
                Umem[colU + i] = t1 * Umem[colU + i]
            end
        end
    end
    umem = u.mem
    utmem = u_target.mem
    xmem = x.mem
    smem = start_sys.scales.mem
    degs = start_sys.degrees
    @inbounds for i in 1:m
        deg = degs[i]
        s_i = smem[i]
        x_i = xmem[i]
        umem[i] = γt * (s_i * total_degree_value(x_i, deg)) + t1 * utmem[i]
        Umem[(i - 1) * strideU + i] += γt * (s_i * total_degree_jacobian_entry(x_i, deg))
    end
    return nothing
end

@inline function combine_jac!(
        u::FSVec{V}, U::FSMat{V},
        u_start::FSVec{V}, U_start::FSMat{V},
        u_target::FSVec{V}, γt::V, t1::T,
    )::Nothing where {
        V <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    usmem = u_start.mem
    utmem = u_target.mem
    m, n = size(U_start)
    @inbounds @simd for i in 1:m
        umem[i] = γt * usmem[i] + t1 * utmem[i]
    end
    Umem = U.mem
    Usmem = U_start.mem
    strideU = size(U, 1)
    if strideU == m
        lenU = length(Usmem)
        @inbounds @simd for idx in 1:lenU
            Umem[idx] = γt * Usmem[idx] + t1 * Umem[idx]
        end
    else
        @inbounds for j in 1:n
            colU = (j - 1) * strideU
            colS = (j - 1) * m
            @simd for i in 1:m
                Umem[colU + i] = γt * Usmem[colS + i] + t1 * Umem[colU + i]
            end
        end
    end
    return nothing
end

for V in (ComplexF64, ComplexDF64)
    @eval begin
        @noinline function evaluate_and_jacobian_generic_start!(
                u::FSVec{$V}, U::FSMat{$V},
                H::StraightLineHomotopy, x::FSVec{$V}, t::ComplexF64,
            )::Nothing
            u_start = sl_u_start(H, $V)
            U_start = sl_U_start(H, $V)
            u_target = sl_u_target(H, $V)
            evaluate_and_jacobian!(u_start, U_start, H.start, x, EMPTY_PARAMS)
            if $V === ComplexF64 && isreal(t)
                tr = real(t)
                combine_jac!(u, U, u_start, U_start, u_target, H.γ * tr, 1.0 - tr)
            else
                τ = $V(t)
                combine_jac!(u, U, u_start, U_start, u_target, $V(H.γ) * τ, one($V) - τ)
            end
            return nothing
        end

        @noinline function evaluate_and_jacobian!(
                u::FSVec{$V}, U::FSMat{$V},
                H::StraightLineHomotopy, x::FSVec{$V}, t::ComplexF64,
            )::Nothing
            if iszero(t)
                evaluate_and_jacobian!(u, U, H.target, x, EMPTY_PARAMS)
                return nothing
            elseif isone(t)
                γ = $V(H.γ)
                u_target = sl_u_target(H, $V)
                m = length(u_target)
                n = size(U, 2)
                strideU = size(U, 1)
                @match H.start begin
                    SystemBackend.TotalDegreeStart(start_sys) => begin
                        Umem = U.mem
                        if strideU == m
                            @inbounds for idx in 1:(m * n)
                                Umem[idx] = zero($V)
                            end
                        else
                            @inbounds for j in 1:n
                                colU = (j - 1) * strideU
                                for i in 1:m
                                    Umem[colU + i] = zero($V)
                                end
                            end
                        end
                        umem = u.mem
                        xmem = x.mem
                        smem = start_sys.scales.mem
                        degs = start_sys.degrees
                        @inbounds for i in 1:m
                            deg = degs[i]
                            s_i = smem[i]
                            x_i = xmem[i]
                            umem[i] = γ * (s_i * total_degree_value(x_i, deg))
                            Umem[(i - 1) * strideU + i] =
                                γ * (s_i * total_degree_jacobian_entry(x_i, deg))
                        end
                    end
                    _ => begin
                        evaluate_and_jacobian!(u, U, H.start, x, EMPTY_PARAMS)
                        if !isone(H.γ)
                            umem = u.mem
                            @inbounds @simd for i in 1:m
                                umem[i] *= γ
                            end
                            Umem = U.mem
                            if strideU == m
                                @inbounds @simd for idx in 1:(m * n)
                                    Umem[idx] *= γ
                                end
                            else
                                @inbounds for j in 1:n
                                    colU = (j - 1) * strideU
                                    @simd for i in 1:m
                                        Umem[colU + i] *= γ
                                    end
                                end
                            end
                        end
                    end
                end
                return nothing
            end
            u_target = sl_u_target(H, $V)
            evaluate_and_jacobian!(u_target, U, H.target, x, EMPTY_PARAMS)
            @match H.start begin
                SystemBackend.TotalDegreeStart(start_sys) => begin
                    if $V === ComplexF64 && isreal(t)
                        tr = real(t)
                        combine_total_degree_jac!(u, U, start_sys, u_target, x, H.γ * tr, 1.0 - tr)
                    else
                        τ = $V(t)
                        combine_total_degree_jac!(
                            u, U, start_sys, u_target, x, $V(H.γ) * τ, one($V) - τ,
                        )
                    end
                end
                _ => evaluate_and_jacobian_generic_start!(u, U, H, x, t)
            end
            return nothing
        end

        @noinline function taylor1_generic_start!(
                u::FSVec{$V}, H::StraightLineHomotopy, x::FSVec{$V},
            )::Nothing
            u_start = sl_u_start(H, $V)
            u_target = sl_u_target(H, $V)
            evaluate!(u_start, H.start, x, EMPTY_PARAMS)
            umem = u.mem
            usmem = u_start.mem
            utmem = u_target.mem
            γ = $V(H.γ)
            @inbounds @simd for i in 1:length(utmem)
                umem[i] = γ * usmem[i] - utmem[i]
            end
            return nothing
        end

        @noinline function taylor!(
                u::FSVec{$V}, ::Val{1}, H::StraightLineHomotopy,
                x::FSVec{$V}, ::ComplexF64,
            )::Nothing
            u_target = sl_u_target(H, $V)
            evaluate!(u_target, H.target, x, EMPTY_PARAMS)
            @match H.start begin
                SystemBackend.TotalDegreeStart(start_sys) => begin
                    umem = u.mem
                    utmem = u_target.mem
                    xmem = x.mem
                    smem = start_sys.scales.mem
                    degs = start_sys.degrees
                    γ = $V(H.γ)
                    @inbounds for i in 1:length(utmem)
                        g_i = smem[i] * total_degree_value(xmem[i], degs[i])
                        umem[i] = γ * g_i - utmem[i]
                    end
                end
                _ => taylor1_generic_start!(u, H, x)
            end
            return nothing
        end
    end
end

@inline function taylor_prefix!(
        dst::TaylorVector{K, T},
        src::TaylorVector{N, T},
    )::Nothing where {K, N, T}
    (K <= N && size(dst.data, 2) == size(src.data, 2)) || throw(
        ArgumentError(
            "`taylor_prefix!` requires `K <= N` and equal vector lengths, got " *
                "`TaylorVector{$K}` of length $(size(dst.data, 2)) and " *
                "`TaylorVector{$N}` of length $(size(src.data, 2)).",
        ),
    )
    @inbounds for j in axes(src.data, 2), i in 1:K
        dst.data[i, j] = src.data[i, j]
    end
    return nothing
end

@inline function combine_total_degree_taylor2!(
        u::FSVec{V}, start_sys::TotalDegreeStartSystem,
        u_cross_target::FSVec{V}, u_target::FSVec{V},
        tx::TaylorVector{3, V}, γ::V, t_val::T, t1::T,
    )::Nothing where {
        V <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    uctmem = u_cross_target.mem
    utmem = u_target.mem
    txmem = tx.data.mem
    txs = size(tx.data, 1)
    smem = start_sys.scales.mem
    degs = start_sys.degrees
    m = length(utmem)
    @inbounds for i in 1:m
        s_i = smem[i]
        d = degs[i]
        base = (i - 1) * txs
        if d == 2
            x0 = txmem[base + 1]
            x1 = txmem[base + 2]
            x2 = txmem[base + 3]
            g_cross = (2.0 * s_i) * (x0 * x1)
            g_curr = s_i * (2.0 * (x0 * x2) + x1 * x1)
        elseif d == 1
            g_cross = s_i * txmem[base + 2]
            g_curr = s_i * txmem[base + 3]
        elseif d == 3
            x0 = txmem[base + 1]
            x1 = txmem[base + 2]
            x2 = txmem[base + 3]
            x0_2 = x0 * x0
            g_cross = s_i * (3.0 * (x0_2 * x1))
            g_curr = s_i * (3.0 * (x0_2 * x2 + x0 * (x1 * x1)))
        else
            p_i = taylor_op_pow_int(tx[i], d)
            g_cross = s_i * p_i[1]
            g_curr = s_i * p_i[2]
        end
        umem[i] = γ * (g_cross + t_val * g_curr) + t1 * utmem[i] - uctmem[i]
    end
    return nothing
end

@inline function combine_total_degree_taylor3!(
        u::FSVec{V}, start_sys::TotalDegreeStartSystem,
        u_cross_target::FSVec{V}, u_target::FSVec{V},
        tx::TaylorVector{4, V}, γ::V, t_val::T, t1::T,
    )::Nothing where {
        V <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    uctmem = u_cross_target.mem
    utmem = u_target.mem
    txmem = tx.data.mem
    txs = size(tx.data, 1)
    smem = start_sys.scales.mem
    degs = start_sys.degrees
    m = length(utmem)
    @inbounds for i in 1:m
        s_i = smem[i]
        d = degs[i]
        base = (i - 1) * txs
        if d == 2
            x0 = txmem[base + 1]
            x1 = txmem[base + 2]
            x2 = txmem[base + 3]
            x3 = txmem[base + 4]
            g_cross = s_i * (2.0 * (x0 * x2) + x1 * x1)
            g_curr = (2.0 * s_i) * (x0 * x3 + x1 * x2)
        elseif d == 1
            g_cross = s_i * txmem[base + 3]
            g_curr = s_i * txmem[base + 4]
        elseif d == 3
            x0 = txmem[base + 1]
            x1 = txmem[base + 2]
            x2 = txmem[base + 3]
            x3 = txmem[base + 4]
            x0_2 = x0 * x0
            x1_2 = x1 * x1
            g_cross = s_i * (3.0 * (x0_2 * x2 + x0 * x1_2))
            g_curr = s_i * (3.0 * (x0_2 * x3 + 2.0 * (x0 * x1 * x2)) + x1_2 * x1)
        else
            p_i = taylor_op_pow_int(tx[i], d)
            g_cross = s_i * p_i[2]
            g_curr = s_i * p_i[3]
        end
        umem[i] = γ * (g_cross + t_val * g_curr) + t1 * utmem[i] - uctmem[i]
    end
    return nothing
end

@inline function combine_taylor_pair!(
        u::FSVec{V},
        u_cross_start::FSVec{V}, u_start::FSVec{V},
        u_cross_target::FSVec{V}, u_target::FSVec{V},
        γ::V, t_val::T, t1::T,
    )::Nothing where {
        V <: Union{ComplexF64, ComplexDF64},
        T <: Union{Float64, ComplexF64, DoubleF64, ComplexDF64},
    }
    umem = u.mem
    ucsmem = u_cross_start.mem
    usmem = u_start.mem
    uctmem = u_cross_target.mem
    utmem = u_target.mem
    m = length(utmem)
    @inbounds @simd for i in 1:m
        umem[i] = γ * (ucsmem[i] + t_val * usmem[i]) + t1 * utmem[i] - uctmem[i]
    end
    return nothing
end

for V in (ComplexF64, ComplexDF64)
    @eval begin
        @noinline function taylor_pair_generic_start!(
                u::FSVec{$V}, v::Val{K}, H::StraightLineHomotopy,
                tx::TaylorVector{N, $V}, t::ComplexF64,
            )::Nothing where {K, N}
            u_cross_start = sl_u_cross_start(H, $V)
            u_start = sl_u_start(H, $V)
            u_cross_target = sl_u_cross_target(H, $V)
            u_target = sl_u_target(H, $V)
            taylor_pair!(u_cross_start, u_start, v, H.start, tx, EMPTY_PARAMS)
            if $V === ComplexF64 && isreal(t)
                tr = real(t)
                combine_taylor_pair!(
                    u, u_cross_start, u_start, u_cross_target, u_target, H.γ, tr, 1.0 - tr,
                )
            else
                τ = $V(t)
                combine_taylor_pair!(
                    u, u_cross_start, u_start, u_cross_target, u_target,
                    $V(H.γ), τ, one($V) - τ,
                )
            end
            return nothing
        end

        @noinline function taylor!(
                u::FSVec{$V}, ::Val{2}, H::StraightLineHomotopy,
                tx::TaylorVector{3, $V}, t::ComplexF64,
            )::Nothing
            u_cross_target = sl_u_cross_target(H, $V)
            u_target = sl_u_target(H, $V)
            taylor_pair!(u_cross_target, u_target, Val(2), H.target, tx, EMPTY_PARAMS)
            @match H.start begin
                SystemBackend.TotalDegreeStart(start_sys) => begin
                    if $V === ComplexF64 && isreal(t)
                        tr = real(t)
                        combine_total_degree_taylor2!(
                            u, start_sys, u_cross_target, u_target, tx, H.γ, tr, 1.0 - tr,
                        )
                    else
                        τ = $V(t)
                        combine_total_degree_taylor2!(
                            u, start_sys, u_cross_target, u_target, tx,
                            $V(H.γ), τ, one($V) - τ,
                        )
                    end
                end
                _ => taylor_pair_generic_start!(u, Val(2), H, tx, t)
            end
            return nothing
        end

        @noinline function taylor!(
                u::FSVec{$V}, ::Val{3}, H::StraightLineHomotopy,
                tx::TaylorVector{4, $V}, t::ComplexF64,
            )::Nothing
            u_cross_target = sl_u_cross_target(H, $V)
            u_target = sl_u_target(H, $V)
            taylor_pair!(u_cross_target, u_target, Val(3), H.target, tx, EMPTY_PARAMS)
            @match H.start begin
                SystemBackend.TotalDegreeStart(start_sys) => begin
                    if $V === ComplexF64 && isreal(t)
                        tr = real(t)
                        combine_total_degree_taylor3!(
                            u, start_sys, u_cross_target, u_target, tx, H.γ, tr, 1.0 - tr,
                        )
                    else
                        τ = $V(t)
                        combine_total_degree_taylor3!(
                            u, start_sys, u_cross_target, u_target, tx,
                            $V(H.γ), τ, one($V) - τ,
                        )
                    end
                end
                _ => taylor_pair_generic_start!(u, Val(3), H, tx, t)
            end
            return nothing
        end
    end
end
