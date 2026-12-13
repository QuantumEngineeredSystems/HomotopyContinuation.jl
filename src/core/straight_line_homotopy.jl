# Loops writing `u` run over the scratch buffers: a wrapper such as `AffineChartHomotopy`
# passes a `u` with extra rows, so `eachindex(u)` would read out of bounds.

struct StraightLineHomotopy <: AbstractHomotopy
    start::SystemEvaluator
    target::SystemEvaluator
    γ::ComplexF64
    u_start::FSVec{ComplexF64}
    u_target::FSVec{ComplexF64}
    u_cross_start::FSVec{ComplexF64}
    u_cross_target::FSVec{ComplexF64}
    ū_start::FSVec{ComplexDF64}
    ū_target::FSVec{ComplexDF64}
    U_start::FSMat{ComplexF64}
    U_target::FSMat{ComplexF64}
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
    return StraightLineHomotopy(
        start, target, γ,
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
        FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
        FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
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

clone_homotopy(H::StraightLineHomotopy)::StraightLineHomotopy =
    StraightLineHomotopy(
    system_evaluator(H.start), system_evaluator(H.target), H.γ,
)

function evaluate!(
        u::FSVec{ComplexF64}, H::StraightLineHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate!(H.u_start, H.start, x, EMPTY_PARAMS)
    evaluate!(H.u_target, H.target, x, EMPTY_PARAMS)
    if isreal(t)
        tr = real(t)
        γt = H.γ * tr
        t1 = 1.0 - tr
        @inbounds for i in eachindex(H.u_start)
            u[i] = γt * H.u_start[i] + t1 * H.u_target[i]
        end
    else
        γt = H.γ * t
        t1 = one(ComplexF64) - t
        @inbounds for i in eachindex(H.u_start)
            u[i] = γt * H.u_start[i] + t1 * H.u_target[i]
        end
    end
    return nothing
end

# The two terms cancel along the path (H(x,t) ≈ 0), so evaluate both systems
# with DF64 output and combine in extended precision, rounding only on store.
function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::StraightLineHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    evaluate!(H.ū_start, H.start, x, EMPTY_PARAMS)
    evaluate!(H.ū_target, H.target, x, EMPTY_PARAMS)
    if isreal(t)
        tr = real(t)
        γt = H.γ * tr
        t1 = 1.0 - tr
        @inbounds for i in eachindex(H.ū_start)
            u[i] = eltype(u)(γt * H.ū_start[i] + t1 * H.ū_target[i])
        end
    else
        γt = H.γ * t
        t1 = one(ComplexF64) - t
        @inbounds for i in eachindex(H.ū_start)
            u[i] = eltype(u)(γt * H.ū_start[i] + t1 * H.ū_target[i])
        end
    end
    return nothing
end

@inline function combine_total_degree_jac!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        start_sys::TotalDegreeStartSystem,
        u_target::FSVec{ComplexF64}, U_target::FSMat{ComplexF64},
        x::FSVec{ComplexF64}, γt::ComplexF64, t1::T,
    )::Nothing where {T <: Union{Float64, ComplexF64}}
    Umem = U.mem
    Utmem = U_target.mem
    m, n = size(U_target)
    strideU = size(U, 1)
    if strideU == m
        lenU = length(Utmem)
        @inbounds @simd for idx in 1:lenU
            Umem[idx] = t1 * Utmem[idx]
        end
    else
        @inbounds for j in 1:n
            colU = (j - 1) * strideU
            colT = (j - 1) * m
            @simd for i in 1:m
                Umem[colU + i] = t1 * Utmem[colT + i]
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
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        u_start::FSVec{ComplexF64}, U_start::FSMat{ComplexF64},
        u_target::FSVec{ComplexF64}, U_target::FSMat{ComplexF64},
        γt::ComplexF64, t1::T,
    )::Nothing where {T <: Union{Float64, ComplexF64}}
    umem = u.mem
    usmem = u_start.mem
    utmem = u_target.mem
    m, n = size(U_start)
    @inbounds @simd for i in 1:m
        umem[i] = γt * usmem[i] + t1 * utmem[i]
    end
    Umem = U.mem
    Usmem = U_start.mem
    Utmem = U_target.mem
    strideU = size(U, 1)
    if strideU == m
        lenU = length(Usmem)
        @inbounds @simd for idx in 1:lenU
            Umem[idx] = γt * Usmem[idx] + t1 * Utmem[idx]
        end
    else
        @inbounds for j in 1:n
            colU = (j - 1) * strideU
            colS = (j - 1) * m
            @simd for i in 1:m
                Umem[colU + i] = γt * Usmem[colS + i] + t1 * Utmem[colS + i]
            end
        end
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::StraightLineHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate_and_jacobian!(H.u_target, H.U_target, H.target, x, EMPTY_PARAMS)
    @match H.start begin
        SystemBackend.TotalDegreeStart(start_sys) => begin
            if isreal(t)
                tr = real(t)
                combine_total_degree_jac!(u, U, start_sys, H.u_target, H.U_target, x, H.γ * tr, 1.0 - tr)
            else
                combine_total_degree_jac!(u, U, start_sys, H.u_target, H.U_target, x, H.γ * t, one(ComplexF64) - t)
            end
        end
        _ => begin
            evaluate_and_jacobian!(H.u_start, H.U_start, H.start, x, EMPTY_PARAMS)
            if isreal(t)
                tr = real(t)
                combine_jac!(u, U, H.u_start, H.U_start, H.u_target, H.U_target, H.γ * tr, 1.0 - tr)
            else
                combine_jac!(u, U, H.u_start, H.U_start, H.u_target, H.U_target, H.γ * t, one(ComplexF64) - t)
            end
        end
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::StraightLineHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate!(H.u_start, H.start, x, EMPTY_PARAMS)
    evaluate!(H.u_target, H.target, x, EMPTY_PARAMS)
    @inbounds for i in eachindex(H.u_start)
        u[i] = H.γ * H.u_start[i] - H.u_target[i]
    end
    return nothing
end

"""
    taylor_prefix!(dst::TaylorVector{K}, src::TaylorVector{N}) -> nothing

Copy the first `K` coefficients of every series in `src` into `dst`, which has the
same length and `K ≤ N`, so that a `TaylorVector` built for a higher order feeds a
`taylor!` call of a lower order.
"""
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

function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::StraightLineHomotopy,
        tx::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    taylor_pair!(H.u_cross_start, H.u_start, Val(2), H.start, tx, EMPTY_PARAMS)
    taylor_pair!(H.u_cross_target, H.u_target, Val(2), H.target, tx, EMPTY_PARAMS)
    if isreal(t)
        tr = real(t)
        t1 = 1.0 - tr
        @inbounds for i in eachindex(H.u_start)
            u[i] = H.γ * (H.u_cross_start[i] + tr * H.u_start[i]) +
                t1 * H.u_target[i] - H.u_cross_target[i]
        end
    else
        t1 = one(ComplexF64) - t
        @inbounds for i in eachindex(H.u_start)
            u[i] = H.γ * (H.u_cross_start[i] + t * H.u_start[i]) +
                t1 * H.u_target[i] - H.u_cross_target[i]
        end
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::StraightLineHomotopy,
        tx::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    taylor_pair!(H.u_cross_start, H.u_start, Val(3), H.start, tx, EMPTY_PARAMS)
    taylor_pair!(H.u_cross_target, H.u_target, Val(3), H.target, tx, EMPTY_PARAMS)
    if isreal(t)
        tr = real(t)
        t1 = 1.0 - tr
        @inbounds for i in eachindex(H.u_start)
            u[i] = H.γ * (H.u_cross_start[i] + tr * H.u_start[i]) +
                t1 * H.u_target[i] - H.u_cross_target[i]
        end
    else
        t1 = one(ComplexF64) - t
        @inbounds for i in eachindex(H.u_start)
            u[i] = H.γ * (H.u_cross_start[i] + t * H.u_start[i]) +
                t1 * H.u_target[i] - H.u_cross_target[i]
        end
    end
    return nothing
end
