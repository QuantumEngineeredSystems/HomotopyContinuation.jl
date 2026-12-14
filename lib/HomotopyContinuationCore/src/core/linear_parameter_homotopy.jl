mutable struct LinearParameterHomotopy{Shortcut} <: AbstractHomotopy
    const system::SystemEvaluator
    const start_p::FSVec{ComplexF64}
    const target_p::FSVec{ComplexF64}
    const p_t::FSVec{ComplexF64}
    const dp::FSVec{ComplexF64}
    const u_dt::FSVec{ComplexF64}
    const x_zero::FSVec{ComplexF64}
    const const_dt::Bool
    u_dt_valid::Bool
    t_cache::ComplexF64
    const tp1::TaylorVector{2, ComplexF64}
    t_cache_ext::ComplexF64
    const p_t_ext::FSVec{ComplexDF64}
    const dp_ext::FSVec{ComplexDF64}
    const tp1_ext::TaylorVector{2, ComplexDF64}
end

# The order-1 shortcut `dH/dt = F(x; start - target)` is valid only for a system
# linear and homogeneous in the parameters (the polyhedral coefficient case).
"""
    CoefficientHomotopy

Linear parameter homotopy `LinearParameterHomotopy{true}` specialized for systems that
are linear and homogeneous in their coefficient parameters, enabling the fast order-1
time-derivative shortcut.
"""
const CoefficientHomotopy = LinearParameterHomotopy{true}

"""
    ParameterHomotopy(F::System, p₁ => p₀)

The homotopy `H(x, t) = F(x; p(t))` where `p(t) = t·p₁ + (1 - t)·p₀` moves
linearly from the start parameters `p₁` (at `t = 1`) to the target parameters
`p₀` (at `t = 0`). Both have `nparameters(F)` entries.
It takes no γ-constant: the segment between generic complex parameter values
avoids the discriminant with probability one. [`set_parameters!`](@ref)
retargets the homotopy.

Its Taylor coefficients are exact for arbitrary parameter dependence.
"""
const ParameterHomotopy = LinearParameterHomotopy{false}

function LinearParameterHomotopy{S}(
        system::SystemEvaluator,
        ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:Number}},
    ) where {S}
    start_parameters, target_parameters = first(ends), last(ends)
    np = nparameters(system)
    length(start_parameters) == np || throw(
        ArgumentError(
            "start parameters have length $(length(start_parameters)), but the system " *
                "has $np parameter(s).",
        ),
    )
    length(target_parameters) == np || throw(
        ArgumentError(
            "target parameters have length $(length(target_parameters)), but the " *
                "system has $np parameter(s).",
        ),
    )
    sp = FSVec{ComplexF64}(collect(ComplexF64, start_parameters))
    tp = FSVec{ComplexF64}(collect(ComplexF64, target_parameters))
    p_t = FSVec{ComplexF64}(zeros(ComplexF64, np))
    dp = FSVec{ComplexF64}(zeros(ComplexF64, np))
    @inbounds for i in eachindex(dp)
        dp[i] = sp[i] - tp[i]
    end

    const_dt = !S && constant_param_derivative(system)
    m, n = size(system)
    u_dt = FSVec{ComplexF64}(zeros(ComplexF64, const_dt ? m : 0))
    x_zero = FSVec{ComplexF64}(zeros(ComplexF64, const_dt ? n : 0))

    H = LinearParameterHomotopy{S}(
        system, sp, tp, p_t, dp, u_dt, x_zero, const_dt, false, complex(NaN, NaN),
        TaylorVector{2, ComplexF64}(np),
        complex(NaN, NaN),
        FSVec{ComplexDF64}(zeros(ComplexDF64, np)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, np)),
        TaylorVector{2, ComplexDF64}(np),
    )
    init_param_taylor_buffers!(H)
    return H
end

ParameterHomotopy(
    F::System, ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:Number}},
) = ParameterHomotopy(system_evaluator(F), ends)

Base.size(H::LinearParameterHomotopy) = size(H.system)
extended_jacobian_supported(H::LinearParameterHomotopy)::Bool =
    extended_jacobian_supported(H.system)

function Base.show(io::IO, H::ParameterHomotopy)
    m, n = size(H)
    print(
        io, "ParameterHomotopy of length ", m, " in ", pluralize(n, "variable"),
        " with ", pluralize(length(H.start_p), "parameter"),
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", H::ParameterHomotopy)
    show(io, H)
    print(io, "\n • start_parameters → ")
    show(io, collect(H.start_p))
    print(io, "\n • target_parameters → ")
    show(io, collect(H.target_p))
    return nothing
end

clone_homotopy(H::LinearParameterHomotopy{S}) where {S} =
    LinearParameterHomotopy{S}(
    system_evaluator(H.system), H.start_p => H.target_p,
)

function check_parameter_length(
        H::LinearParameterHomotopy, p::AbstractVector{<:Number}, which::String,
    )::Nothing
    length(p) == length(H.start_p) || throw(
        ArgumentError(
            lazy"$which parameters have length $(length(p)), but the homotopy has $(length(H.start_p)) parameter(s).",
        ),
    )
    return nothing
end

function init_param_taylor_buffers!(H::LinearParameterHomotopy)::Nothing
    spmem = H.start_p.mem
    tpmem = H.target_p.mem
    dpmem = H.dp.mem
    tp1mem = H.tp1.data.mem
    dp_ext_mem = H.dp_ext.mem
    tp1_ext_mem = H.tp1_ext.data.mem
    np = length(dpmem)
    @inbounds for i in 1:np
        tp1mem[2 * i] = dpmem[i]
        d_ext = ComplexDF64(spmem[i]) - ComplexDF64(tpmem[i])
        dp_ext_mem[i] = d_ext
        tp1_ext_mem[2 * i] = d_ext
    end
    return nothing
end

function retargeted!(H::LinearParameterHomotopy)::Nothing
    dpmem = H.dp.mem
    spmem = H.start_p.mem
    tpmem = H.target_p.mem
    @inbounds @simd for i in 1:length(dpmem)
        dpmem[i] = spmem[i] - tpmem[i]
    end
    init_param_taylor_buffers!(H)
    H.u_dt_valid = false
    H.t_cache = complex(NaN, NaN)  # NaN never == t, so the p(t) cache invalidates
    H.t_cache_ext = complex(NaN, NaN)
    return nothing
end

"""
    set_parameters!(H, start => target) -> nothing

Move the homotopy `H` to track from `start` (at `t = 1`) to `target` (at
`t = 0`), keeping its buffers. For a [`ParameterHomotopy`](@ref) both ends are
parameter vectors with `nparameters` entries of the system `H` was built from.
For an [`IntrinsicSubspaceHomotopy`](@ref), an [`ExtrinsicSubspaceHomotopy`](@ref)
or a [`SubspaceTracker`](@ref) both ends are [`AffineSubspace`](@ref)s, and the
start is rotated by the homotopy's `gamma` as at construction. An
[`AffineChartHomotopy`](@ref) retargets the homotopy it wraps.
[`start_parameters!`](@ref) and [`target_parameters!`](@ref) change one end
only.
"""
function set_parameters!(
        H::LinearParameterHomotopy,
        ends::Pair{<:AbstractVector{<:Number}, <:AbstractVector{<:Number}},
    )::Nothing
    p, q = first(ends), last(ends)
    check_parameter_length(H, p, "start")
    check_parameter_length(H, q, "target")
    copyto!(H.start_p, p)
    copyto!(H.target_p, q)
    return retargeted!(H)
end

function start_parameters!(H::LinearParameterHomotopy, p::AbstractVector{<:Number})::Nothing
    check_parameter_length(H, p, "start")
    copyto!(H.start_p, p)
    return retargeted!(H)
end

function target_parameters!(H::LinearParameterHomotopy, q::AbstractVector{<:Number})::Nothing
    check_parameter_length(H, q, "target")
    copyto!(H.target_p, q)
    return retargeted!(H)
end

# p(t) is affine in t, so `tp1` carries the full parameter series `(p(t), dp)`: row 2
# stays fixed across steps and row 1 is updated alongside `p_t` whenever `t` changes.
@inline function update_p!(H::LinearParameterHomotopy, t::ComplexF64)::Nothing
    H.t_cache == t && return nothing
    ptmem = H.p_t.mem
    spmem = H.start_p.mem
    tpmem = H.target_p.mem
    tp1mem = H.tp1.data.mem
    np = length(ptmem)
    # Use real arithmetic when t is real to avoid complex-multiply roundoff.
    if isreal(t)
        s = real(t)
        s1 = 1.0 - s
        @inbounds @simd for i in 1:np
            p_i = s * spmem[i] + s1 * tpmem[i]
            ptmem[i] = p_i
            tp1mem[2 * i - 1] = p_i
        end
    else
        t1 = one(ComplexF64) - t
        @inbounds @simd for i in 1:np
            p_i = t * spmem[i] + t1 * tpmem[i]
            ptmem[i] = p_i
            tp1mem[2 * i - 1] = p_i
        end
    end
    H.t_cache = t
    return nothing
end

# Evaluate from the nearer endpoint (target_p near t = 0, start_p near t = 1) so
# double-double parameter interpolation keeps full precision near both ends.
@inline function update_p_ext!(H::LinearParameterHomotopy, t::ComplexF64)::Nothing
    H.t_cache_ext == t && return nothing
    ptmem = H.p_t_ext.mem
    spmem = H.start_p.mem
    tpmem = H.target_p.mem
    dpmem = H.dp_ext.mem
    tp1mem = H.tp1_ext.data.mem
    np = length(ptmem)
    from_target = abs2(t) <= abs2(t - 1.0)
    τ = ComplexDF64(t)
    τ_m1 = τ - one(ComplexDF64)
    @inbounds for i in 1:np
        d = dpmem[i]
        val = from_target ? ComplexDF64(tpmem[i]) + τ * d : ComplexDF64(spmem[i]) + τ_m1 * d
        ptmem[i] = val
        tp1mem[2 * i - 1] = val
    end
    H.t_cache_ext = t
    return nothing
end

@noinline function evaluate!(
        u::FSVec{ComplexF64}, H::LinearParameterHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_p!(H, t)
    evaluate!(u, H.system, x, H.p_t)
    return nothing
end

@noinline function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::LinearParameterHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    update_p_ext!(H, t)
    evaluate!(u, H.system, x, H.p_t_ext)
    return nothing
end

@noinline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::LinearParameterHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    update_p!(H, t)
    evaluate_and_jacobian!(u, U, H.system, x, H.p_t)
    return nothing
end

@noinline function evaluate_and_jacobian!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64},
        H::LinearParameterHomotopy, x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    update_p_ext!(H, t)
    evaluate_and_jacobian!(u, U, H.system, x, H.p_t_ext)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::LinearParameterHomotopy{true},
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    evaluate!(u, H.system, x, H.dp)
    return nothing
end

@noinline throw_lph_dim_mismatch() =
    throw(DimensionMismatch("buffer dimensions do not match homotopy dimensions"))

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::LinearParameterHomotopy{false},
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    if H.const_dt
        udtmem = H.u_dt.mem
        (length(u) >= length(udtmem) && length(x) >= length(H.x_zero)) ||
            throw_lph_dim_mismatch()
        if !H.u_dt_valid
            tp1mem = H.tp1.data.mem
            np = length(H.dp.mem)
            @inbounds for i in 1:np
                tp1mem[2 * i - 1] = zero(ComplexF64)
            end
            H.t_cache = complex(NaN, NaN)
            taylor!(H.u_dt, Val(1), H.system, H.x_zero, H.tp1)
            H.u_dt_valid = true
        end
        umem = u.mem
        @inbounds @simd for i in 1:length(udtmem)
            umem[i] = udtmem[i]
        end
        return nothing
    end
    update_p!(H, t)
    taylor!(u, Val(1), H.system, x, H.tp1)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::LinearParameterHomotopy,
        tx::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    update_p!(H, t)
    taylor!(u, Val(2), H.system, tx, H.tp1)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::LinearParameterHomotopy,
        tx::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    update_p!(H, t)
    taylor!(u, Val(3), H.system, tx, H.tp1)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexDF64}, ::Val{1}, H::LinearParameterHomotopy{true},
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    evaluate!(u, H.system, x, H.dp_ext)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexDF64}, ::Val{1}, H::LinearParameterHomotopy{false},
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    update_p_ext!(H, t)
    taylor!(u, Val(1), H.system, x, H.tp1_ext)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexDF64}, ::Val{2}, H::LinearParameterHomotopy,
        tx::TaylorVector{3, ComplexDF64}, t::ComplexF64,
    )::Nothing
    update_p_ext!(H, t)
    taylor!(u, Val(2), H.system, tx, H.tp1_ext)
    return nothing
end

@noinline function taylor!(
        u::FSVec{ComplexDF64}, ::Val{3}, H::LinearParameterHomotopy,
        tx::TaylorVector{4, ComplexDF64}, t::ComplexF64,
    )::Nothing
    update_p_ext!(H, t)
    taylor!(u, Val(3), H.system, tx, H.tp1_ext)
    return nothing
end
