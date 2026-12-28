struct AlgebraicOps end
struct AllOps end

struct DeviceSLP{T <: AbstractFloat, Ops, VA, VRUN, VC <: AbstractVector{Complex{T}}, VR, VJ}
    args::VA
    runs::VRUN
    constants::VC
    u_rows::VR
    u_slots::VR
    U_assignments::VJ
    param_offset::Int32
    var_offset::Int32
    n_runs::Int32
    n_u::Int32
    n_U::Int32
    tape_len::Int32
    m::Int32
    n::Int32
    np::Int32
    all_u_assigned::Bool
    all_U_assigned::Bool
end

function Adapt.adapt_structure(to, s::DeviceSLP{T, Ops}) where {T <: AbstractFloat, Ops}
    args = adapt(to, s.args)
    runs = adapt(to, s.runs)
    consts = adapt(to, s.constants)
    u_rows = adapt(to, s.u_rows)
    u_slots = adapt(to, s.u_slots)
    U_assg = adapt(to, s.U_assignments)
    return DeviceSLP{
        T, Ops, typeof(args), typeof(runs), typeof(consts), typeof(u_rows), typeof(U_assg),
    }(
        args, runs, consts, u_rows, u_slots, U_assg,
        s.param_offset, s.var_offset,
        s.n_runs, s.n_u, s.n_U, s.tape_len,
        s.m, s.n, s.np, s.all_u_assigned, s.all_U_assigned,
    )
end

function make_host_slp(
        ::Type{T}, ::Type{Ops}, s::HCN.GPUSLPData,
    ) where {T <: AbstractFloat, Ops}
    consts = Vector{Complex{T}}(undef, length(s.constants))
    @inbounds for i in eachindex(consts)
        consts[i] = Complex{T}(s.constants[i])
    end
    return DeviceSLP{
        T, Ops, typeof(s.args), typeof(s.runs), typeof(consts),
        typeof(s.u_rows), typeof(s.U_assignments),
    }(
        s.args,
        s.runs,
        consts,
        s.u_rows,
        s.u_slots,
        s.U_assignments,
        s.param_offset,
        s.var_offset,
        s.n_runs,
        Int32(length(s.u_rows)),
        Int32(length(s.U_assignments)),
        s.tape_len,
        s.m,
        s.n,
        s.np,
        s.all_u_assigned,
        s.all_U_assigned,
    )
end

struct DeviceLinearRows{T <: AbstractFloat, VI, VC <: AbstractVector{Complex{T}}}
    offsets::VI
    vars::VI
    coeffs::VC
    rhs::VC
    nrows::Int32
end

Adapt.@adapt_structure DeviceLinearRows

function make_host_linear_rows(::Type{T}, r::HCN.GPULinearRows) where {T <: AbstractFloat}
    coeffs = Vector{Complex{T}}(undef, length(r.coeffs))
    @inbounds for i in eachindex(coeffs)
        coeffs[i] = Complex{T}(r.coeffs[i])
    end
    rhs = Vector{Complex{T}}(undef, length(r.rhs))
    @inbounds for i in eachindex(rhs)
        rhs[i] = Complex{T}(r.rhs[i])
    end
    return DeviceLinearRows(r.offsets, r.vars, coeffs, rhs, Int32(length(rhs)))
end

function convert_cvec(::Type{T}, v::Vector{ComplexF64})::Vector{Complex{T}} where {T <: AbstractFloat}
    out = Vector{Complex{T}}(undef, length(v))
    @inbounds for i in eachindex(out)
        out[i] = Complex{T}(v[i])
    end
    return out
end

struct DeviceProductStarts{T <: AbstractFloat, VI, VC <: AbstractVector{Complex{T}}}
    var_offsets::VI
    vars::VI
    root_offsets::VI
    block_nroots::VI
    roots::VC
    nblocks::Int32
end

Adapt.@adapt_structure DeviceProductStarts

function make_host_product_starts(
        ::Type{T}, starts::HCN.CartesianProductStarts,
    ) where {T <: AbstractFloat}
    nb = length(starts.block_vars)
    var_offsets = Vector{Int32}(undef, nb + 1)
    root_offsets = Vector{Int32}(undef, nb + 1)
    block_nroots = Vector{Int32}(undef, nb)
    total_vars = 0
    total_roots = 0
    for b in 1:nb
        var_offsets[b] = Int32(total_vars + 1)
        root_offsets[b] = Int32(total_roots + 1)
        k = length(starts.block_vars[b])
        d = size(starts.block_roots[b], 2)
        block_nroots[b] = Int32(d)
        total_vars += k
        total_roots += k * d
    end
    var_offsets[nb + 1] = Int32(total_vars + 1)
    root_offsets[nb + 1] = Int32(total_roots + 1)
    vars = Vector{Int32}(undef, total_vars)
    roots = Vector{Complex{T}}(undef, total_roots)
    vp = 0
    rp = 0
    @inbounds for b in 1:nb
        for v in starts.block_vars[b]
            vp += 1
            vars[vp] = Int32(v)
        end
        R = starts.block_roots[b]
        for j in 1:size(R, 2), i in 1:size(R, 1)
            rp += 1
            roots[rp] = Complex{T}(R[i, j])
        end
    end
    return DeviceProductStarts(var_offsets, vars, root_offsets, block_nroots, roots, Int32(nb))
end

function convert_cmat(::Type{T}, m::Matrix{ComplexF64})::Matrix{Complex{T}} where {T <: AbstractFloat}
    out = Matrix{Complex{T}}(undef, size(m))
    @inbounds for i in eachindex(out)
        out[i] = Complex{T}(m[i])
    end
    return out
end

function convert_rvec(::Type{T}, v::Vector{Float64})::Vector{T} where {T <: AbstractFloat}
    out = Vector{T}(undef, length(v))
    @inbounds for i in eachindex(out)
        out[i] = T(v[i])
    end
    return out
end

function convert_rmat(::Type{T}, m::Matrix{Float64})::Matrix{T} where {T <: AbstractFloat}
    out = Matrix{T}(undef, size(m))
    @inbounds for i in eachindex(out)
        out[i] = T(m[i])
    end
    return out
end

abstract type AbstractDeviceHomotopy{T <: AbstractFloat} end

struct DeviceTotalDegreeHomotopy{T <: AbstractFloat, SLPJ, SLPE, VI, VR, LR, MC} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    td_degrees::VI
    td_scales::VR
    γ::Complex{T}
    target_rows::LR
    rand_A::MC
    rand_perm::VI
    has_rand::Bool
    n::Int32
    m_target_full::Int32
end

Adapt.@adapt_structure DeviceTotalDegreeHomotopy

struct DeviceStartTargetHomotopy{T <: AbstractFloat, SLPJ, SLPE, SLPS, LR1, LR2, MC, VI} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    start_jac::SLPS
    γ::Complex{T}
    target_rows::LR1
    homotopy_rows::LR2
    rand_A::MC
    rand_perm::VI
    has_rand::Bool
    n::Int32
    m_target_full::Int32
end

Adapt.@adapt_structure DeviceStartTargetHomotopy

struct DeviceParameterHomotopy{T <: AbstractFloat, SLPJ, SLPE, VC, LR1, LR2} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    start_p::VC
    target_p::VC
    target_rows::LR1
    homotopy_rows::LR2
    n::Int32
end

function DeviceParameterHomotopy(
        target_jac::DeviceSLP{T}, target_eval, start_p, target_p,
        target_rows, homotopy_rows, n::Int32,
    ) where {T <: AbstractFloat}
    return DeviceParameterHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(start_p),
        typeof(target_rows), typeof(homotopy_rows),
    }(target_jac, target_eval, start_p, target_p, target_rows, homotopy_rows, n)
end

Adapt.@adapt_structure DeviceParameterHomotopy

struct DeviceParameterSweepHomotopy{T <: AbstractFloat, SLPJ, SLPE, VC, MC, LR1, LR2} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    start_p::VC
    target_ps::MC
    n_starts::Int32
    first_target::Int32
    target_rows::LR1
    homotopy_rows::LR2
    n::Int32
end

function DeviceParameterSweepHomotopy(
        target_jac::DeviceSLP{T}, target_eval, start_p, target_ps,
        n_starts::Int32, first_target::Int32, target_rows, homotopy_rows, n::Int32,
    ) where {T <: AbstractFloat}
    return DeviceParameterSweepHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(start_p), typeof(target_ps),
        typeof(target_rows), typeof(homotopy_rows),
    }(target_jac, target_eval, start_p, target_ps, n_starts, first_target, target_rows, homotopy_rows, n)
end

Adapt.@adapt_structure DeviceParameterSweepHomotopy

struct DevicePolyhedralHomotopy{T <: AbstractFloat, SLPJ, SLPE, VC, MR, VR, VI} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    start_p::VC
    target_p::VC
    poly_w::MR
    poly_w_max::VR
    poly_tau0::VR
    poly_cell_idx::VI
    n::Int32
end

function DevicePolyhedralHomotopy(
        target_jac::DeviceSLP{T}, target_eval, start_p, target_p,
        poly_w, poly_w_max, poly_tau0, poly_cell_idx, n::Int32,
    ) where {T <: AbstractFloat}
    return DevicePolyhedralHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(start_p),
        typeof(poly_w), typeof(poly_w_max), typeof(poly_cell_idx),
    }(
        target_jac, target_eval, start_p, target_p,
        poly_w, poly_w_max, poly_tau0, poly_cell_idx, n,
    )
end

Adapt.@adapt_structure DevicePolyhedralHomotopy

struct DeviceMonodromyHomotopy{T <: AbstractFloat, SLPJ, SLPE, MC, LR1, LR2} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    start_ps::MC
    target_ps::MC
    target_rows::LR1
    homotopy_rows::LR2
    n::Int32
end

function DeviceMonodromyHomotopy(
        target_jac::DeviceSLP{T}, target_eval, start_ps, target_ps,
        target_rows, homotopy_rows, n::Int32,
    ) where {T <: AbstractFloat}
    return DeviceMonodromyHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(start_ps),
        typeof(target_rows), typeof(homotopy_rows),
    }(target_jac, target_eval, start_ps, target_ps, target_rows, homotopy_rows, n)
end

Adapt.@adapt_structure DeviceMonodromyHomotopy

struct DeviceExtrinsicSubspaceHomotopy{T <: AbstractFloat, SLPJ, SLPE, MC, VR, VC, LR1, LR2} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    Q::MC
    Q_cos::MC
    Θ::VR
    b0::VC
    a_minus_b::VC
    target_rows::LR1
    homotopy_rows::LR2
    n::Int32
    k::Int32
end

function DeviceExtrinsicSubspaceHomotopy(
        target_jac::DeviceSLP{T}, target_eval, Q, Q_cos, Θ, b0, a_minus_b,
        target_rows, homotopy_rows, n::Int32, k::Int32,
    ) where {T <: AbstractFloat}
    return DeviceExtrinsicSubspaceHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(Q), typeof(Θ), typeof(b0),
        typeof(target_rows), typeof(homotopy_rows),
    }(target_jac, target_eval, Q, Q_cos, Θ, b0, a_minus_b, target_rows, homotopy_rows, n, k)
end

Adapt.@adapt_structure DeviceExtrinsicSubspaceHomotopy

struct DeviceIntrinsicSubspaceHomotopy{T <: AbstractFloat, SLPJ, SLPE, MC, VR, VC, LR} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    Q::MC
    Q_cos::MC
    Θ::VR
    b0::VC
    a_minus_b::VC
    target_rows::LR
    n::Int32
    n_amb::Int32
end

function DeviceIntrinsicSubspaceHomotopy(
        target_jac::DeviceSLP{T}, target_eval, Q, Q_cos, Θ, b0, a_minus_b,
        target_rows, n::Int32, n_amb::Int32,
    ) where {T <: AbstractFloat}
    return DeviceIntrinsicSubspaceHomotopy{
        T, typeof(target_jac), typeof(target_eval), typeof(Q), typeof(Θ), typeof(b0),
        typeof(target_rows),
    }(target_jac, target_eval, Q, Q_cos, Θ, b0, a_minus_b, target_rows, n, n_amb)
end

Adapt.@adapt_structure DeviceIntrinsicSubspaceHomotopy

# Every concrete `AbstractDeviceHomotopy` must declare whether ∂H/∂t is fused inside
# `eval_homotopy_jac_soa!` (`true`) or computed via forward-mode dual `eval_homotopy_param_ht_soa!`
# (`false`). No fallback on `AbstractDeviceHomotopy` so a new subtype cannot silently run with ht = 0.
@inline has_fused_ht(::DeviceTotalDegreeHomotopy)::Bool = true
@inline has_fused_ht(::DeviceStartTargetHomotopy)::Bool = true
@inline has_fused_ht(::DeviceExtrinsicSubspaceHomotopy)::Bool = true
@inline has_fused_ht(::DeviceParameterHomotopy)::Bool = false
@inline has_fused_ht(::DeviceParameterSweepHomotopy)::Bool = false
@inline has_fused_ht(::DevicePolyhedralHomotopy)::Bool = false
@inline has_fused_ht(::DeviceMonodromyHomotopy)::Bool = false
@inline has_fused_ht(::DeviceIntrinsicSubspaceHomotopy)::Bool = false
@inline has_param_ht(H::AbstractDeviceHomotopy)::Bool = !has_fused_ht(H)

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUTotalDegreeSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    return DeviceTotalDegreeHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        spec.degrees,
        convert_rvec(T, spec.scales),
        Complex{T}(spec.γ),
        make_host_linear_rows(T, tr.target_rows),
        convert_cmat(T, spec.rand_A),
        spec.rand_perm,
        !isempty(spec.rand_perm),
        Int32(tr.n),
        Int32(tr.m_target_full),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUStartTargetSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    return DeviceStartTargetHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        make_host_slp(T, Ops, spec.start_jac),
        Complex{T}(spec.γ),
        make_host_linear_rows(T, tr.target_rows),
        make_host_linear_rows(T, spec.homotopy_rows),
        convert_cmat(T, spec.rand_A),
        spec.rand_perm,
        !isempty(spec.rand_perm),
        Int32(tr.n),
        Int32(tr.m_target_full),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUParameterSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    return DeviceParameterHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        convert_cvec(T, spec.start_p),
        convert_cvec(T, spec.target_p),
        make_host_linear_rows(T, tr.target_rows),
        make_host_linear_rows(T, spec.homotopy_rows),
        Int32(tr.n),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUParameterSweepSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    return DeviceParameterSweepHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        convert_cvec(T, spec.start_p),
        convert_cmat(T, spec.target_ps),
        Int32(spec.n_starts),
        Int32(spec.first_target),
        make_host_linear_rows(T, tr.target_rows),
        make_host_linear_rows(T, spec.homotopy_rows),
        Int32(tr.n),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUPolyhedralSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    return DevicePolyhedralHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        convert_cvec(T, spec.start_p),
        convert_cvec(T, spec.target_p),
        convert_rmat(T, spec.w),
        convert_rvec(T, spec.w_max),
        convert_rvec(T, spec.tau0),
        spec.cell_idx,
        Int32(tr.n),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUExtrinsicSubspaceSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    sub = spec.subspace
    return DeviceExtrinsicSubspaceHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        convert_cmat(T, sub.Q),
        convert_cmat(T, sub.Q_cos),
        convert_rvec(T, sub.Θ),
        convert_cvec(T, sub.b0),
        convert_cvec(T, sub.a_minus_b),
        make_host_linear_rows(T, tr.target_rows),
        make_host_linear_rows(T, spec.homotopy_rows),
        Int32(tr.n),
        Int32(length(sub.Θ)),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUIntrinsicSubspaceSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    sub = spec.subspace
    return DeviceIntrinsicSubspaceHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        convert_cmat(T, sub.Q),
        convert_cmat(T, sub.Q_cos),
        convert_rvec(T, sub.Θ),
        convert_cvec(T, sub.b0),
        convert_cvec(T, sub.a_minus_b),
        make_host_linear_rows(T, tr.target_rows),
        Int32(tr.n),
        Int32(tr.target_jac.n),
    )
end

function device_homotopy(
        ::Type{T}, ::Type{Ops}, spec::HCN.GPUMonodromyLoopSpec,
    ) where {T <: AbstractFloat, Ops}
    tr = spec.tracking
    empty_ps = Matrix{Complex{T}}(undef, 0, 0)
    return DeviceMonodromyHomotopy(
        make_host_slp(T, Ops, tr.target_jac),
        make_host_slp(T, Ops, tr.target_eval),
        empty_ps,
        empty_ps,
        make_host_linear_rows(T, tr.target_rows),
        make_host_linear_rows(T, spec.homotopy_rows),
        Int32(tr.n),
    )
end

function with_batch_params(
        H::DeviceMonodromyHomotopy{T}, start_ps, target_ps,
    ) where {T <: AbstractFloat}
    return DeviceMonodromyHomotopy(
        H.target_jac,
        H.target_eval,
        start_ps,
        target_ps,
        H.target_rows,
        H.homotopy_rows,
        H.n,
    )
end

struct DeviceMonodromyLoop{T <: AbstractFloat, SLPJ, SLPE, MC, LR1, LR2} <:
    AbstractDeviceHomotopy{T}
    target_jac::SLPJ
    target_eval::SLPE
    p0s::MC
    p1s::MC
    p2s::MC
    target_rows::LR1
    homotopy_rows::LR2
    n::Int32
end

function DeviceMonodromyLoop(
        target_jac::DeviceSLP{T}, target_eval, p0s, p1s, p2s,
        target_rows, homotopy_rows, n::Int32,
    ) where {T <: AbstractFloat}
    return DeviceMonodromyLoop{
        T, typeof(target_jac), typeof(target_eval), typeof(p0s),
        typeof(target_rows), typeof(homotopy_rows),
    }(target_jac, target_eval, p0s, p1s, p2s, target_rows, homotopy_rows, n)
end

Adapt.@adapt_structure DeviceMonodromyLoop

function with_loop_params(
        H::DeviceMonodromyHomotopy{T}, p0s, p1s, p2s,
    ) where {T <: AbstractFloat}
    return DeviceMonodromyLoop(
        H.target_jac,
        H.target_eval,
        p0s,
        p1s,
        p2s,
        H.target_rows,
        H.homotopy_rows,
        H.n,
    )
end

struct DeviceTrackerParams{T <: AbstractFloat}
    a::T
    h_a::T
    sqrt_1m2ha::T
    h_a_step::T
    β_a::T
    β_ω::T
    β_τ::T
    strict_β_τ::T
    max_step_size::T
    max_initial_step_size::T
    min_step_size::T
    endgame_start::T
    max_residual::T
    singular_cond::T
    singular_accuracy::T
    max_steps::Int32
    extended_precision::Bool
end

function make_device_params(
        ::Type{T}, topts::HCN.TrackerOptions, eopts::HCN.EndgameOptions,
    )::DeviceTrackerParams{T} where {T <: AbstractFloat}
    h_a = HCN.newton_convergence_h(topts.a)
    h_a_step = sqrt(1 + 2 * HCN.newton_convergence_h(topts.β_a * topts.a)) - 1
    min_dt_floor = T === Float64 ? T(1.0e-7) : T(1.0e-4)
    min_dt = max(T(topts.min_step_size), min_dt_floor)
    max_dt = isfinite(topts.max_step_size) ? T(topts.max_step_size) : T(0.5)
    max_init_dt = isfinite(topts.max_initial_step_size) ?
        min(T(topts.max_initial_step_size), max_dt) : min(T(0.05), max_dt)
    return DeviceTrackerParams{T}(
        T(topts.a), T(h_a), T(sqrt(1 - 2 * h_a)), T(h_a_step),
        T(topts.β_a), T(topts.β_ω), T(topts.β_τ), T(topts.strict_β_τ),
        max_dt,
        max_init_dt,
        min_dt,
        T(eopts.endgame_start),
        T(eopts.max_residual),
        T(eopts.singular_cond),
        T(eopts.singular_accuracy),
        Int32(min(topts.max_steps, typemax(Int32))),
        topts.extended_precision,
    )
end

struct PathBatchBuffers{M2C, M3C, M2R, M2I, V1R, V1I}
    x::M2C
    x_prev::M2C
    dx::M2C
    dx_prev::M2C
    x_hat::M2C
    r::M2C
    ht::M2C
    Δx::M2C
    u_work::M2C
    w::M2R
    row_scale::M2R
    J::M3C
    J_work::M3C
    ipiv::M2I
    tape::M2C
    tape_res::M2C
    tape_d::M2C
    t::V1R
    t_prev::V1R
    dt::V1R
    ω::V1R
    μ::V1R
    residual::V1R
    cond_est::V1R
    val_prev::V1R
    val_x0::V1R
    acc::V1I
    rej::V1I
    consec_rej::V1I
    has_prev::V1I
    val_coord::V1I
    val_streak::V1I
    winding::V1I
    status::V1I
end

Adapt.@adapt_structure PathBatchBuffers

function allocate_batch_buffers(
        backend::Backend, ::Type{T}, N::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_res_len::Int, need_work::Bool, need_dual::Bool,
    ) where {T <: AbstractFloat}
    mw = need_work ? m_work : 1
    nw = need_work ? m_work : 1
    tr_len = need_dual ? max(tape_res_len, 1) : 1
    return PathBatchBuffers(
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, n),
        allocate(backend, Complex{T}, N, mw),
        allocate(backend, T, N, n),
        allocate(backend, T, N, n),
        allocate(backend, Complex{T}, N, n, n),
        allocate(backend, Complex{T}, N, mw, nw),
        allocate(backend, Int32, N, n),
        allocate(backend, Complex{T}, N, max(tape_jac_len, 1)),
        allocate(backend, Complex{T}, N, tr_len),
        allocate(backend, Complex{T}, N, tr_len),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, T, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
    )
end

struct PolishBuffers{M2C, M3C, M2R, M2I, V1R, V1I}
    x::M2C
    r::M2C
    ht::M2C
    Δx::M2C
    u_work::M2C
    w::M2R
    row_scale::M2R
    J::M3C
    J_work::M3C
    ipiv::M2I
    tape::M2C
    accuracy::V1R
    residual::V1R
    cond_est::V1R
    status::V1I
end

Adapt.@adapt_structure PolishBuffers

function allocate_polish_buffers(
        backend::Backend, N::Int, n::Int, m_work::Int, tape_jac_len::Int, need_work::Bool,
    )
    mw = need_work ? m_work : 1
    nw = need_work ? m_work : 1
    return PolishBuffers(
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, mw),
        allocate(backend, Float64, N, n),
        allocate(backend, Float64, N, n),
        allocate(backend, ComplexF64, N, n, n),
        allocate(backend, ComplexF64, N, mw, nw),
        allocate(backend, Int32, N, n),
        allocate(backend, ComplexF64, N, max(tape_jac_len, 1)),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Int32, N),
    )
end

struct PathOutcome{T <: AbstractFloat}
    t::T
    ω::T
    μ::T
    residual::T
    cond_est::T
    acc::Int32
    rej::Int32
    status::Int32
    winding::Int32
end

mutable struct ReusableBatchWorkspace{T <: AbstractFloat, BUF, VI, VO}
    cap::Int
    buf::BUF
    item_ids_dev::VI
    active_dev::VI
    outcomes_dev::VO
    starts_host::Matrix{Complex{T}}
    x_host::Matrix{Complex{T}}
    outcomes_host::Vector{PathOutcome{T}}
    item_ids_host::Vector{Int32}
    st_host::Vector{Int32}
    active_host::Vector{Int32}
end

function wrap_reusable_workspace(backend::Backend, ::Type{T}, buf, cap::Int, n::Int) where {T <: AbstractFloat}
    item_ids_dev = allocate(backend, Int32, cap)
    active_dev = allocate(backend, Int32, cap)
    outcomes_dev = allocate(backend, PathOutcome{T}, cap)
    return ReusableBatchWorkspace{T, typeof(buf), typeof(item_ids_dev), typeof(outcomes_dev)}(
        cap,
        buf,
        item_ids_dev,
        active_dev,
        outcomes_dev,
        Matrix{Complex{T}}(undef, cap, n),
        Matrix{Complex{T}}(undef, cap, n),
        Vector{PathOutcome{T}}(undef, cap),
        Vector{Int32}(undef, cap),
        Vector{Int32}(undef, cap),
        Vector{Int32}(undef, cap),
    )
end

function allocate_reusable_workspace(
        backend::Backend, ::Type{T}, cap::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_res_len::Int, need_work::Bool, need_dual::Bool,
    ) where {T <: AbstractFloat}
    buf = allocate_batch_buffers(
        backend, T, cap, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    return wrap_reusable_workspace(backend, T, buf, cap, n)
end

function allocate_mixed_workspace(
        backend::Backend, cap::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_res_len::Int, need_work::Bool, need_dual::Bool,
    )
    buf = allocate_mixed_batch_buffers(
        backend, cap, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    return wrap_reusable_workspace(backend, Float64, buf, cap, n)
end

function ensure_workspace_capacity!(
        ws::ReusableBatchWorkspace{T},
        backend::Backend,
        N::Int,
        n::Int,
        m_work::Int,
        tape_jac_len::Int,
        tape_res_len::Int,
        need_work::Bool,
        need_dual::Bool,
    )::Nothing where {T <: AbstractFloat}
    N <= ws.cap && return nothing
    new_cap = max(N, 2 * ws.cap)
    ws.buf = allocate_batch_buffers(
        backend, T, new_cap, n, m_work, tape_jac_len, tape_res_len, need_work, need_dual,
    )
    ws.item_ids_dev = allocate(backend, Int32, new_cap)
    ws.active_dev = allocate(backend, Int32, new_cap)
    ws.outcomes_dev = allocate(backend, PathOutcome{T}, new_cap)
    ws.starts_host = Matrix{Complex{T}}(undef, new_cap, n)
    ws.x_host = Matrix{Complex{T}}(undef, new_cap, n)
    ws.outcomes_host = Vector{PathOutcome{T}}(undef, new_cap)
    ws.item_ids_host = Vector{Int32}(undef, new_cap)
    ws.st_host = Vector{Int32}(undef, new_cap)
    ws.active_host = Vector{Int32}(undef, new_cap)
    ws.cap = new_cap
    return nothing
end

# Mixed-precision buffers: FP64 path state / residual / tangent paired with FP32 Jacobian / LU.
struct MixedBatchBuffers{M2C64, M2R64, V1R64, M2C32, M3C32, M2R32, M2I, V1I}
    x::M2C64
    x_prev::M2C64
    dx::M2C64
    dx_prev::M2C64
    x_hat::M2C64
    r::M2C64
    ht::M2C64
    Δx::M2C64
    u_work::M2C64
    w::M2R64
    tape_res::M2C64
    tape_d::M2C64
    x32::M2C32
    r32::M2C32
    ht32::M2C32
    Δx32::M2C32
    u_work32::M2C32
    row_scale32::M2R32
    J32::M3C32
    J_work32::M3C32
    ipiv::M2I
    tape32::M2C32
    t::V1R64
    t_prev::V1R64
    dt::V1R64
    ω::V1R64
    μ::V1R64
    residual::V1R64
    cond_est::V1R64
    acc::V1I
    rej::V1I
    consec_rej::V1I
    has_prev::V1I
    status::V1I
    val_prev::V1R64
    val_x0::V1R64
    val_coord::V1I
    val_streak::V1I
end

Adapt.@adapt_structure MixedBatchBuffers

function allocate_mixed_batch_buffers(
        backend::Backend, N::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_res_len::Int, need_work::Bool, need_dual::Bool,
    )
    mw = need_work ? m_work : 1
    nw = need_work ? m_work : 1
    tr_len = need_work ? max(tape_res_len, tape_jac_len, 1) : max(tape_res_len, 1)
    td_len = need_dual ? tr_len : 1
    return MixedBatchBuffers(
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, mw),
        allocate(backend, Float64, N, n),
        allocate(backend, ComplexF64, N, tr_len),
        allocate(backend, ComplexF64, N, td_len),
        allocate(backend, ComplexF32, N, n),
        allocate(backend, ComplexF32, N, n),
        allocate(backend, ComplexF32, N, n),
        allocate(backend, ComplexF32, N, n),
        allocate(backend, ComplexF32, N, mw),
        allocate(backend, Float32, N, n),
        allocate(backend, ComplexF32, N, n, n),
        allocate(backend, ComplexF32, N, mw, nw),
        allocate(backend, Int32, N, n),
        allocate(backend, ComplexF32, N, max(tape_jac_len, 1)),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
    )
end

struct ExtendedPolishBuffers{M2CE, M2CL, M3CL, M2RL, M2I, V1RL, V1I}
    x_ext::M2CE
    r_ext::M2CE
    u_work_ext::M2CE
    tape_ext::M2CE
    x_lo::M2CL
    r_lo::M2CL
    ht_lo::M2CL
    Δx_lo::M2CL
    u_work_lo::M2CL
    w_lo::M2RL
    row_scale_lo::M2RL
    J_lo::M3CL
    J_work_lo::M3CL
    ipiv::M2I
    tape_lo::M2CL
    accuracy::V1RL
    residual::V1RL
    cond_est::V1RL
    status::V1I
end

Adapt.@adapt_structure ExtendedPolishBuffers

function allocate_extended_polish_buffers(
        backend::Backend, ::Type{TE}, ::Type{TL}, N::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_eval_len::Int, need_work::Bool,
    ) where {TE <: AbstractFloat, TL <: AbstractFloat}
    mw = need_work ? m_work : 1
    nw = need_work ? m_work : 1
    return ExtendedPolishBuffers(
        allocate(backend, Complex{TE}, N, n),
        allocate(backend, Complex{TE}, N, n),
        allocate(backend, Complex{TE}, N, mw),
        allocate(backend, Complex{TE}, N, max(tape_eval_len, 1)),
        allocate(backend, Complex{TL}, N, n),
        allocate(backend, Complex{TL}, N, n),
        allocate(backend, Complex{TL}, N, n),
        allocate(backend, Complex{TL}, N, n),
        allocate(backend, Complex{TL}, N, mw),
        allocate(backend, TL, N, n),
        allocate(backend, TL, N, n),
        allocate(backend, Complex{TL}, N, n, n),
        allocate(backend, Complex{TL}, N, mw, nw),
        allocate(backend, Int32, N, n),
        allocate(backend, Complex{TL}, N, max(tape_jac_len, 1)),
        allocate(backend, TL, N),
        allocate(backend, TL, N),
        allocate(backend, TL, N),
        allocate(backend, Int32, N),
    )
end

# Compacted on-device Cauchy endgame + LVZ corank-1 deflation workspace.
const MAX_LVZ_VARS = 24

struct EndgameBuffers{M2C, M3C, M2R, M2I, V1R, V1I}
    x::M2C
    x_start::M2C
    x_hat::M2C
    x_mean::M2C
    x_est1::M2C
    dx::M2C
    r::M2C
    ht::M2C
    Δx::M2C
    u_work::M2C
    w::M2R
    row_scale::M2R
    J::M3C
    J_work::M3C
    ipiv::M2I
    tape::M2C
    tape_d::M2C
    tape_res::M2C
    v_null::M2C
    c_norm::M2C
    H_v::M3C
    H_work::M3C
    dg::M3C
    g_rhs::M2C
    dz::M2C
    t_start::V1R
    accuracy::V1R
    residual::V1R
    cond_est::V1R
    winding::V1I
    status::V1I
end

Adapt.@adapt_structure EndgameBuffers

function allocate_endgame_buffers(
        backend::Backend, N::Int, n::Int, m_work::Int,
        tape_jac_len::Int, tape_res_len::Int, need_work::Bool,
    )
    mw = need_work ? m_work : 1
    nw = need_work ? m_work : 1
    tlen = max(tape_jac_len, tape_res_len, 1)
    can_lvz = n <= MAX_LVZ_VARS
    n_qr = can_lvz ? 2 * n : 1
    m_qr = can_lvz ? 2 * n + 1 : 1
    return EndgameBuffers(
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, n),
        allocate(backend, ComplexF64, N, mw),
        allocate(backend, Float64, N, n),
        allocate(backend, Float64, N, n),
        allocate(backend, ComplexF64, N, n, n),
        allocate(backend, ComplexF64, N, mw, nw),
        allocate(backend, Int32, N, n),
        allocate(backend, ComplexF64, N, tlen),
        allocate(backend, ComplexF64, N, tlen),
        allocate(backend, ComplexF64, N, tlen),
        allocate(backend, ComplexF64, N, can_lvz ? n : 1),
        allocate(backend, ComplexF64, N, can_lvz ? n : 1),
        allocate(backend, ComplexF64, N, can_lvz ? n : 1, can_lvz ? n : 1),
        allocate(backend, ComplexF64, N, can_lvz ? mw : 1, can_lvz ? nw : 1),
        allocate(backend, ComplexF64, N, m_qr, n_qr),
        allocate(backend, ComplexF64, N, m_qr),
        allocate(backend, ComplexF64, N, n_qr),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Float64, N),
        allocate(backend, Int32, N),
        allocate(backend, Int32, N),
    )
end
