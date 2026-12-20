module KernelAbstractionsExt

using Adapt: Adapt, adapt
using KernelAbstractions: KernelAbstractions as KA, Backend, @kernel, @index
using HomotopyContinuationCore:
    GPUExecutor, System, WorkerPool, PathWork, map_paths,
    gpu_backend, fallback_executor, min_gpu_paths, batch_size, workgroup_size,
    next_progress!
import HomotopyContinuationCore: path_worker
using StraightLinePrograms: compile_device_program, execute_runs_alg_soa!
using HomotopyContinuationCertification:
    HomotopyContinuationCertification as HCC,
    ExtendedSolutionCertificate, Certification, CertificationCache

const MAX_CERT_GPU_VARS = 64

struct CertDeviceSLP{VA, VRUN, VC, VR, VJ}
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
    n::Int32
    np::Int32
    all_u_assigned::Bool
    all_U_assigned::Bool
end

function Adapt.adapt_structure(to, s::CertDeviceSLP)
    args = adapt(to, s.args)
    runs = adapt(to, s.runs)
    consts = adapt(to, s.constants)
    u_rows = adapt(to, s.u_rows)
    u_slots = adapt(to, s.u_slots)
    U_assg = adapt(to, s.U_assignments)
    return CertDeviceSLP{
        typeof(args), typeof(runs), typeof(consts), typeof(u_rows), typeof(U_assg),
    }(
        args, runs, consts, u_rows, u_slots, U_assg,
        s.param_offset, s.var_offset, s.n_runs, s.n_u, s.n_U,
        s.tape_len, s.n, s.np, s.all_u_assigned, s.all_U_assigned,
    )
end

function build_cert_slp(seq, prog, constants::Vector{C}, n::Int, np::Int) where {C}
    return CertDeviceSLP{
        typeof(prog.args), typeof(prog.runs), typeof(constants),
        typeof(prog.u_rows), typeof(prog.U_assignments),
    }(
        prog.args,
        prog.runs,
        constants,
        prog.u_rows,
        prog.u_slots,
        prog.U_assignments,
        prog.param_offset,
        prog.var_offset,
        Int32(length(prog.runs)),
        Int32(length(prog.u_rows)),
        Int32(length(prog.U_assignments)),
        prog.scratch_len,
        Int32(n),
        Int32(np),
        seq.all_u_assigned,
        seq.all_U_assigned,
    )
end

@inline function evaluate_cert_tape!(tape, x, params, p::Int32, slp::CertDeviceSLP)::Nothing
    poff = slp.param_offset
    voff = slp.var_offset
    @inbounds begin
        for i in Int32(1):slp.np
            tape[p, poff + i] = params[i]
        end
        for i in Int32(1):slp.n
            tape[p, voff + i] = x[i]
        end
    end
    execute_runs_alg_soa!(tape, slp.constants, p, slp.args, slp.runs, slp.n_runs)
    return nothing
end

@inline function extract_cert_u!(u, tape, p::Int32, slp::CertDeviceSLP)::Nothing
    @inbounds begin
        slp.all_u_assigned || fill!(u, zero(eltype(u)))
        for idx in Int32(1):slp.n_u
            s = slp.u_slots[idx]
            u[slp.u_rows[idx]] = s < Int32(0) ? slp.constants[-s] : tape[p, s]
        end
    end
    return nothing
end

@inline function extract_cert_J!(J, tape, p::Int32, slp::CertDeviceSLP)::Nothing
    @inbounds begin
        slp.all_U_assigned || fill!(J, zero(eltype(J)))
        for idx in Int32(1):slp.n_U
            a = slp.U_assignments[idx]
            s = a.slot
            J[a.row, a.col] = s < Int32(0) ? slp.constants[-s] : tape[p, s]
        end
    end
    return nothing
end

@kernel function gpu_certify_krawczyk_kernel!(
        x_buf,
        C_buf,
        x0_buf,
        x1_buf,
        flags,
        tape_c64,
        tape_ic,
        u_c64,
        J_c64,
        ipiv_buf,
        r0_ic,
        dx0_ic,
        δx_ic,
        J_ic,
        M_ic,
        jac_c64::SLPJ64,
        eval_ic::SLPEIC,
        jac_ic::SLPJIC,
        params_c64,
        params_ic,
        refine::Bool,
        is_real_system::Bool,
    ) where {SLPJ64, SLPEIC, SLPJIC}
    p = Int32(@index(Global, Linear))

    @inbounds begin
        flags[p] = UInt8(0)
        x̃ = view(x_buf, p, :)
        C = view(C_buf, p, :, :)
        u = view(u_c64, p, :)
        J = view(J_c64, p, :, :)
        ipiv = view(ipiv_buf, p, :)

        if refine
            for _ in 1:8
                evaluate_cert_tape!(tape_c64, x̃, params_c64, p, jac_c64)
                extract_cert_u!(u, tape_c64, p, jac_c64)
                extract_cert_J!(J, tape_c64, p, jac_c64)
                HCC.lu_factor!(J, ipiv) || break
                HCC.lu_solve!(u, J, ipiv) || break
                norm_dx = 0.0
                norm_x = 0.0
                ok = true
                for i in eachindex(x̃, u)
                    xnew = x̃[i] - u[i]
                    if !isfinite(xnew)
                        ok = false
                        break
                    end
                    norm_dx = max(norm_dx, HCC.complex_inf_mag(u[i]))
                    norm_x = max(norm_x, HCC.complex_inf_mag(xnew))
                end
                ok || break
                for i in eachindex(x̃, u)
                    x̃[i] -= u[i]
                end
                norm_dx <= 8 * eps() * max(1.0, norm_x) && break
            end
        end

        evaluate_cert_tape!(tape_c64, x̃, params_c64, p, jac_c64)
        extract_cert_J!(J, tape_c64, p, jac_c64)
        (HCC.lu_factor!(J, ipiv) && HCC.lu_inverse!(C, J, ipiv)) || return

        enclose_residual! = (r₀, x) -> begin
            evaluate_cert_tape!(tape_ic, x, params_ic, p, eval_ic)
            extract_cert_u!(r₀, tape_ic, p, eval_ic)
        end
        enclose_jacobian! = (J_x₀, x₀) -> begin
            evaluate_cert_tape!(tape_ic, x₀, params_ic, p, jac_ic)
            extract_cert_J!(J_x₀, tape_ic, p, jac_ic)
        end
        x₁ = view(x1_buf, p, :)
        certified, is_real = HCC.krawczyk_test!(
            enclose_residual!, enclose_jacobian!, HCC.sqr_mul!,
            x₁, view(x0_buf, p, :), view(dx0_ic, p, :), view(r0_ic, p, :), view(δx_ic, p, :),
            view(J_ic, p, :, :), view(M_ic, p, :, :), x̃, C,
        )
        if certified
            is_complex_sol = any(xi -> !(0.0 in imag(xi)), x₁)
            is_real = is_real && is_real_system && !is_complex_sol
            flags[p] =
                UInt8(1) |
                (is_real ? UInt8(2) : UInt8(0)) |
                (is_complex_sol ? UInt8(4) : UInt8(0))
        end
    end
end

struct CertifySubsetWork{CertT <: HCC.AbstractSolutionCertificate} <: PathWork{CertT}
    system::System
    candidates::Vector{Vector{ComplexF64}}
    idxs::Vector{Int}
    params::HCC.CertificationParameters
    is_real_system::Bool
    max_precision::Int
    refine::Bool
end

path_worker(w::CertifySubsetWork)::CertificationCache = CertificationCache(w.system)

function (w::CertifySubsetWork{CertT})(cache::CertificationCache, k::Int)::CertT where {CertT}
    idx = w.idxs[k]
    return HCC.certify_solution(
        w.system, w.candidates[idx], w.params, cache, idx, w.is_real_system, CertT,
        w.max_precision, w.refine, 53,
    )
end

function launch_cert_kernel!(kernel, args...; ndrange::Int, workgroupsize::Int)::Nothing
    kernel(args...; ndrange = ndrange, workgroupsize = workgroupsize)
    return nothing
end

function run_cert_gpu_batches!(
        certs::Vector{CertT},
        F::System,
        candidates::Vector{Vector{ComplexF64}},
        p::HCC.CertificationParameters,
        cache::CertificationCache,
        alg::Certification{CertT},
        exec::GPUExecutor,
        progress::Progress,
        jac_c64_h::SLPJ64,
        eval_ic_h::SLPEIC,
        jac_ic_h::SLPJIC,
    )::Nothing where {CertT <: HCC.AbstractSolutionCertificate, Progress, SLPJ64, SLPEIC, SLPJIC}
    N = length(candidates)
    n = Int(jac_c64_h.n)
    backend = gpu_backend(exec)

    jac_c64_d = adapt(backend, jac_c64_h)
    eval_ic_d = adapt(backend, eval_ic_h)
    jac_ic_d = adapt(backend, jac_ic_h)
    params_c64_d = adapt(backend, HCC.complexF64_params(p))
    params_ic_d = adapt(backend, HCC.complexF64_interval_params(p))

    tape_c64_len = max(Int(jac_c64_h.tape_len), 1)
    tape_ic_len = max(Int(eval_ic_h.tape_len), Int(jac_ic_h.tape_len), 1)
    bytes_per_lane = 16 * tape_c64_len + 32 * tape_ic_len + 96 * n * n + 200 * n + 1
    bsize = clamp(min(batch_size(exec), max(1, 128_000_000 ÷ max(bytes_per_lane, 1))), 1, N)

    x_d = KA.allocate(backend, ComplexF64, (bsize, n))
    C_d = KA.allocate(backend, ComplexF64, (bsize, n, n))
    x0_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n))
    x1_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n))
    flags_d = KA.allocate(backend, UInt8, bsize)
    tape_c64_d = KA.allocate(backend, ComplexF64, (bsize, tape_c64_len))
    tape_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, tape_ic_len))
    u_c64_d = KA.allocate(backend, ComplexF64, (bsize, n))
    J_c64_d = KA.allocate(backend, ComplexF64, (bsize, n, n))
    ipiv_d = KA.allocate(backend, Int, (bsize, n))
    r0_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n))
    dx0_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n))
    δx_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n))
    J_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n, n))
    M_ic_d = KA.allocate(backend, HCC.IComplexF64, (bsize, n, n))

    x_h = zeros(ComplexF64, bsize, n)
    flags_h = Vector{UInt8}(undef, bsize)
    x0_h = Matrix{HCC.IComplexF64}(undef, bsize, n)
    x1_h = Matrix{HCC.IComplexF64}(undef, bsize, n)
    need_ext = CertT === ExtendedSolutionCertificate
    xtilde_h = need_ext ? Matrix{ComplexF64}(undef, bsize, n) : Matrix{ComplexF64}(undef, 0, 0)
    C_h = need_ext ? Array{ComplexF64, 3}(undef, bsize, n, n) : Array{ComplexF64, 3}(undef, 0, 0, 0)

    x0_tmp = Vector{HCC.IComplexF64}(undef, n)
    x1_tmp = Vector{HCC.IComplexF64}(undef, n)
    xtilde_tmp = Vector{ComplexF64}(undef, n)
    C_tmp = Matrix{ComplexF64}(undef, n, n)
    fallback_idxs = Int[]

    wg = workgroup_size(exec)
    kern = gpu_certify_krawczyk_kernel!(backend)

    first_idx = 1
    while first_idx <= N
        last_idx = min(first_idx + bsize - 1, N)
        nb = last_idx - first_idx + 1
        @inbounds for k in 1:nb
            cand = candidates[first_idx + k - 1]
            for i in 1:n
                x_h[k, i] = cand[i]
            end
        end
        copyto!(x_d, x_h)

        launch_cert_kernel!(
            kern,
            x_d, C_d, x0_d, x1_d, flags_d,
            tape_c64_d, tape_ic_d, u_c64_d, J_c64_d, ipiv_d,
            r0_ic_d, dx0_ic_d, δx_ic_d, J_ic_d, M_ic_d,
            jac_c64_d, eval_ic_d, jac_ic_d, params_c64_d, params_ic_d,
            alg.refine, p.is_real_problem;
            ndrange = nb, workgroupsize = wg,
        )
        KA.synchronize(backend)

        copyto!(flags_h, flags_d)
        copyto!(x0_h, x0_d)
        copyto!(x1_h, x1_d)
        if need_ext
            copyto!(xtilde_h, x_d)
            copyto!(C_h, C_d)
        end

        @inbounds for k in 1:nb
            idx = first_idx + k - 1
            f = flags_h[k]
            if (f & UInt8(1)) != UInt8(0)
                is_real = (f & UInt8(2)) != UInt8(0)
                is_complex_sol = (f & UInt8(4)) != UInt8(0)
                for i in 1:n
                    x0_tmp[i] = x0_h[k, i]
                    x1_tmp[i] = x1_h[k, i]
                end
                if need_ext
                    for i in 1:n
                        xtilde_tmp[i] = xtilde_h[k, i]
                    end
                    for j in 1:n, i in 1:n
                        C_tmp[i, j] = C_h[k, i, j]
                    end
                end
                certs[idx] = HCC.float64_certificate(
                    CertT, candidates[idx], is_real, is_complex_sol, idx,
                    x0_tmp, x1_tmp, xtilde_tmp, C_tmp,
                )
                next_progress!(progress)
            else
                push!(fallback_idxs, idx)
            end
        end
        first_idx = last_idx + 1
    end

    if !isempty(fallback_idxs)
        work = CertifySubsetWork{CertT}(
            F, candidates, fallback_idxs, p, p.is_real_problem, alg.max_precision, alg.refine,
        )
        pool = WorkerPool(CertificationCache[cache])
        fb_certs = map_paths(
            fallback_executor(exec), pool, work, 1:length(fallback_idxs),
        )
        @inbounds for (k, idx) in enumerate(fallback_idxs)
            certs[idx] = fb_certs[k]
            next_progress!(progress)
        end
    end
    return nothing
end

# A system with functions beyond arithmetic is certified on the host: device math
# libraries document errors of up to several ulps, beyond the two `enclose` widens by.
function HCC.certify_all!(
        certs::Vector{CertT},
        F::System,
        candidates::Vector{Vector{ComplexF64}},
        p::HCC.CertificationParameters,
        cache::CertificationCache,
        alg::Certification{CertT},
        exec::GPUExecutor{B},
        progress::Progress,
    )::Nothing where {CertT <: HCC.AbstractSolutionCertificate, B <: Backend, Progress}
    N = length(candidates)
    n = cache.m
    seq_eval = cache.seq_eval
    seq_jac = cache.seq_jac
    if N < min_gpu_paths(exec) || n < 1 || n > MAX_CERT_GPU_VARS
        return HCC.certify_all!(
            certs, F, candidates, p, cache, alg, fallback_executor(exec), progress,
        )
    end
    prog_eval = compile_device_program(seq_eval)
    prog_jac = compile_device_program(seq_jac)
    if !(prog_eval.algebraic && prog_jac.algebraic)
        return HCC.certify_all!(
            certs, F, candidates, p, cache, alg, fallback_executor(exec), progress,
        )
    end
    np = length(HCC.complexF64_params(p))
    eval_ic_consts = Vector{HCC.IComplexF64}(cache.eval_interpreter_F64.tape[seq_eval.constants_range])
    jac_ic_consts = Vector{HCC.IComplexF64}(cache.jac_interpreter_F64.tape[seq_jac.constants_range])
    jac_c64_h = build_cert_slp(seq_jac, prog_jac, copy(seq_jac.constants), n, np)
    eval_ic_h = build_cert_slp(seq_eval, prog_eval, eval_ic_consts, n, np)
    jac_ic_h = build_cert_slp(seq_jac, prog_jac, jac_ic_consts, n, np)
    return run_cert_gpu_batches!(
        certs, F, candidates, p, cache, alg, exec, progress, jac_c64_h, eval_ic_h, jac_ic_h,
    )
end

end # module KernelAbstractionsExt
