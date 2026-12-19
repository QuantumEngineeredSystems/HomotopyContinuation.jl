module CertificationGPUWorkloads

# GPU certification workloads on `KernelAbstractions.CPU()`, kept separate from
# `workloads.jl` so the other workloads do not load `Adapt` or `KernelAbstractions`.

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: System, TotalDegree, SerialExecutor, GPUExecutor,
    solve, solutions
using HomotopyContinuationCertification: Certification, certify,
    DistinctCertifiedSolutions, add_solutions!

const SEED = UInt32(0x1234)

const WORKLOADS = (:certify_gpu, :certify_gpu_extended, :distinct_certified_gpu)

workloads() = WORKLOADS

function circle_and_line()
    @polyvar x y
    F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
    return F, solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

gpu_executor() = GPUExecutor(
    KernelAbstractions.CPU(); fallback = SerialExecutor(), min_gpu_paths = 1, workgroup_size = 64,
)

function run(::Val{:certify_gpu})
    F, result = circle_and_line()
    return certify(F, result; executor = gpu_executor(), show_progress = false)
end

function run(::Val{:certify_gpu_extended})
    F, result = circle_and_line()
    alg = Certification(; extended_certificate = true)
    return certify(F, result, alg; executor = gpu_executor(), show_progress = false)
end

function run(::Val{:distinct_certified_gpu})
    F, result = circle_and_line()
    S = solutions(result)
    return add_solutions!(
        DistinctCertifiedSolutions(F), [S; S]; executor = gpu_executor(), show_progress = false,
    )
end

end
