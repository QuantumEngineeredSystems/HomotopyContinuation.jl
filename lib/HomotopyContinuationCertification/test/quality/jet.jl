using Test
using JET: JET
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuationCore: HomotopyContinuationCore
using MonodromyHomotopy: MonodromyHomotopy
using StraightLinePrograms: StraightLinePrograms
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "quality", "exemptions.jl"))

const TARGETS = (
    Cert,
    Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
    Base.get_extension(Cert, :MonodromyHomotopyExt),
    Base.get_extension(Cert, :KernelAbstractionsExt),
)

include(joinpath(@__DIR__, "exemptions.jl"))

const ALL_CERT_WORKLOADS = (
    CertificationWorkloads.workloads()...,
    :certify_gpu,
    :certify_gpu_extended,
)

function run_cert_workload(v::Val{N}) where {N}
    if N === :certify_gpu || N === :certify_gpu_extended
        F, result = CertificationWorkloads.circle_and_line()
        exec = HomotopyContinuationCore.GPUExecutor(
            KernelAbstractions.CPU();
            fallback = HomotopyContinuationCore.SerialExecutor(),
            min_gpu_paths = 1,
            workgroup_size = 64,
        )
        alg = N === :certify_gpu_extended ?
            Cert.Certification(; extended_certificate = true) : Cert.Certification()
        return Cert.certify(F, result, alg; executor = exec, show_progress = false)
    end
    return CertificationWorkloads.run(v)
end

foreach(name -> run_cert_workload(Val(name)), ALL_CERT_WORKLOADS)
const SPECIALIZATIONS = compiled_specializations(TARGETS)

@static if isempty(VERSION.prerelease)
    @testset "JET report_package" begin
        reports = JET.get_reports(JET.report_package(Cert; target_modules = TARGETS))
        test_no_reports(filter(!moshi_binding, reports))
    end

    test_jet_workloads(
        run_cert_workload, ALL_CERT_WORKLOADS, SPECIALIZATIONS;
        targets = TARGETS, exemptions = CERTIFICATION_EXEMPTIONS,
        inherited_owners = (HomotopyContinuationCore, MonodromyHomotopy, StraightLinePrograms), inherited = EXEMPTIONS,
    )
end
