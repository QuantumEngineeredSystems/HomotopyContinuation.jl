using Test
using JET: JET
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
)

include(joinpath(@__DIR__, "exemptions.jl"))

foreach(name -> CertificationWorkloads.run(Val(name)), CertificationWorkloads.workloads())
const SPECIALIZATIONS = compiled_specializations(TARGETS)

@static if isempty(VERSION.prerelease)
    @testset "JET report_package" begin
        reports = JET.get_reports(JET.report_package(Cert; target_modules = TARGETS))
        test_no_reports(filter(!moshi_binding, reports))
    end

    test_jet_workloads(
        CertificationWorkloads.run, CertificationWorkloads.workloads(), SPECIALIZATIONS;
        targets = TARGETS, exemptions = CERTIFICATION_EXEMPTIONS,
        inherited_owners = (HomotopyContinuationCore, MonodromyHomotopy, StraightLinePrograms), inherited = EXEMPTIONS,
    )
end
