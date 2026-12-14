using Test
using JET: JET
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using StraightLinePrograms: StraightLinePrograms
using SagbiHomotopy: SagbiHomotopy as SH

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "quality", "exemptions.jl"))
include("exemptions.jl")

const TARGETS = (SH,)

foreach(name -> SagbiWorkloads.run(Val(name)), SagbiWorkloads.workloads())
const SPECIALIZATIONS = compiled_specializations(TARGETS)

@static if isempty(VERSION.prerelease)
    @testset "JET report_package" begin
        reports = JET.get_reports(JET.report_package(SH; target_modules = TARGETS))
        test_no_reports(filter(!moshi_binding, reports))
    end

    test_jet_workloads(
        SagbiWorkloads.run, SagbiWorkloads.workloads(), SPECIALIZATIONS;
        targets = TARGETS, exemptions = SAGBI_EXEMPTIONS,
        inherited_owners = (HomotopyContinuationCore, PolyhedralHomotopy, StraightLinePrograms), inherited = EXEMPTIONS,
    )
end
