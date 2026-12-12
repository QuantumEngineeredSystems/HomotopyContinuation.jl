using Test
using JET: JET
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "quality", "exemptions.jl"))

const TARGETS = (NAG,)

# Call sites of this package allowed to dispatch at runtime, as in
# `test/quality/exemptions.jl`, whose entries cover the calls into
# HomotopyContinuation.
const GEOMETRY_EXEMPTIONS = Dict{Tuple{Symbol, String, String}, String}()

foreach(name -> GeometryWorkloads.run(Val(name)), GeometryWorkloads.workloads())
const SPECIALIZATIONS = compiled_specializations(TARGETS)

@static if isempty(VERSION.prerelease)
    @testset "JET report_package" begin
        reports = JET.get_reports(JET.report_package(NAG; target_modules = TARGETS))
        test_no_reports(filter(!moshi_binding, reports))
    end

    test_jet_workloads(
        GeometryWorkloads.run, GeometryWorkloads.workloads(), SPECIALIZATIONS;
        targets = TARGETS, exemptions = GEOMETRY_EXEMPTIONS,
        inherited_owners = (HomotopyContinuation, StraightLinePrograms), inherited = EXEMPTIONS,
    )
end
