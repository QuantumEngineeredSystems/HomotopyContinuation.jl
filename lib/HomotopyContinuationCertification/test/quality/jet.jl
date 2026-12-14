using Test
using JET: JET
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "quality", "exemptions.jl"))

const TARGETS = (Cert, Base.get_extension(Cert, :NumericalAlgebraicGeometryExt))

# Certification call sites allowed to dispatch at runtime, as in
# `test/quality/exemptions.jl`, whose package entries cover the calls into
# HomotopyContinuation.
const TASKS = "OhMyThreads `@tasks` checks its captures and builds its chunking keywords through runtime dispatch (JuliaFolds2/OhMyThreads.jl#179)"
const INTERVAL_TREES = "IntervalTrees' B-tree nodes hold abstractly typed fields"

const CERTIFICATION_EXEMPTIONS = Dict(
    (:certify_all!, "lib/HomotopyContinuationCertification/src/certification.jl", "OhMyThreads.Implementation.tforeach") => TASKS,
    (:add_all!, "lib/HomotopyContinuationCertification/src/certification.jl", "OhMyThreads.Implementation.tforeach") => TASKS,
    (:draw_progress!, "lib/HomotopyContinuationCertification/src/iterator_certification.jl", "ProgressMeter.update!") => PROGRESS,
    (:finish_progress!, "lib/HomotopyContinuationCertification/src/iterator_certification.jl", "ProgressMeter.finish!") => PROGRESS,
    (:add_certificate!, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.iterate") => INTERVAL_TREES,
    (:add_certificate!, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.setindex!") => INTERVAL_TREES,
    (:guaranteed_duplicate_certificate, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.iterate") => INTERVAL_TREES,
    (:show, "lib/HomotopyContinuationCertification/src/certification.jl", "Arblib.string") => "Arblib formats a ball through a keyword `string`",
)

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
        inherited_owners = (HomotopyContinuation, StraightLinePrograms), inherited = EXEMPTIONS,
    )
end
