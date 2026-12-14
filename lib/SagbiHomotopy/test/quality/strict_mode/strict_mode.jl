using Test
using JET: JET
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using SagbiHomotopy: SagbiHomotopy as SH
using StrictMode: StrictMode
using StrictModeTest

include(joinpath(@__DIR__, "..", "..", "..", "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "strict_mode_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "quality", "exemptions.jl"))
include(joinpath(@__DIR__, "..", "exemptions.jl"))

const TARGETS = (SH,)
const INHERITED_OWNERS = (HomotopyContinuation, StraightLinePrograms)

for workload in SagbiWorkloads.workloads()
    @info "StrictMode sagbi workload" workload
    SagbiWorkloads.run(Val(workload))
end

const SPECIALIZATIONS = compiled_specializations(TARGETS)

@testset "every compiled sagbi specialization is typestable" begin
    @info "typestable checks $(length(SPECIALIZATIONS)) specialization(s)"
    @test !isempty(SPECIALIZATIONS)
    failures = mapreduce(
        mi -> typestable_failures(
            mi, TARGETS, SAGBI_EXEMPTIONS;
            inherited_owners = INHERITED_OWNERS, inherited = EXEMPTIONS,
        ),
        vcat,
        SPECIALIZATIONS,
    )
    isempty(failures) ||
        @info join(("$(f.func)$(f.signature) at $(f.file):$(f.line): $(f.reason)" for f in failures), "\n")
    @test isempty(failures)
end
