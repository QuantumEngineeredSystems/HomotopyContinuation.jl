using Test
using JET: JET
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using StraightLinePrograms: StraightLinePrograms
using SagbiHomotopy: SagbiHomotopy as SH
using StrictMode: StrictMode
using StrictModeTest

include(joinpath(@__DIR__, "..", "..", "..", "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "strict_mode_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "quality", "exemptions.jl"))
include(joinpath(@__DIR__, "..", "exemptions.jl"))

test_strict_mode_workloads(
    SagbiWorkloads.run, SagbiWorkloads.workloads(),
    (SH,), SAGBI_EXEMPTIONS;
    label = "StrictMode sagbi",
    inherited_owners = (HomotopyContinuationCore, PolyhedralHomotopy, StraightLinePrograms),
    inherited = EXEMPTIONS,
)
