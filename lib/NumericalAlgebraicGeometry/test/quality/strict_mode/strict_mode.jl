using Test
using JET: JET
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using StraightLinePrograms: StraightLinePrograms
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using StrictMode: StrictMode
using StrictModeTest

include(joinpath(@__DIR__, "..", "..", "..", "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "strict_mode_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "quality", "exemptions.jl"))
include(joinpath(@__DIR__, "..", "exemptions.jl"))

test_strict_mode_workloads(
    GeometryWorkloads.run, GeometryWorkloads.workloads(),
    (NAG,), GEOMETRY_EXEMPTIONS;
    label = "StrictMode geometry",
    inherited_owners = (
        HomotopyContinuationCore, PolyhedralHomotopy, MonodromyHomotopy, StraightLinePrograms,
    ),
    inherited = EXEMPTIONS,
)
