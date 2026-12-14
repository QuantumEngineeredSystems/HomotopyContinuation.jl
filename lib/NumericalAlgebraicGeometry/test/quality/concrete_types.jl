using Test
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "concrete_types_analysis.jl"))

test_concrete_types((NAG,), GeometryWorkloads.run, GeometryWorkloads.workloads())
