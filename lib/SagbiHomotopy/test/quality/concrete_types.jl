using Test
using SagbiHomotopy: SagbiHomotopy as SH
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "concrete_types_analysis.jl"))

test_concrete_types((SH,), SagbiWorkloads.run, SagbiWorkloads.workloads())
