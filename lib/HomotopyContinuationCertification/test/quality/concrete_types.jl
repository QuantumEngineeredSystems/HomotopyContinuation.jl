using Test
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using MonodromyHomotopy: MonodromyHomotopy
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "concrete_types_analysis.jl"))

const CHECKED_MODULES = (
    Cert,
    Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
    Base.get_extension(Cert, :MonodromyHomotopyExt),
)

test_concrete_types(CHECKED_MODULES, CertificationWorkloads.run, CertificationWorkloads.workloads())
