using Test
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using MonodromyHomotopy: MonodromyHomotopy
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))
include(joinpath(dirname(dirname(@__DIR__)), "gpu_workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "concrete_types_analysis.jl"))

const CHECKED_MODULES = (
    Cert,
    Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
    Base.get_extension(Cert, :MonodromyHomotopyExt),
    Base.get_extension(Cert, :KernelAbstractionsExt),
)

function run_cert_workload(v::Val{N}) where {N}
    N in CertificationGPUWorkloads.workloads() && return CertificationGPUWorkloads.run(v)
    return CertificationWorkloads.run(v)
end

test_concrete_types(
    CHECKED_MODULES, run_cert_workload,
    (CertificationWorkloads.workloads()..., CertificationGPUWorkloads.workloads()...),
)
