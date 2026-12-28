using Test
using JET: JET
using HomotopyContinuationCore: HomotopyContinuationCore
using MonodromyHomotopy: MonodromyHomotopy
using StraightLinePrograms: StraightLinePrograms
using CertifiedIntervals: CertifiedIntervals
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry
using StrictMode: StrictMode
using StrictModeTest

include(joinpath(@__DIR__, "..", "..", "..", "workloads.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "helpers", "strict_mode_analysis.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "test", "quality", "exemptions.jl"))
include(joinpath(@__DIR__, "..", "exemptions.jl"))

const TARGETS = (
    Cert,
    Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
    Base.get_extension(Cert, :MonodromyHomotopyExt),
)
const INHERITED_OWNERS = (HomotopyContinuationCore, MonodromyHomotopy, StraightLinePrograms, CertifiedIntervals)

# `IteratorCertification(; extended_certificate::Bool = false, ...)` intentionally
# lifts a runtime `Bool` into the certificate type parameter `C` at the public
# API boundary so every downstream `certify` call is concrete. Because
# `IteratorCertification` holds `boundaries::Vector{Float64}` (non-isbits),
# StrictMode flags that single keyword-wrapper specialization as a non-isbits
# `Union` return.
function is_bool_to_type_ctor(finding)
    return occursin("IteratorCertification", string(finding.func)) &&
        occursin("IteratorCertification{HomotopyContinuationCertification.ExtendedSolutionCertificate}", finding.reason) &&
        occursin("IteratorCertification{HomotopyContinuationCertification.SolutionCertificate}", finding.reason)
end

test_strict_mode_workloads(
    CertificationWorkloads.run, CertificationWorkloads.workloads(),
    TARGETS, CERTIFICATION_EXEMPTIONS;
    label = "StrictMode certification",
    inherited_owners = INHERITED_OWNERS,
    inherited = EXEMPTIONS,
    ignore = is_bool_to_type_ctor,
)

const STATIC_CORE_SIGNATURES = [
    (Cert.invert_preconditioner!, (Matrix{ComplexF64}, Matrix{ComplexF64}, Vector{Int})),
    (Cert.sqr_mul!, (Vector{Cert.IComplexF64}, Matrix{ComplexF64}, Vector{Cert.IComplexF64})),
    (Cert.sqr_mul!, (Matrix{Cert.IComplexF64}, Matrix{ComplexF64}, Matrix{Cert.IComplexF64})),
    (Cert.inf_norm_bound, (Matrix{Cert.IComplexF64},)),
]

const NOALLOC_SIGNATURES = [
    (
        Cert.ε_inflation_krawczyk,
        (
            Vector{ComplexF64},
            Cert.CertificationParameters,
            Matrix{ComplexF64},
            Cert.CertificationCache,
        ),
    ),
]

const STATIC_CORE_PROOFS = vcat(
    StrictModeTest.test_signatures(
        STATIC_CORE_SIGNATURES;
        guarantees = (:noalloc, :noboxing, :trim_compatible),
    ),
    StrictModeTest.test_signatures(
        NOALLOC_SIGNATURES;
        guarantees = (:noalloc, :noboxing),
    ),
)
@info "Certification STATIC_CORE proved $(length(STATIC_CORE_PROOFS)) signature(s)"
