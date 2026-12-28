using Test
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using StraightLinePrograms: StraightLinePrograms
using CertifiedIntervals: CertifiedIntervals
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using ExplicitImports: ExplicitImports

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

# Only HomotopyContinuationCore's interface is checked: Arblib's in-place kernels
# are reached qualified, and Arblib declares few of them public.
test_explicit_imports(
    Cert;
    allow_unanalyzable = (
        Cert.IteratorCertificationPhase, Cert.CertifiedMembershipCode,
        Cert.AddSolutionCode,
    ),
    qualified_owners = (HomotopyContinuationCore, CertifiedIntervals),
    extensions = (
        Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
        Base.get_extension(Cert, :MonodromyHomotopyExt),
        Base.get_extension(Cert, :KernelAbstractionsExt),
    ),
    extension_qualified_owners = (HomotopyContinuationCore, MonodromyHomotopy, NAG),
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        Cert, HomotopyContinuationCore, PolyhedralHomotopy, MonodromyHomotopy,
        StraightLinePrograms, CertifiedIntervals, NAG,
    ),
)
