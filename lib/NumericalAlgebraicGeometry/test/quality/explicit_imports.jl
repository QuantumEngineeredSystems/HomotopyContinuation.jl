using Test
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using ExplicitImports: ExplicitImports

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "explicit_imports_analysis.jl"))

test_explicit_imports(
    NAG;
    allow_unanalyzable = (
        NAG.Irreducibility, NAG.Geometry, NAG.WitnessSetCode, NAG.DimensionSpec,
        NAG.EquationSorting, NAG.MembershipCode, NAG.DecompositionCode, NAG.UOutcome,
    ),
    qualified_owners = (HomotopyContinuation,),
    test_dir = dirname(@__DIR__),
    public_api_modules = (NAG, HomotopyContinuation, StraightLinePrograms),
)
