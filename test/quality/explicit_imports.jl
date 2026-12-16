using Test
using ExplicitImports: ExplicitImports
using HomotopyContinuation
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using DoubleDoubles: DoubleDoubles
using StraightLinePrograms: StraightLinePrograms
using SemialgebraicSets: SemialgebraicSets

include(joinpath(@__DIR__, "..", "helpers", "public_api_tests.jl"))
include(joinpath(@__DIR__, "..", "helpers", "explicit_imports_analysis.jl"))

const QUALIFIED_ACCESS_IGNORE = (
    :AbstractAlgebraicSolver, :NoAlgorithm, :promote_for,
    Symbol("default_gröbner_basis_algorithm"),
)

test_explicit_imports(
    HomotopyContinuation;
    qualified_ignore = QUALIFIED_ACCESS_IGNORE,
    extensions = (Base.get_extension(HomotopyContinuation, :SemialgebraicSetsExt),),
    test_dir = dirname(@__DIR__),
    public_api_modules = (
        HomotopyContinuation, HomotopyContinuationCore, PolyhedralHomotopy,
        MonodromyHomotopy, StraightLinePrograms, DoubleDoubles,
    ),
)

@testset "umbrella exports match subpackages" begin
    exported_names(m) = Set(s for s in names(m) if Base.isexported(m, s))
    expected = setdiff(
        exported_names(HomotopyContinuationCore) ∪
            exported_names(PolyhedralHomotopy) ∪
            exported_names(MonodromyHomotopy) ∪
            Set([Symbol("@polyvar"), :HomotopyContinuation]),
        Set([:HomotopyContinuationCore, :PolyhedralHomotopy, :MonodromyHomotopy]),
    )
    @test exported_names(HomotopyContinuation) == expected
end
