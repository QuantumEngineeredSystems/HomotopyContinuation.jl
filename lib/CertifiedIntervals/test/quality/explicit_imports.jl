using Test
using CertifiedIntervals: CertifiedIntervals
using StraightLinePrograms: StraightLinePrograms
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public, check_no_self_qualified_accesses

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))

@testset "ExplicitImports" begin
    unanalyzable = (CertifiedIntervals.SolutionRelation, CertifiedIntervals.KrawczykStatus)
    @test check_no_implicit_imports(CertifiedIntervals; allow_unanalyzable = unanalyzable) === nothing
    @test check_no_stale_explicit_imports(CertifiedIntervals; allow_unanalyzable = unanalyzable) === nothing
    @test check_all_explicit_imports_via_owners(CertifiedIntervals) === nothing
    @test check_all_qualified_accesses_via_owners(CertifiedIntervals) === nothing
    @test check_no_self_qualified_accesses(CertifiedIntervals) === nothing
    @test check_all_explicit_imports_are_public(CertifiedIntervals) === nothing
    @testset "tests use public API only" begin
        test_offenders = check_tests_use_public_api(
            dirname(@__DIR__), (CertifiedIntervals, StraightLinePrograms)
        )
        isempty(test_offenders) || foreach(println, test_offenders)
        @test isempty(test_offenders)
    end
end
