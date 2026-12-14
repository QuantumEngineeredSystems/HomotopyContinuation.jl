using Test
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using SagbiHomotopy: SagbiHomotopy as SH
using ExplicitImports: ExplicitImports,
    check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public, check_no_self_qualified_accesses

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))

@testset "ExplicitImports" begin
    allow_unanalyzable = (SH.SagbiCode, SH.SagbiWeightCode)
    @test check_no_implicit_imports(SH; allow_unanalyzable) === nothing
    @test check_no_stale_explicit_imports(SH; allow_unanalyzable) === nothing
    @test check_all_explicit_imports_via_owners(SH) === nothing
    @test check_all_qualified_accesses_via_owners(SH) === nothing
    @test check_all_explicit_imports_are_public(SH) === nothing
    @test check_no_self_qualified_accesses(SH) === nothing
    offenders = Symbol[]
    for (_, rows) in ExplicitImports.improper_qualified_accesses(SH, pathof(SH))
        for row in rows
            row.accessing_from === HomotopyContinuation && !row.public_access &&
                push!(offenders, row.name)
        end
    end
    @test isempty(offenders)

    @testset "tests use public API only" begin
        test_offenders = check_tests_use_public_api(
            dirname(@__DIR__),
            (SH, HomotopyContinuation, StraightLinePrograms),
        )
        isempty(test_offenders) || foreach(println, test_offenders)
        @test isempty(test_offenders)
    end
end
