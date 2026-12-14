using Test
using HomotopyContinuation: HomotopyContinuation
using StraightLinePrograms: StraightLinePrograms
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using ExplicitImports: ExplicitImports,
    check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public, check_no_self_qualified_accesses

include(joinpath(@__DIR__, "..", "..", "..", "..", "test", "helpers", "public_api_tests.jl"))

const NAG_EXT = Base.get_extension(Cert, :NumericalAlgebraicGeometryExt)

@testset "ExplicitImports" begin
    # `@enumx` expands to a module, which the checks cannot see into.
    allow_unanalyzable = (
        Cert.IteratorCertificationPhase, Cert.SolutionRelation, Cert.CertifiedMembershipCode,
    )
    @test check_no_implicit_imports(Cert; allow_unanalyzable) === nothing
    @test check_no_stale_explicit_imports(Cert; allow_unanalyzable) === nothing
    @test check_all_explicit_imports_via_owners(Cert) === nothing
    @test check_all_qualified_accesses_via_owners(Cert) === nothing
    @test check_all_explicit_imports_are_public(Cert) === nothing
    @test check_no_self_qualified_accesses(Cert) === nothing
    # Only HomotopyContinuation's interface is checked: Arblib's in-place kernels
    # are reached qualified, and Arblib declares few of them public.
    offenders = Symbol[]
    for (_, rows) in ExplicitImports.improper_qualified_accesses(Cert, pathof(Cert))
        for row in rows
            row.accessing_from === HomotopyContinuation && !row.public_access &&
                push!(offenders, row.name)
        end
    end
    @test isempty(offenders)

    @testset "NumericalAlgebraicGeometryExt" begin
        @test check_no_implicit_imports(NAG_EXT) === nothing
        @test check_no_stale_explicit_imports(NAG_EXT) === nothing
        @test check_all_explicit_imports_via_owners(NAG_EXT) === nothing
        @test check_all_qualified_accesses_via_owners(NAG_EXT) === nothing
        @test check_all_explicit_imports_are_public(NAG_EXT) === nothing
        @test check_no_self_qualified_accesses(NAG_EXT) === nothing
        ext_offenders = Symbol[]
        for (_, rows) in ExplicitImports.improper_qualified_accesses(NAG_EXT, pathof(NAG_EXT))
            for row in rows
                (row.accessing_from === HomotopyContinuation || row.accessing_from === NAG) &&
                    !row.public_access &&
                    push!(ext_offenders, row.name)
            end
        end
        @test isempty(ext_offenders)
    end

    @testset "tests use public API only" begin
        test_offenders = check_tests_use_public_api(
            dirname(@__DIR__),
            (Cert, HomotopyContinuation, StraightLinePrograms, NAG),
        )
        isempty(test_offenders) || foreach(println, test_offenders)
        @test isempty(test_offenders)
    end
end
