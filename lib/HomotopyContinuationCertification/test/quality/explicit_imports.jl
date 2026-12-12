using Test
using HomotopyContinuation: HomotopyContinuation
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using ExplicitImports: ExplicitImports,
    check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public

@testset "ExplicitImports" begin
    # `@enumx` expands to a module, which the checks cannot see into.
    allow_unanalyzable = (
        Cert.IteratorCertificationPhase, Cert.SolutionRelation, Cert.CertifiedMembershipCode,
    )
    # `ExecInstruction` is only named inside generated `@match` arms.
    ignore = (:ExecInstruction,)
    @test check_no_implicit_imports(Cert; allow_unanalyzable) === nothing
    @test check_no_stale_explicit_imports(Cert; allow_unanalyzable, ignore) === nothing
    @test check_all_explicit_imports_via_owners(Cert) === nothing
    @test check_all_qualified_accesses_via_owners(Cert) === nothing
    @test check_all_explicit_imports_are_public(Cert) === nothing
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
end
