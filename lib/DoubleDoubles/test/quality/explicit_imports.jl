using Test
using DoubleDoubles: DoubleDoubles
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public, check_no_self_qualified_accesses

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(DoubleDoubles) === nothing
    @test check_no_stale_explicit_imports(DoubleDoubles) === nothing
    @test check_all_explicit_imports_via_owners(DoubleDoubles) === nothing
    @test check_all_qualified_accesses_via_owners(DoubleDoubles) === nothing
    @test check_no_self_qualified_accesses(DoubleDoubles) === nothing
    @test check_all_explicit_imports_are_public(DoubleDoubles) === nothing
end
