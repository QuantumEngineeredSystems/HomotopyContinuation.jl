using Test
using StraightLinePrograms: StraightLinePrograms as SLP
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports,
    check_all_explicit_imports_via_owners, check_all_qualified_accesses_via_owners,
    check_all_explicit_imports_are_public, check_no_self_qualified_accesses

@testset "ExplicitImports" begin
    # `@enumx` and `@data` expand to modules, which the checks cannot see into.
    allow_unanalyzable = (
        SLP.OpType, SLP.SFuncKind, SLP.SKind, SLP.SUnaryKind, SLP.SymExpr,
        SLP.ExecInstruction, SLP.ExecRun, SLP.CompileMode, SLP.InstructionOrder,
    )
    @test check_no_implicit_imports(SLP; allow_unanalyzable) === nothing
    @test check_no_stale_explicit_imports(SLP; allow_unanalyzable) === nothing
    @test check_all_explicit_imports_via_owners(SLP) === nothing
    @test check_all_qualified_accesses_via_owners(SLP) === nothing
    @test check_no_self_qualified_accesses(SLP) === nothing
    @test check_all_explicit_imports_are_public(
        SLP;
        ignore = (
            :FunctionWrapper, Symbol("@data"), Symbol("@derive"),
            Symbol("@RuntimeGeneratedFunction"),
        ),
    ) === nothing
end
