using Test
using ExplicitImports
using HomotopyContinuation
using DoubleDoubles: DoubleDoubles
using StraightLinePrograms: StraightLinePrograms
using Distributed: Distributed
using SemialgebraicSets: SemialgebraicSets

include(joinpath(@__DIR__, "..", "helpers", "public_api_tests.jl"))

# Both extensions are loaded here, so the checks below cover them too: an extension
# uses the main package through its public interface only.
const EXTENSIONS = (
    Base.get_extension(HomotopyContinuation, :DistributedExt),
    Base.get_extension(HomotopyContinuation, :SemialgebraicSetsExt),
)

# Allow non-public but necessary accesses:
const QUALIFIED_ACCESS_IGNORE = (
    :RefValue, :decompose, :qrfactUnblocked!, :literal_pow, :TwicePrecision,
    Symbol("@_inline_meta"), Symbol("@_propagate_inbounds_meta"),
    :power_by_squaring,
    :init, Symbol("solve!"), :solve,
    :checked_add, :checked_mul,
    :broadcastable,
    :deepcopy_internal,
    :SizeUnknown,
    :Condition, :filter,
    :RegenerationTraverser, :CayleyIndexing, :cayley,
    :MixedCellTable, :MixedCellTableTraverser,
    :SharedWork, :carry_over!, :fill_cell!, :mixed_cell,
    :next_cell!, :start_subtree!, :take_work!,
    :LexicographicOrdering,
    :PkgId, :root_module_exists, :serialize_type,
    :AbstractAlgebraicSolver, :NoAlgorithm, :promote_for,
    Symbol("default_gröbner_basis_algorithm"),
    :ProgressCore,
)

@testset "ExplicitImports" begin
    allow_unanalyzable = (
        HomotopyContinuation.CorrectorCode,
        HomotopyContinuation.NewtonCode,
        HomotopyContinuation.PredictionMethod,
        HomotopyContinuation.TrackerCode,
        HomotopyContinuation.PathCode,
        HomotopyContinuation.EndgameCode,
        HomotopyContinuation.EndpointProbe,
        HomotopyContinuation.MonodromyCode,
        HomotopyContinuation.ReuseLoops,
        HomotopyContinuation.AddSolutionCode,
        HomotopyContinuation.SubspaceCoords,
        HomotopyContinuation.Singularity,
        HomotopyContinuation.TraceTestCode,
        HomotopyContinuation.SystemBackend,
        HomotopyContinuation.HomotopyBackend,
        HomotopyContinuation.SystemEvaluatorTag,
    )

    @test check_no_implicit_imports(HomotopyContinuation; allow_unanalyzable) == nothing
    @test check_all_explicit_imports_via_owners(HomotopyContinuation) == nothing
    @test check_all_explicit_imports_are_public(
        HomotopyContinuation;
        ignore = (
            :FunctionWrapper,
            Symbol("@data"),
            Symbol("@derive"),
            Symbol("@RuntimeGeneratedFunction"),
        ),
    ) == nothing
    @test check_no_stale_explicit_imports(HomotopyContinuation; allow_unanalyzable) == nothing
    @test check_all_qualified_accesses_via_owners(HomotopyContinuation) == nothing
    @testset "qualified accesses are public" begin
        offenders = Tuple{Symbol, Symbol, Module}[]
        for (submodule, rows) in ExplicitImports.improper_qualified_accesses(
                HomotopyContinuation, pathof(HomotopyContinuation); skip = (),
            )
            for row in rows
                row.name in QUALIFIED_ACCESS_IGNORE && continue
                row.self_qualified && continue
                row.public_access && continue
                row.accessing_from === Base &&
                    ExplicitImports.public_or_exported(Core, row.name) && continue
                push!(offenders, (nameof(submodule), row.name, row.accessing_from))
            end
        end
        isempty(offenders) || foreach(println, offenders)
        @test isempty(offenders)
    end

    @test check_no_self_qualified_accesses(HomotopyContinuation) == nothing

    @testset "$(nameof(ext))" for ext in EXTENSIONS
        @test check_no_implicit_imports(ext) == nothing
        @test check_no_stale_explicit_imports(ext) == nothing
        @test check_all_explicit_imports_are_public(ext) == nothing
        @test check_all_explicit_imports_via_owners(ext) == nothing
        @test check_all_qualified_accesses_via_owners(ext) == nothing
        @test check_no_self_qualified_accesses(ext) == nothing
        ext_offenders = Tuple{Symbol, Symbol, Module}[]
        for (submodule, rows) in ExplicitImports.improper_qualified_accesses(
                ext, pathof(ext); skip = (),
            )
            for row in rows
                row.name in QUALIFIED_ACCESS_IGNORE && continue
                row.self_qualified && continue
                row.public_access && continue
                row.accessing_from === Base &&
                    ExplicitImports.public_or_exported(Core, row.name) && continue
                push!(ext_offenders, (nameof(submodule), row.name, row.accessing_from))
            end
        end
        isempty(ext_offenders) || foreach(println, ext_offenders)
        @test isempty(ext_offenders)
    end

    @testset "tests use public API only" begin
        test_offenders = check_tests_use_public_api(
            dirname(@__DIR__),
            (HomotopyContinuation, StraightLinePrograms, DoubleDoubles),
        )
        isempty(test_offenders) || foreach(println, test_offenders)
        @test isempty(test_offenders)
    end
end
