# Shared ExplicitImports + public-API-only test helper for root and subpackage
# `explicit_imports.jl` scripts. Requires `Test`, `ExplicitImports`, and
# `check_tests_use_public_api` (from `test/helpers/public_api_tests.jl`) to be in scope.

function _check_qualified_public(
        mod::Module;
        ignore = (),
        owners = nothing,
    )
    offenders = Tuple{Symbol, Symbol, Module}[]
    for (submodule, rows) in ExplicitImports.improper_qualified_accesses(
            mod, pathof(mod); skip = (),
        )
        for row in rows
            row.name in ignore && continue
            row.self_qualified && continue
            row.public_access && continue
            if owners !== nothing
                row.accessing_from in owners || continue
            else
                row.accessing_from === Base &&
                    ExplicitImports.public_or_exported(Core, row.name) && continue
            end
            push!(offenders, (nameof(submodule), row.name, row.accessing_from))
        end
    end
    isempty(offenders) || foreach(println, offenders)
    return offenders
end

function test_explicit_imports(
        mod::Module;
        allow_unanalyzable = (),
        public_import_ignore = (),
        qualified_ignore = (),
        qualified_owners = nothing,
        extensions = (),
        extension_qualified_owners = qualified_owners,
        test_dir = nothing,
        public_api_modules = (),
    )
    @testset "ExplicitImports" begin
        @test ExplicitImports.check_no_implicit_imports(mod; allow_unanalyzable) === nothing
        @test ExplicitImports.check_no_stale_explicit_imports(mod; allow_unanalyzable) === nothing
        @test ExplicitImports.check_all_explicit_imports_via_owners(mod) === nothing
        @test ExplicitImports.check_all_qualified_accesses_via_owners(mod) === nothing
        @test ExplicitImports.check_all_explicit_imports_are_public(
            mod; ignore = public_import_ignore,
        ) === nothing
        @test ExplicitImports.check_no_self_qualified_accesses(mod) === nothing

        @testset "qualified accesses are public" begin
            @test isempty(_check_qualified_public(mod; ignore = qualified_ignore, owners = qualified_owners))
        end

        @testset "$(nameof(ext))" for ext in extensions
            @test ExplicitImports.check_no_implicit_imports(ext) === nothing
            @test ExplicitImports.check_no_stale_explicit_imports(ext) === nothing
            @test ExplicitImports.check_all_explicit_imports_are_public(ext) === nothing
            @test ExplicitImports.check_all_explicit_imports_via_owners(ext) === nothing
            @test ExplicitImports.check_all_qualified_accesses_via_owners(ext) === nothing
            @test ExplicitImports.check_no_self_qualified_accesses(ext) === nothing
            @test isempty(
                _check_qualified_public(
                    ext; ignore = qualified_ignore, owners = extension_qualified_owners,
                ),
            )
        end

        if test_dir !== nothing
            @testset "tests use public API only" begin
                test_offenders = check_tests_use_public_api(test_dir, public_api_modules)
                isempty(test_offenders) || foreach(println, test_offenders)
                @test isempty(test_offenders)
            end
        end
    end
    return nothing
end
