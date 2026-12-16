using Test
using HomotopyContinuation
using HomotopyContinuation: CompileMode, degrees, extrinsic, fix_parameters, nparameters
using DynamicPolynomials: @polyvar
using CommonSolve: CommonSolve
using LinearAlgebra: norm, rank

same_points(a, b) =
    length(a) == length(b) && all(u -> any(v -> norm(u - v, Inf) < 1.0e-8, b), a)

# Largest residual of the linear equations of `L` at `x`.
function subspace_residual(L, x)
    r = extrinsic(L)(x)
    return isempty(r) ? 0.0 : maximum(abs, r)
end

@testset "Sliced solve public behavior" begin
    @testset "slice shape, metadata, and validation" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        G = slice(F, L)
        @test size(G) == (2, 2)
        @test degrees(G) == [2, 1]
        @test collect(variables(G)) == collect(variables(F))

        @polyvar a
        P = System(
            [x^2 + y^2 - a]; variables = [x, y], parameters = [a],
            compile = CompileMode.COMPILED,
        )
        PG = slice(P, L)
        @test nparameters(PG) == 1
        @test collect(parameters(PG)) == collect(parameters(P))
        @test nsolutions(
            solve(slice(fix_parameters(P, [5.0]), L), TotalDegree(); show_progress = false),
        ) == 2

        @polyvar z
        projective = System([x^2 + y^2 - z^2]; variables = [x, y, z])
        projective_slice = rand_subspace(3; codim = 1, linear = true)
        @test size(slice(projective, projective_slice)) == (3, 3)
        @test isempty(HomotopyContinuation.chart(G))
        @test length(HomotopyContinuation.chart(slice(projective, projective_slice))) == 1
        @test system(G) === F
        @test subspace(G) == L
        @test_throws ArgumentError slice(projective, rand_subspace(2; codim = 1))
    end

    @testset "affine line through a conic" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        result = solve(slice(F, L), TotalDegree(); show_progress = false)
        @test nsolutions(result) == 2
        for s in solutions(result)
            @test length(s) == 2
            @test abs(s[1]^2 + s[2]^2 - 5) < 1.0e-10
            @test subspace_residual(L, s) < 1.0e-10
        end
    end

    @testset "two equations in three variables" begin
        @polyvar x y z
        F = System([x^2 + y^2 - 5, x * y + 1]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1)
        result = solve(slice(F, L), TotalDegree(); show_progress = false)
        @test nsolutions(result) == 4
        for s in solutions(result)
            @test subspace_residual(L, s) < 1.0e-10
        end
    end

    @testset "projective slicing" begin
        @polyvar x y z
        F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1, linear = true)
        result = solve(slice(F, L), TotalDegree(); show_progress = false)
        @test nsolutions(result) == 2
        for s in solutions(result)
            @test abs(s[1]^2 + s[2]^2 - s[3]^2) < 1.0e-10 * norm(s, Inf)^2
            @test subspace_residual(L, s) < 1.0e-10 * norm(s, Inf)
        end
    end

    @testset "parameters" begin
        @polyvar x y a
        F = System([x^2 + y^2 - a]; variables = [x, y], parameters = [a])
        L = rand_subspace(2; codim = 1)
        result = solve(slice(fix_parameters(F, [5.0]), L), TotalDegree(); show_progress = false)
        @test nsolutions(result) == 2
        for s in solutions(result)
            @test abs(s[1]^2 + s[2]^2 - 5) < 1.0e-10
            @test subspace_residual(L, s) < 1.0e-10
        end
        @test_throws ArgumentError solve(slice(F, L), TotalDegree(); show_progress = false)

        parameter_free = System([x^2 + y^2 - 5]; variables = [x, y])
        @test_throws ArgumentError fix_parameters(parameter_free, [1.0])
    end

    @testset "overdetermined slicing preserves excess filtering" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5, x * y - 1]; variables = [x, y])
        result = solve(slice(F, rand_subspace(2; codim = 1)), TotalDegree(); show_progress = false)
        @test nsolutions(result) == 0
        @test statistics(result).excess_solution > 0
    end

    @testset "Polyhedral sliced solve" begin
        @polyvar x y z
        F = System([x^2 + y^2 - 5, x * y + 1]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1)
        result = solve(slice(F, L), Polyhedral(); show_progress = false)
        @test nsolutions(result) == 4
        for s in solutions(result)
            @test subspace_residual(L, s) < 1.0e-10
        end
    end

    @testset "executors and seed agree" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        alg = TotalDegree()
        serial = solve(slice(F, L), alg; executor = SerialExecutor(), seed = UInt32(0x1234), show_progress = false)
        threaded = solve(slice(F, L), alg; executor = ThreadedExecutor(), seed = UInt32(0x1234), show_progress = false)
        @test nsolutions(serial) == nsolutions(threaded) == 2
        @test statistics(serial).seed == statistics(threaded).seed == UInt32(0x1234)
        @test nsolutions(solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), show_progress = false)) == 2
    end

    @testset "CommonSolve init/solve!" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        cache = CommonSolve.init(slice(F, L), TotalDegree(); executor = SerialExecutor(), show_progress = false)
        result = CommonSolve.solve!(cache)
        @test result isa Result
        @test nsolutions(result) == 2
    end

    # `slice(F, L)` appends the linear equations of `L`, each up to a nonzero
    # factor: the first rows are `F` itself, and the last rows vanish on `L` with
    # a Jacobian spanning the row space of its extrinsic matrix.
    @testset "slice equations are F followed by the equations of L" begin
        @polyvar x y z
        polys = [x^3 + y^2 * z - 2 * z^3, x * y - z^2]
        F = System(polys; variables = [x, y, z])
        L = rand_subspace(3; codim = 1)
        G = slice(F, L)
        E = extrinsic(L)
        @test size(G) == (3, 3)
        for _ in 1:5
            p = randn(ComplexF64, 3)
            v = evaluate(G, p)
            @test v[1:2] ≈ evaluate(F, p) rtol = 1.0e-12
            @test jacobian(G, p)[1:2, :] ≈ jacobian(F, p) rtol = 1.0e-12
            J = jacobian(G, p)[3:3, :]
            @test rank([E.A; J]; rtol = 1.0e-10) == 1
            # `q` is the orthogonal projection of `p` onto `L`.
            q = p - E.A' * ((E.A * E.A') \ (E.A * p - E.b))
            @test abs(evaluate(G, q)[3]) < 1.0e-12 * max(1.0, norm(J))
        end
    end

    @testset "the slice agrees with its symbolic system" begin
        @polyvar x y z
        F = System([x^3 + y^2 * z - 2 * z^3, x * y - z^2]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1)
        alg = TotalDegree()
        on_L = solve(slice(F, L), alg; executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        sliced = solve(System(slice(F, L)), alg; executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        @test nsolutions(on_L) == nsolutions(sliced) == 6
        @test same_points(solutions(on_L), solutions(sliced))
        for s in solutions(on_L)
            @test maximum(abs, evaluate(F, s)) < 1.0e-9 * max(1.0, norm(s, Inf))^3
            @test subspace_residual(L, s) < 1.0e-10 * max(1.0, norm(s, Inf))
        end
    end

    @testset "a seeded projective slice solve is reproducible" begin
        @polyvar x y z
        F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1, linear = true)
        alg = TotalDegree()
        first_run = solve(slice(F, L), alg; executor = SerialExecutor(), seed = UInt32(0x2024), show_progress = false)
        second_run = solve(slice(F, L), alg; executor = SerialExecutor(), seed = UInt32(0x2024), show_progress = false)
        @test solutions(first_run) == solutions(second_run)
    end

    # The chart is problem data drawn by `slice`, not by the run, so two run seeds
    # return the same representatives.
    @testset "a projective slice keeps its chart across run seeds" begin
        @polyvar x y z
        F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
        L = rand_subspace(3; codim = 1, linear = true)
        S = slice(F, L)
        c = HomotopyContinuation.chart(S)
        @test c == HomotopyContinuation.chart(slice(F, L))
        @test c != HomotopyContinuation.chart(slice(F, L; seed = 1))
        a = solve(S, TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        b = solve(S, TotalDegree(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false)
        @test nsolutions(a) == nsolutions(b) == 2
        @test same_points(solutions(a), solutions(b))
        for s in solutions(a)
            @test maximum(abs, evaluate(c, s)) < 1.0e-10
            @test maximum(abs, evaluate(System(S), s)) < 1.0e-10
        end
        @test size(System(S)) == (3, 3)
    end

    @testset "a slice cannot be continued between subspaces" begin
        @polyvar x y
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        S = slice(F, L)
        starts = solutions(solve(S, TotalDegree(); show_progress = false))
        @test_throws ArgumentError solve(
            S, Continuation(starts, L => rand_subspace(2; codim = 1)); show_progress = false,
        )
    end
end
