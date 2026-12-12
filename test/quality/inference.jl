using Test, Random
using CommonSolve: CommonSolve
using HomotopyContinuation
using DynamicPolynomials: @polyvar

@testset "public constructors infer" begin
    @testset "Monodromy" begin
        @inferred Monodromy()
        @inferred Monodromy(; max_loops_no_progress = 3)
    end

    @testset "TraceTest" begin
        @inferred TraceTest()
        @inferred TraceTest(; trace_test_tol = 1.0e-10)
    end

    @testset "rand_subspace" begin
        @test @inferred(rand_subspace(3; dim = 1)) isa LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(ComplexF64, 3; dim = 1)) isa
            LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Float64, 3; dim = 1)) isa LinearSubspace{Float64}
        @test @inferred(rand_subspace(Random.default_rng(), 3; codim = 1)) isa
            LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Random.default_rng(), Float64, 3; codim = 1)) isa
            LinearSubspace{Float64}

        @polyvar x y z
        @test @inferred(rand_subspace([x, y, z]; dim = 1)) isa LinearSubspace{ComplexF64}
        @test @inferred(rand_subspace(Float64, [x, y, z]; dim = 1)) isa
            LinearSubspace{Float64}
    end
end

# Every shape of a total-degree solve (square, squared up, projective, variable
# groups) tracks one route, so `init` returns one concrete cache type.
@testset "total-degree init infers" begin
    @polyvar x y z
    alg = TotalDegree()
    for F in (
            System([x^2 + y - 1, x * y - 0.5]),
            System([x^2 + y - 1, x * y - 0.5, x - y^2]; variables = [x, y]),
            System([x^2 + y^2 - z^2, x * y - z^2]),
            System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]]),
        )
        @test @inferred(CommonSolve.init(F, alg; executor = SerialExecutor(), show_progress = false)) !== nothing
        @test @inferred(CommonSolve.init(F, alg; executor = ThreadedExecutor(), show_progress = false)) !== nothing
    end
end

# Every coordinate choice, affine or on a chart, tracks one subspace route.
@testset "subspace init infers" begin
    @polyvar x y z
    F = System([x^2 + y^2 - 5])
    L₁, L₂ = rand_subspace(2; codim = 1), rand_subspace(2; codim = 1)
    starts = solutions(solve(slice(F, L₁), TotalDegree(); executor = SerialExecutor(), show_progress = false))
    G = System([x^2 + y^2 - 2z^2]; variables = [x, y, z])
    V₁, V₂ = rand_subspace(3; codim = 1, linear = true), rand_subspace(3; codim = 1, linear = true)
    cone_starts = solutions(solve(slice(G, V₁), TotalDegree(); executor = SerialExecutor(), show_progress = false))
    for coords in (SubspaceCoords.AUTO, SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC),
            exec in (SerialExecutor(), ThreadedExecutor())
        @test @inferred(CommonSolve.init(F, Continuation(starts, L₁ => L₂; coords); executor = exec, show_progress = false)) !== nothing
        @test @inferred(CommonSolve.init(G, Continuation(cone_starts, V₁ => V₂; coords); executor = exec, show_progress = false)) !==
            nothing
    end
end
