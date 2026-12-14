using Test
using HomotopyContinuationCore: SerialExecutor, solve
using StraightLinePrograms: @var, Expression
using SagbiHomotopy: SagbiSystem, Sagbi, SagbiResult, SagbiWeightResult,
    detect_sagbi_weight, is_sagbi_basis, grassmannian_sagbi,
    detect_horizontal_structure, solutions, nsolutions, weight, return_code,
    homotopy_result, base_locus_solutions, map_degree, monomial_map_degree

@testset "public constructors and entrypoints infer" begin
    @testset "algorithm and system constructors" begin
        @inferred Sagbi()
        @inferred Sagbi(; weight = [1, 2], vary_linear_part = true)
        @var x y
        B = [Expression(1), x, y, x * y + x^2]
        A = ComplexF64[1.0 2.0 -1.0 1.0; -1.0 1.0 3.0 -2.0]
        S = @inferred SagbiSystem(A, B; variables = [x, y])
        @test S isa SagbiSystem
    end

    @testset "detection, solve, and readers" begin
        @var x y
        B = [Expression(1), x, y, x * y + x^2]
        A = ComplexF64[1.0 2.0 -1.0 1.0; -1.0 1.0 3.0 -2.0]
        S = SagbiSystem(A, B; variables = [x, y])

        wr = @inferred detect_sagbi_weight(B; variables = [x, y])
        @test wr isa SagbiWeightResult
        @inferred return_code(wr)
        w = @inferred weight(wr)
        @inferred is_sagbi_basis(B, w; variables = [x, y])

        r = @inferred solve(
            S, Sagbi(; weight = w);
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test r isa SagbiResult
        @inferred solutions(r)
        @inferred nsolutions(r)
        @inferred return_code(r)
        @inferred weight(r)
        @inferred homotopy_result(r)
        @inferred base_locus_solutions(r)

        @inferred map_degree(B; variables = [x, y], executor = SerialExecutor(), seed = UInt32(2))
        @inferred monomial_map_degree(B, w; variables = [x, y])
        @inferred grassmannian_sagbi(2, 4)
    end
end
