using Test
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: System, SerialExecutor, Singularity, solve, rand_subspace
using MonodromyHomotopy: trace_test
using NumericalAlgebraicGeometry: Witness, Regeneration, IrreducibleDecomposition,
    EquationSorting, WitnessSet, move_slice, membership, deflate,
    NumericalIrreducibleDecomposition, read_witness_data

@testset "public constructors and entrypoints infer" begin
    @testset "algorithm constructors" begin
        @inferred Witness(; dim = 1)
        @inferred Witness(; codim = 1)
        @inferred Regeneration()
        @inferred Regeneration(; equation_sorting = EquationSorting.UNSORTED)
        @inferred IrreducibleDecomposition()
    end

    @testset "witness set operations" begin
        @polyvar x y z
        F = System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z])
        W = @inferred solve(
            F, Witness(; dim = 2);
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test W isa WitnessSet

        L = rand_subspace(3; codim = 2, seed = UInt32(2))
        @inferred move_slice(W, L; executor = SerialExecutor(), seed = UInt32(2), show_progress = false)
        @inferred membership(
            W, ComplexF64[0.6, 0.8, 0.0];
            executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )
        @inferred trace_test(W; seed = UInt32(4))

        G = System([(x^2 + y^2 + z^2 - 1) * (x - 0.5), (x^2 + y^2 + z^2 - 1) * (y - 0.5)]; variables = [x, y, z])
        @inferred solve(G, Regeneration(); executor = SerialExecutor(), seed = UInt32(5), show_progress = false)
        N = @inferred solve(G, IrreducibleDecomposition(); executor = SerialExecutor(), seed = UInt32(6))
        @test N isa NumericalIrreducibleDecomposition

        @polyvar u v
        C = System([u^2 + v^2 - 1]; variables = [u, v])
        mktemp() do path, io
            write(
                io,
                "3\n1\n1\n1\n52\n1 0\n0.6 0\n0.8 0\n52\n1 0\n0.6 0\n0.8 0\n" *
                    "1 0 1 0 10 1 0 0\n-1\n0\n1 0\n3\n1 0\n0 0\n0 0\n0 0\n" *
                    "1 3\n0 0\n4 0\n-3 0\n3\n1 0\n0 0\n0 0\n",
            )
            close(io)
            @test @inferred(read_witness_data(path, C)) isa WitnessSet
            @test @inferred(read_witness_data(path, C; dim = 1, component = 0)) isa WitnessSet
            @test @inferred(
                read_witness_data(path, C; codim = 1, singularity = Singularity.ANY)
            ) isa WitnessSet
        end
    end
end
