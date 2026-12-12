using Test
using HomotopyContinuation
using StraightLinePrograms: Interpreter, execute!
using HomotopyContinuation: instruction_sequences

@testset "execute! rejects arguments of the wrong size" begin
    @var x y p
    F = System([x^2 + p * y, x * y - p]; variables = [x, y], parameters = [p])
    sequences = instruction_sequences(F)
    I = Interpreter(Vector{ComplexF64}, sequences.evaluate)
    J = Interpreter(Vector{ComplexF64}, sequences.jacobian)
    xv, pv = ComplexF64[1, 2], ComplexF64[3]
    u = zeros(ComplexF64, 2)
    U = zeros(ComplexF64, 2, 2)

    @test execute!(u, I, xv, pv) == ComplexF64[7, -1]
    execute!(u, U, J, xv, pv)
    @test U == ComplexF64[2 3; 2 1]

    @test_throws DimensionMismatch execute!(u, I, xv, ComplexF64[])
    @test_throws DimensionMismatch execute!(u, I, xv)
    @test_throws DimensionMismatch execute!(u, I, ComplexF64[1], pv)
    @test_throws DimensionMismatch execute!(zeros(ComplexF64, 1), I, xv, pv)
    @test_throws DimensionMismatch execute!(u, zeros(ComplexF64, 1, 2), J, xv, pv)
    @test_throws DimensionMismatch execute!(u, zeros(ComplexF64, 2, 1), J, xv, pv)
end
