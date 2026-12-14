using Test
using DenseNumericKernels: DenseNumericKernels
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(DenseNumericKernels)
end
