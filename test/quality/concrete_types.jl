using Test
using CheckConcreteStructs: all_concrete
using HomotopyContinuation
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using DoubleDoubles: DoubleDoubles
using DenseNumericKernels: DenseNumericKernels
using StraightLinePrograms: StraightLinePrograms
using DynamicPolynomials: @polyvar

include(joinpath(dirname(dirname(@__DIR__)), "workloads", "workloads.jl"))
include(joinpath(@__DIR__, "..", "helpers", "concrete_types_analysis.jl"))

const PACKAGE = (
    HomotopyContinuation, HomotopyContinuationCore, PolyhedralHomotopy,
    MonodromyHomotopy, StraightLinePrograms, DenseNumericKernels, DoubleDoubles,
)

test_concrete_types(PACKAGE, Workloads.run, Workloads.workloads())

@testset "concrete public result and option types" begin
    @test isconcretetype(typeof(Monodromy()))
end
