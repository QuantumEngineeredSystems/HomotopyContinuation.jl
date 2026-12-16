using Test
using HomotopyContinuation
using HomotopyContinuation: CompileMode, accepted_steps, path_number, rejected_steps
using DynamicPolynomials: @polyvar
using Random: MersenneTwister

# Every worker evaluates on its own tapes around kernels lowered once. A tape
# shared between two workers would race, so threaded results would drift from
# the serial run of the same seed.
@testset "threaded workers share no tape" begin
    @polyvar x[1:5]
    katsura = [
        [
            sum(x[abs(l) + 1] * x[abs(m - l) + 1] for l in -4:4 if abs(m - l) <= 4) -
                x[m + 1] for m in 0:3
        ];
        x[1] + 2 * sum(x[2:5]) - 1
    ]
    ntasks = min(2, Threads.nthreads())

    @testset "$mode" for mode in (
            CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL,
        )
        F = System(katsura; compile = mode)
        alg = TotalDegree()
        serial = path_results(solve(F, alg; executor = SerialExecutor(), seed = UInt32(0x5eed), show_progress = false))
        threaded = path_results(solve(F, alg; executor = ThreadedExecutor(; ntasks = ntasks), seed = UInt32(0x5eed), show_progress = false))
        @test path_number.(threaded) == path_number.(serial)
        @test isequal(solution.(threaded), solution.(serial))
        total_steps(p) = accepted_steps(p) + rejected_steps(p)
        @test total_steps.(threaded) == total_steps.(serial)

        rng = MersenneTwister(7)
        points = [randn(rng, ComplexF64, 5) for _ in 1:500]
        reference = [jacobian(F, p) for p in points]
        concurrent = fetch.([Threads.@spawn([jacobian(F, p) for p in points]) for _ in 1:ntasks])
        @test all(isequal(reference), concurrent)
    end

    @testset "polyhedral" begin
        alg = Polyhedral()
        F = System(katsura)
        serial = path_results(solve(F, alg; executor = SerialExecutor(), seed = UInt32(0x5eed), show_progress = false))
        threaded = path_results(solve(F, alg; executor = ThreadedExecutor(; ntasks = ntasks), seed = UInt32(0x5eed), show_progress = false))
        @test isequal(solution.(threaded), solution.(serial))
    end
end
