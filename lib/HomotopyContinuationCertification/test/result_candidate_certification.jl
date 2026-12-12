using Test
import HomotopyContinuation as HCN
using HomotopyContinuation: @polyvar, System, Result, TotalDegree, solve, solutions,
    results, path_results, Singularity
using HomotopyContinuationCertification: Certification, certify, statistics

@testset "certify takes the nonsingular solutions of a Result" begin
    @polyvar x
    F = System([x - 1])
    solved = solve(F, TotalDegree(); show_progress = false)
    pr = only(path_results(solved))

    # A successful regular root that the numerical endpoint classifier marked
    # singular because of conditioning. `solutions` hides it, and so does
    # `certify` of the `Result`, which certifies exactly `solutions(result)`.
    marked = HCN.with_fields(pr, (singular = true,))
    result = Result([marked], 1, UInt32(0x51a9))
    quiet = Certification()

    @test isempty(solutions(result))
    cert = certify(F, result, quiet; show_progress = false)
    @test statistics(cert).candidates == 0
    @test statistics(cert).certified == 0

    # Handing over the path results gives the Krawczyk test the singular ones too,
    # and it decides the root is a simple solution.
    every = certify(F, results(result; singularity = Singularity.ANY), quiet; show_progress = false)
    @test statistics(every).candidates == 1
    @test statistics(every).certified == 1
end
