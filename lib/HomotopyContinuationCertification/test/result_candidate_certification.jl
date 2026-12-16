using Test
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: System, TotalDegree, solve, solutions, results,
    fix_parameters, Singularity, statistics
using HomotopyContinuationCertification: Certification, certify

@testset "certify takes the nonsingular solutions of a Result" begin
    # Two roots 2e-10 apart, which the endgame reports as one singular endpoint.
    @polyvar x a
    G = System([(x - 1)^2 - a]; variables = [x], parameters = [a])
    p = [1.0e-20]
    result = solve(fix_parameters(G, p), TotalDegree(); show_progress = false, seed = 0x51a9)

    # `solutions` hides the singular endpoint, and so does `certify` of the `Result`,
    # which certifies exactly `solutions(result)`.
    @test isempty(solutions(result))
    @test statistics(certify(G, result, p; show_progress = false)).candidates == 0

    # Handing over the path results gives the Krawczyk test the singular ones too.
    every = results(result; singularity = Singularity.ANY)
    @test statistics(certify(G, every, p; show_progress = false)).candidates == length(every) > 0
end
