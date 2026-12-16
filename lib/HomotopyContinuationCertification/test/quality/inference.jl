using Test
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: System, TotalDegree, SerialExecutor, solve, solutions,
    clusters, statistics, nsolutions, real_solutions
using HomotopyContinuationCertification: Certification, IteratorCertification,
    CertifiedDuplicates, DistinctCertifiedSolutions,
    CertificationResult, IteratorCertificationResult,
    certify, certificates

@testset "public constructors and entrypoints infer" begin
    @testset "options and duplicate checks" begin
        @inferred Certification()
        @inferred (() -> Certification(; extended_certificate = true))()
        @inferred IteratorCertification()
        @inferred (() -> IteratorCertification(; boundaries = -3:3))()
        @inferred CertifiedDuplicates()
    end

    @testset "certify and queries" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
        R = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        S = solutions(R)

        cert = @inferred certify(F, R; executor = SerialExecutor(), show_progress = false)
        @test cert isa CertificationResult
        @inferred certify(
            F, S, Certification(; extended_certificate = true);
            executor = SerialExecutor(), show_progress = false,
        )
        @inferred certificates(cert)
        @inferred clusters(cert)
        @inferred statistics(cert)
        @inferred nsolutions(cert)
        @inferred real_solutions(cert)

        d = @inferred DistinctCertifiedSolutions(F)
        @inferred statistics(d)
        @inferred real_solutions(d)
    end
end
