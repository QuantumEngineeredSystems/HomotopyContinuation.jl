using Test
import HomotopyContinuationCore as HCN
using DynamicPolynomials: @polyvar
using HomotopyContinuationCore:
    @var, System, solve, solutions, is_real, path_results,
    nsolutions, Expression, differentiate, TotalDegree, SerialExecutor,
    ThreadedExecutor, Projective, Affine
using MonodromyHomotopy: Monodromy
using HomotopyContinuationCertification:
    Certification, certify, certificates, clusters, is_complex, is_positive,
    enclosure, krawczyk_enclosure, solution, solution_candidate, certificate_index,
    real_solutions, statistics,
    ExtendedSolutionCertificate, SolutionCertificate, CertificationResult,
    write_certificates, DistinctCertifiedSolutions, add_solution!, add_solutions!, AddSolutionCode,
    CertificationCache
import DynamicPolynomials as DP
import Arblib
using LinearAlgebra: det
using Random: Random

# ─────────────────────────────────────────────────────────────────────────────
# Certification tests: certify(), the Krawczyk operator, the arbitrary-precision
# Arb fallback, the DistinctCertifiedSolutions accumulator, and the 3264-conics
# (steiner) regression.
# ─────────────────────────────────────────────────────────────────────────────

# The steiner (3264 conics) system. The 2×2 tangency determinant is written out
# by hand so the polynomial construction never touches LinearAlgebra's
# division-based `det`.
function steiner()
    @polyvar x[1:2] a[1:5] c[1:6] y[1:2, 1:5] v[1:6, 1:5]
    f = a[1] * x[1]^2 + a[2] * x[1] * x[2] + a[3] * x[2]^2 + a[4] * x[1] + a[5] * x[2] + 1
    ∇ = DP.differentiate(f, x)
    g = c[1] * x[1]^2 + c[2] * x[1] * x[2] + c[3] * x[2]^2 + c[4] * x[1] + c[5] * x[2] + c[6]
    ∇_2 = DP.differentiate(g, x)
    function Incidence(a₀, b₀, x₀)
        fᵢ = DP.subs(f, x => x₀, a => a₀)
        ∇ᵢ = DP.subs(∇, x => x₀, a => a₀)
        Cᵢ = DP.subs(g, x => x₀, c => b₀)
        ∇_Cᵢ = DP.subs(∇_2, x => x₀, c => b₀)
        detg = ∇ᵢ[1] * ∇_Cᵢ[2] - ∇ᵢ[2] * ∇_Cᵢ[1]
        return [fᵢ; Cᵢ; detg]
    end
    F = reduce(vcat, (Incidence(a, v[:, i], y[:, i]) for i in 1:5))
    return System(F; variables = [a; vec(y)], parameters = vec(v))
end

# Read the solution data file: a count line, then blank-line-separated blocks of
# "<real> <imag>" coordinate lines.
function read_solutions_txt(filename)
    sols = Vector{Vector{ComplexF64}}()
    cur = ComplexF64[]
    seen_count = false
    for line in eachline(filename)
        s = strip(line)
        if isempty(s)
            isempty(cur) || (push!(sols, cur); cur = ComplexF64[])
            continue
        end
        if !seen_count
            seen_count = true
            continue
        end
        p = split(s)
        push!(cur, parse(Float64, p[1]) + im * parse(Float64, p[2]))
    end
    isempty(cur) || push!(sols, cur)
    return sols
end

@testset "Certification" begin
    @testset "Simple: introduction example (18 solutions, 4 real)" begin
        @polyvar x y
        f₁ = (x^4 + y^4 - 1) * (x^2 + y^2 - 2) + x^5 * y
        f₂ = x^2 + 2x * y^2 - 2y^2 - 1 // 2
        F = System([f₁, f₂])
        result = solve(F, TotalDegree(); show_progress = false)

        cert = certify(F, result, Certification(); show_progress = false)
        @test cert isa CertificationResult
        @test statistics(cert).certified == 18
        @test nsolutions(cert) == 18
        @test nsolutions(cert; only_real = true) == 4
        @test count(is_complex, certificates(cert)) == 14
        @test length(real_solutions(cert)) == 4
        @test statistics(cert) == (; candidates = 18, certified = 18, uncertified = 0, duplicates = 0)

        # write_certificates writes a non-empty text representation
        fn = tempname()
        @test write_certificates(fn, cert) == fn
        @test !isempty(read(fn, String))

        # serial path
        cert_nothread = certify(
            F, result, Certification(); executor = SerialExecutor(), show_progress = false,
        )
        @test statistics(cert_nothread).certified == 18

        # Double solutions: each true solution appears twice, grouped as duplicates
        S = solutions(result)
        cert2 = certify(
            F, [S; S],
            Certification(; extended_certificate = true); show_progress = false,
        )
        @test statistics(cert2).certified == 36
        @test nsolutions(cert2) == 18
        @test statistics(cert2).duplicates == 18
        @test clusters(cert2) == [[i, i + 18] for i in 1:18]
        @test sum(length, clusters(cert2)[is_real.(certificates(cert2))]) == 8
        @test nsolutions(cert2; only_real = true) == 4
        @test length(certificates(cert2; only_real = true)) == 4
    end

    @testset "circle ∩ line (2 real)" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        res = solve(F, TotalDegree(); show_progress = false)
        cert = certify(F, res, Certification(); show_progress = false)
        @test cert isa CertificationResult
        @test statistics(cert).certified == 2
        @test nsolutions(cert; only_real = true) == 2
        @test nsolutions(cert) == 2
        @test solutions(cert) == map(solution, certificates(cert))
        @test real_solutions(cert) == [real.(s) for s in solutions(cert)]
        for c in certificates(cert)
            @test is_real(c)
            @test !is_complex(c)
            @test size(enclosure(c)) == (2, 1)
            v = solution(c)      # midpoint of the enclosure
            # the enclosed point satisfies the system to high accuracy
            @test abs(v[1]^2 + v[2]^2 - 1) < 1.0e-12
            @test abs(v[1] - v[2]) < 1.0e-12
        end
    end

    @testset "certificates are about the exact coefficients" begin
        # `(x - 1/3)^2`: its Float64 rounding has two simple roots near 1/3.
        @var x
        F = System([x^2 - (2 // 3) * x + 1 // 9])
        c = certify(F, [[1 / 3 + 1.0e-8im], [1 / 3 - 1.0e-8im]]; show_progress = false)
        @test isempty(certificates(c))
        @test nsolutions(certify(System([x^2 - 1 // 9]), [[1 / 3], [-1 / 3]]; show_progress = false)) == 2
    end

    @testset "normalisation keeps the system a multiple of the input" begin
        # `1e7 (x - 5)^2` with exact coefficients: a division by the ℓ1 norm 3.6e8
        # rounded the coefficients into a system with two simple roots near 5.
        @var x
        F = System([1.0e7 * x^2 - 1.0e8 * x + 2.5e8])
        c = certify(F, [[5.0 + 1.0e-6], [5.0 - 1.0e-6]]; show_progress = false)
        @test isempty(certificates(c))
    end

    @testset "an unevaluated function is real only on its real domain" begin
        @var x p
        small = 1 // big(10)^20
        F = System([x - sqrt(Expression(-1)) * small])
        @test !is_real(only(certificates(certify(F, [[0.0im]]; show_progress = false))))
        G = System([x - sqrt(Expression(2)) * small])
        @test is_real(only(certificates(certify(G, [[0.0im]]; show_progress = false))))
        # At `p = -2` the root is near `1e-20 * sqrt(2) * im`, although `p` is real.
        for f in (sqrt(p), log(p), p^(1 // 2), acos(p))
            H = System([x - f * small]; variables = [x], parameters = [p])
            cert = only(certificates(certify(H, [[0.0im]], [-2.0]; show_progress = false)))
            @test !is_real(cert)
        end
        # Small real argument inside (-1, 1) keeps `asin` real, and tiny nonzero Jacobian
        # magnitude (`2e-197`, whose square underflows Float64) still certifies as real.
        @test is_real(only(certificates(certify(System([x - asin(Expression(1.0e-20))]), [[1.0e-20]]; show_progress = false))))
        @test is_real(only(certificates(certify(System([x^200 - 1.0e-200]), [[0.1]]; show_progress = false))))
    end

    @testset "complex parameters make no root real" begin
        # `x = ±(1 + p)` is not real at `p = 1e-30im`, although the coefficients are.
        @var x p
        F = System([x^2 - (1 + p)^2]; variables = [x], parameters = [p])
        complex_p = certificates(certify(F, [[1.0 + 0im]], [1.0e-30im]; show_progress = false))
        @test !is_real(only(complex_p))
        @test !is_positive(only(complex_p))
        real_p = certificates(certify(F, [[1.0 + 0im]], [0.5]; show_progress = false))
        @test is_real(only(real_p))
    end

    @testset "max_precision below 128 runs no Arb fallback" begin
        # Two roots 2e-10 apart certify only through Arb, which starts at 128 bits.
        @polyvar x a
        G = System([(x - 1)^2 - a]; variables = [x], parameters = [a])
        starts = [[1 + 1.0e-10], [1 - 1.0e-10]]
        low = certify(G, starts, [1.0e-20], Certification(; max_precision = 64); show_progress = false)
        @test isempty(certificates(low))
        @test length(certificates(certify(G, starts, [1.0e-20]; show_progress = false))) == 2
    end

    @testset "Reality Check" begin
        @polyvar x
        x0 = [1.0]
        # a solution just off the real axis is not certified real
        F = System([x - 1 + 1.0e-16 * im])
        certF = certify(F, [x0], Certification(); show_progress = false)
        @test is_real(certificates(certF)[1]) == false
        # a genuinely real solution is certified real
        G = System([x - 1])
        certG = certify(G, [x0], Certification(); show_progress = false)
        @test is_real(certificates(certG)[1]) == true
    end

    @testset "Parameters (Lagrange multipliers, 36 solutions)" begin
        @polyvar x y
        @polyvar λ[1:1] u[1:2]
        f = (x^4 + y^4 - 1) * (x^2 + y^2 - 2) + x^5 * y
        J = DP.differentiate(f, [x, y])                 # ∇f, length 2
        eqs = [[x, y] .- u .- (J .* λ[1]); f]            # 3 equations
        C = System(eqs; variables = [x, y, λ[1]], parameters = u)
        u₀ = [-0.32, -0.1]

        # Solve with u₀ substituted, then certify against the parametric system.
        eqs_sub = [DP.subs(e, u[1] => u₀[1], u[2] => u₀[2]) for e in eqs]
        res = solve(
            System(eqs_sub; variables = [x, y, λ[1]]),
            TotalDegree(); show_progress = false,
        )
        cands = solutions(res)
        @test length(cands) == 36

        # certify against the parametric system at those parameter values
        cert = certify(C, cands, u₀, Certification(); show_progress = false)
        @test statistics(cert).certified == 36
        @test nsolutions(cert) == 36
        @test nsolutions(cert; only_real = true) == 8

        # invalid solutions: random points certify (almost) none
        invalid = [100 .* randn(ComplexF64, 3) for _ in 1:10]
        cert_bad = certify(C, invalid, u₀, Certification(); show_progress = false)
        @test statistics(cert_bad).certified < 10
    end

    @testset "positive" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        res = solve(F, TotalDegree(); show_progress = false)
        cert = certify(F, res, Certification(); show_progress = false)
        # exactly one of ±(√½, √½) is positive in every coordinate
        @test count(is_positive, certificates(cert)) == 1
        @test count(s -> is_positive(s, 1), certificates(cert)) == 1
        @test count(is_real, certificates(cert)) == 2
    end

    @testset "3264" begin
        F = steiner()
        real_conics = [
            10124547 // 662488724,
            8554609 // 755781377,
            5860508 // 2798943247,
            -251402893 // 1016797750,
            -25443962 // 277938473,
            1 // 1,
            520811 // 1788018449,
            2183697 // 542440933,
            9030222 // 652429049,
            -12680955 // 370629407,
            -24872323 // 105706890,
            1 // 1,
            6537193 // 241535591,
            -7424602 // 363844915,
            6264373 // 1630169777,
            13097677 // 39806827,
            -29825861 // 240478169,
            1 // 1,
            13173269 // 2284890206,
            4510030 // 483147459,
            2224435 // 588965799,
            33318719 // 219393000,
            92891037 // 755709662,
            1 // 1,
            8275097 // 452566634,
            -19174153 // 408565940,
            5184916 // 172253855,
            -23713234 // 87670601,
            28246737 // 81404569,
            1 // 1,
        ]
        real_sols = read_solutions_txt(joinpath(@__DIR__, "data", "3264_real_sols.txt"))
        @test length(real_sols) == 3264

        cert = certify(
            F, real_sols, real_conics, Certification(); show_progress = false,
        )
        @test statistics(cert).certified == 3264
        @test nsolutions(cert; only_real = true) == 3264

        # certifying a parametric system without parameters is an error
        @test_throws ArgumentError certify(
            F, real_sols, Certification(); show_progress = false,
        )

        # streaming accumulator: add solutions one by one, keep only distinct
        dcs = DistinctCertifiedSolutions(F, real_conics)
        for s in real_sols
            add_solution!(dcs, s, 1)
        end
        @test length(solutions(dcs)) == 3264

        # and the batch entry point deduplicates repeated inputs
        dcs2 = add_solutions!(
            DistinctCertifiedSolutions(F, real_conics, Certification()),
            [real_sols; real_sols[1:100]]; show_progress = false,
        )
        @test length(solutions(dcs2)) == 3264
        @test statistics(dcs2).duplicates == 100
    end

    @testset "DistinctCertifiedSolutions incremental API" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        sols = solutions(solve(F, TotalDegree(); show_progress = false))

        dcs = DistinctCertifiedSolutions(F)
        status, representative = add_solution!(dcs, sols[1], 1)
        @test status == AddSolutionCode.NEW
        @test representative == 1
        @test only(solutions(dcs)) ≈ sols[1]

        status, representative = add_solution!(dcs, sols[1], 2)
        @test status == AddSolutionCode.DUPLICATE
        @test representative == 1

        @test statistics(dcs) == (; candidates = 2, certified = 2, uncertified = 0, duplicates = 1)
        @test (nsolutions(dcs), nsolutions(dcs; only_real = true)) == (1, 1)
        @test real_solutions(dcs) == [real.(only(solutions(dcs)))]

        @test empty!(dcs) === dcs
        @test nsolutions(dcs) == 0
        @test statistics(dcs) == (; candidates = 0, certified = 0, uncertified = 0, duplicates = 0)
        status, representative = add_solution!(dcs, sols[1], 1)
        @test status == AddSolutionCode.NEW && representative == 1

        # A point far from any solution cannot be certified.
        @var xe ye
        C = System([xe^2 + ye^2 - 1, xe - ye]; variables = [xe, ye])
        not_certified = DistinctCertifiedSolutions(C, Certification(; max_precision = 64))
        status, representative = add_solution!(not_certified, ComplexF64[100.0, -70.0], 3)
        @test status == AddSolutionCode.INCONCLUSIVE
        @test representative == 0
        @test statistics(not_certified) ==
            (; candidates = 1, certified = 0, uncertified = 1, duplicates = 0)
        @test (nsolutions(not_certified), nsolutions(not_certified; only_real = true)) == (0, 0)

        # The default index is one more than the largest index seen.
        indexed = DistinctCertifiedSolutions(F)
        @test add_solution!(indexed, sols[1], 5) == (AddSolutionCode.NEW, 5)
        @test add_solution!(indexed, sols[2]) == (AddSolutionCode.NEW, 6)
        @test add_solution!(indexed, sols[2]) == (AddSolutionCode.DUPLICATE, 6)
        add_solutions!(indexed, [sols[1], ComplexF64[0, 0]]; show_progress = false)
        @test statistics(indexed) ==
            (; candidates = 5, certified = 4, uncertified = 1, duplicates = 2)
        @test add_solution!(indexed, sols[1]) == (AddSolutionCode.DUPLICATE, 5)
        @test sort(certificate_index.(certificates(indexed))) == [5, 6]

        # Two batches into one accumulator: the repeated solution is a duplicate.
        alg = Certification()
        batches = DistinctCertifiedSolutions(F, alg)
        add_solutions!(batches, sols[1:1]; executor = SerialExecutor())
        add_solutions!(batches, [sols[2], sols[1]]; executor = SerialExecutor())
        @test length(solutions(batches)) == 2
        @test nsolutions(batches) == 2
        @test statistics(batches).duplicates == 1
        @test statistics(batches).candidates == 3
        @test statistics(batches).uncertified == 0

        left = add_solutions!(DistinctCertifiedSolutions(F, alg), sols[1:1]; executor = SerialExecutor())
        right = add_solutions!(
            DistinctCertifiedSolutions(F, alg), [sols[2], sols[1]]; executor = SerialExecutor(),
        )
        merge!(left, right)
        @test length(solutions(left)) == 2
        @test statistics(left).duplicates == 1
        # `right` filed `sols[2]` under 1, which `left` files after its own index 1.
        @test sort(certificate_index.(certificates(left))) == [1, 2]
    end

    @testset "duplicate detection" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        s = solutions(solve(F, TotalDegree(); show_progress = false))[1]
        cert = certify(F, [s, s, s], Certification(); show_progress = false)
        @test statistics(cert).certified == 3
        @test nsolutions(cert) == 1
        @test statistics(cert).duplicates == 2
        @test certificate_index.(certificates(cert)) == [1]
        @test clusters(cert) == [[1, 2, 3]]
        @test length(solutions(cert)) == 1
    end

    @testset "single solution and PathResult inputs" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        res = solve(F, TotalDegree(); show_progress = false)
        s = solutions(res)[1]
        cert = certify(F, s, Certification(); show_progress = false)
        @test statistics(cert).certified == 1
        @test certificate_index(only(certificates(cert))) == 1

        pr = path_results(res)[1]
        certpr = certify(F, pr, Certification(); show_progress = false)
        @test statistics(certpr).certified == 1
    end

    @testset "extended certificate" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        res = solve(F, TotalDegree(); show_progress = false)
        cert = certify(
            F, res,
            Certification(; extended_certificate = true); show_progress = false,
        )
        @test statistics(cert).certified == 2
        for c in certificates(cert)
            @test c isa ExtendedSolutionCertificate
            @test size(enclosure(c)) == (2, 1)
            @test size(krawczyk_enclosure(c)) == (2, 1)
        end
    end

    @testset "certify uses complex inversion (MonodromyResult)" begin
        # Certify the monodromy result of a polynomial parametric system.
        @polyvar y[1:2] p[1:2]
        F = System(
            [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]];
            variables = y, parameters = p,
        )
        monres = solve(
            F, Monodromy(); executor = SerialExecutor(), seed = UInt32(4242), show_progress = false,
        )
        @test nsolutions(monres) == 2
        cert = certify(F, monres, Certification(); show_progress = false)
        @test nsolutions(cert) >= 1
        @test statistics(cert).certified == nsolutions(monres)
        @test solutions(certify(monres; show_progress = false)) == solutions(cert)
    end

    @testset "certify a SlicedSystem" begin
        @polyvar z[1:2]
        G = System([z[1]^2 + z[2]^2 - 1]; variables = z)
        L = HCN.AffineSubspace([1.0 + 0im 0.0 + 0im], [0.0 + 0im])
        S = HCN.slice(G, L)
        res = solve(S, TotalDegree(); executor = SerialExecutor(), show_progress = false)
        cert = certify(S, res; executor = SerialExecutor(), show_progress = false)
        @test nsolutions(cert) == 2
        @test nsolutions(cert; only_real = true) == 2
        @test solutions(cert) ==
            solutions(certify(System(S), res; executor = SerialExecutor(), show_progress = false))
    end

    @testset "certify a MonodromyResult on a linear subspace" begin
        # The parameters of the run are a subspace, so what is certified is the
        # sliced system the solutions solve.
        @polyvar z[1:2]
        G = System([z[1]^2 + z[2]^2 - 1]; variables = z)
        L = HCN.AffineSubspace([1.0 + 0im 0.0 + 0im], [0.0 + 0im])
        r = solve(
            G, Monodromy([[0.0 + 0im, 1.0 + 0im], [0.0 + 0im, -1.0 + 0im]], L; target_solutions_count = 2); executor = SerialExecutor(), show_progress = false, seed = UInt32(0x51ce),
        )
        @test nsolutions(r) == 2
        cert = certify(r, Certification(); executor = SerialExecutor(), show_progress = false)
        @test nsolutions(cert) == 2
        @test nsolutions(cert; only_real = true) == 2
    end

    @testset "certify(R) of a monodromy run on an affine chart" begin
        # A homogeneous system sliced by a linear subspace: the run draws a chart,
        # and its solutions solve the slice on that chart, not `G`.
        @var w[1:3]
        G = System([w[1]^2 + w[2]^2 - w[3]^2]; variables = w)
        L = HCN.AffineSubspace(ComplexF64[1 -2 0.5], ComplexF64[0])
        start = first(solutions(solve(HCN.slice(G, L); show_progress = false)))
        r = solve(
            G, Monodromy([start], L; target_solutions_count = 2);
            executor = SerialExecutor(), show_progress = false, seed = UInt32(7),
        )
        @test !isempty(HCN.chart(r))
        cert = certify(r; executor = SerialExecutor(), show_progress = false)
        @test nsolutions(cert) == 2
        @test clusters(cert) == [[1], [2]]
        @test_throws ArgumentError certify(G, r; show_progress = false)
        @test_throws "certify them with `certify(R)`" certify(
            G, r, ComplexF64[]; show_progress = false,
        )

        # Mixed projective-affine parametric monodromy run: certify(R) appends the
        # projective group's chart equation while preserving the parameters.
        @polyvar v1 v2 λ a11 a12 a21 a22
        F_eig = System(
            [a11 * v1 + a12 * v2 - λ * v1, a21 * v1 + a22 * v2 - λ * v2];
            parameters = [a11, a12, a21, a22],
            variable_groups = [Projective([v1, v2]), Affine([λ])],
        )
        p_base = ComplexF64[1, 0, 0, 4]
        r_eig = solve(
            F_eig, Monodromy([ComplexF64[1, 0, 1]], p_base; target_solutions_count = 2);
            executor = SerialExecutor(), show_progress = false, seed = UInt32(9),
        )
        @test nsolutions(r_eig) == 2
        cert_eig = certify(r_eig; executor = SerialExecutor(), show_progress = false)
        @test nsolutions(cert_eig) == 2
        @test clusters(cert_eig) == [[1], [2]]
    end

    @testset "a cache certifies only the system it was built for" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        G = System([x^2 + y^2 - 2, x - y])
        S = solutions(solve(F, TotalDegree(); show_progress = false))
        @test_throws "built for another system" certify(
            F, S; cache = CertificationCache(G), show_progress = false,
        )
        d = DistinctCertifiedSolutions(F)
        @test_throws "built for another system" add_solution!(
            d, first(S); cache = CertificationCache(G),
        )
        @test_throws "built for another system" add_solutions!(
            d, S; cache = CertificationCache(G), show_progress = false,
        )
        @test nsolutions(certify(F, S; cache = CertificationCache(F), show_progress = false)) == 2
    end

    @testset "certification runs in this process" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        S = solutions(solve(F, TotalDegree(); show_progress = false))
        @test_throws ArgumentError certify(F, S; executor = HCN.DistributedExecutor())
        @test_throws ArgumentError add_solutions!(
            DistinctCertifiedSolutions(F), S; executor = HCN.DistributedExecutor(),
        )
    end

    @testset "add_solutions! files in index order on every executor" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y])
        S = solutions(solve(F, TotalDegree(); show_progress = false))
        candidates = [S[2], S[1], S[2] .+ 1.0e-12, ComplexF64[0, 0], S[1]]
        filed = map((SerialExecutor(), ThreadedExecutor(; ntasks = 4))) do executor
            d = DistinctCertifiedSolutions(F)
            add_solution!(d, S[1])
            add_solutions!(d, candidates; executor, show_progress = false)
            return statistics(d), sort(certificate_index.(certificates(d)))
        end
        @test filed[1] == filed[2]
        @test filed[1] == ((; candidates = 6, certified = 5, uncertified = 1, duplicates = 3), [1, 2])

        # Index 0 would let `merge!` file a certificate under an index `dest` holds.
        @test_throws ArgumentError add_solution!(DistinctCertifiedSolutions(F), S[1], 0)
    end

    @testset "extended-precision Arb fallback" begin
        # Two roots 2e-10 apart: the Float64 Krawczyk test cannot separate them, so
        # certification falls back to Arb. The offset is a parameter, since as a
        # constant `1 - 1e-20` would round to a double root.
        @polyvar x a
        G = System([(x - 1)^2 - a]; variables = [x], parameters = [a])

        real_roots = certificates(
            certify(G, [[1 + 1.0e-10], [1 - 1.0e-10]], [1.0e-20]; show_progress = false),
        )
        @test length(real_roots) == 2
        @test all(c -> precision(c) == 128 && is_real(c) && !is_complex(c), real_roots)
        @test sort(only.(solution.(real_roots)); by = real) ≈ [1 - 1.0e-10, 1 + 1.0e-10] rtol = 1.0e-15

        complex_roots = certificates(
            certify(G, [[1 + 1.0e-10im], [1 - 1.0e-10im]], [-1.0e-20]; show_progress = false),
        )
        @test length(complex_roots) == 2
        @test all(c -> precision(c) == 128 && is_complex(c) && !is_real(c), complex_roots)

        extended = only(
            certificates(
                certify(
                    G, [[1 + 1.0e-10]], [1.0e-20], Certification(; extended_certificate = true);
                    show_progress = false,
                ),
            ),
        )
        @test extended isa ExtendedSolutionCertificate
        @test precision(extended) == 128
        @test size(enclosure(extended)) == size(krawczyk_enclosure(extended)) == (1, 1)
    end

    @testset "non-polynomial input" begin
        @var x y a b

        Fr = System([x / y - 2, x^2 + y^2 - 5])
        cr = certify(
            Fr, [ComplexF64[2, 1], ComplexF64[-2, -1]],
            Certification(); show_progress = false,
        )
        @test statistics(cr).certified == 2
        @test nsolutions(cr; only_real = true) == 2

        # A certificate at 53 bits means the interval `sqrt` carried it, not Arb.
        Fq = System([sqrt(a + b) * x^2 - y, x + y - 1]; parameters = [a, b])
        s5 = sqrt(5.0)
        xs = [(-1 + sqrt(1 + 4s5)) / (2s5), (-1 - sqrt(1 + 4s5)) / (2s5)]
        cq = certify(
            Fq, [ComplexF64[xi, 1 - xi] for xi in xs], ComplexF64[2.0, 3.0],
            Certification(); show_progress = false,
        )
        @test statistics(cq).certified == 2
        @test nsolutions(cq; only_real = true) == 2
        @test all(c -> precision(c) == 53, certificates(cq))

        Ft = System([sin(x) + y, cos(x) - y - 1]; variables = [x, y])
        ct = certify(
            Ft, [ComplexF64[0, 0]], Certification(); show_progress = false,
        )
        @test statistics(ct).certified == 1
        @test precision(only(certificates(ct))) == 53

        # A certificate at 53 bits means the interval path carried it, not Arb.
        Fe = System([exp(x) + tan(y) - (exp(0.4) + tan(0.3)), sinh(x) - sinh(0.4)])
        ce = certify(
            Fe, [ComplexF64[0.4, 0.3]], Certification(); show_progress = false,
        )
        @test statistics(ce).certified == 1
        @test precision(only(certificates(ce))) == 53

        Fi = System([asin(x / 4) - asin(0.1), acos(y / 4) - acos(0.05)])
        ci = certify(
            Fi, [ComplexF64[0.4, 0.2]], Certification(); show_progress = false,
        )
        @test statistics(ci).certified == 1
        @test precision(only(certificates(ci))) == 53

        Fa = System([atan(x) - atan(0.25), y^2 - 1])
        ca = certify(
            Fa, [ComplexF64[0.25, 1.0]], Certification(); show_progress = false,
        )
        @test statistics(ca).certified == 1
        @test precision(only(certificates(ca))) == 53

        Fp = System([(x + 1)^(3 // 2) - 2, y^2 - 4])
        cp = certify(
            Fp, [ComplexF64[2^(2 / 3) - 1, 2.0], ComplexF64[2^(2 / 3) - 1, -2.0]],
            Certification(); show_progress = false,
        )
        @test statistics(cp).certified == 2
        @test nsolutions(cp; only_real = true) == 2

        Fc = System([x^2 + im * y, x - y])
        @test !HCN.is_real(Fc)
        @test HCN.is_real(Fr)
    end
end

# `d/dxⱼ Σᵢ sᵢ log(gᵢ)` over the 3x8 minors and conics: a sum of 76 rational
# terms, ill conditioned at the solution below.
@testset "rational log-derivative system needs extended precision" begin
    combos_from(lo, n, k) = k == 0 ? [Int[]] :
        isempty(lo:(n - k + 1)) ? Vector{Int}[] :
        reduce(vcat, [[[i; c] for c in combos_from(i + 1, n, k - 1)] for i in lo:(n - k + 1)])
    combos(n, k) = combos_from(1, n, k)

    @var x[1:8]
    M = Expression[
        1 0 0 1 1 1 1 1
        0 1 0 1 x[1] x[2] x[3] x[4]
        0 0 1 1 x[5] x[6] x[7] x[8]
    ]
    minors = filter(
        m -> !isempty(HCN.variables(m)), [det(M[:, c]) for c in combos(8, 3)],
    )
    V = Expression[zero(Expression) for _ in 1:6, _ in 1:8]
    for i in 1:8
        row = 1
        for j in 1:3, k in j:3
            V[row, i] = M[j, i] * M[k, i]
            row += 1
        end
    end
    g = [minors; [det(V[:, c]) for c in combos(8, 6)]]
    @test length(g) == 76

    @var s[1:76]
    F = System(
        [sum(s[i] * differentiate(g[i], x[j]) / g[i] for i in eachindex(g)) for j in 1:8];
        variables = collect(x), parameters = collect(s),
    )
    @test size(F) == (8, 8)

    p = ComplexF64[
        0.04694929498353116 - 0.9795943487338107im,
        0.03814936256080075 + 0.6036805123359278im,
        0.19811294615170094 - 0.04655749375473129im,
        -0.568612454485359 - 0.30035127049952426im,
        -0.15638090220760134 - 1.2654555749207392im,
        -0.41345309978217826 - 0.1784389293895055im,
        -1.1113178721109995 - 0.22606998166881093im,
        0.9982708200513642 + 0.8528947638503744im,
        0.20166791921434227 + 0.9988764609171762im,
        -0.8100994025378792 + 0.3969273031583972im,
        0.6071086706963922 - 1.4311940916205672im,
        -0.01611865898465837 - 0.4502118183049486im,
        -0.110443619721666 - 0.7045834618227158im,
        0.7234274346282669 + 0.6283366831106044im,
        0.36809026072491596 - 0.8203266151063194im,
        1.1813346349972564 + 0.3998055846562327im,
        0.7027850166072859 - 1.2954603858129299im,
        1.0399846079963362 - 0.08005516566457833im,
        0.9198982114121447 + 0.9781446557067801im,
        -0.6891065881783133 - 0.4053802660764455im,
        0.483503689861307 - 0.3225817056899272im,
        -1.3251128587644545 + 0.897858125440237im,
        0.0747608828119116 - 0.5836512862131934im,
        -0.17485527683038962 + 0.44459749365390716im,
        0.21960852538572917 - 0.5379498288177373im,
        -0.8014331739697617 + 0.059816621817923445im,
        -0.43460375391295053 - 0.2546402146687261im,
        -0.6046592521930908 - 0.2957968257500265im,
        -1.1053855142695876 + 1.590614119832034im,
        0.9840486357930686 + 0.7702769853904382im,
        0.16170642515220965 - 0.1222743301057992im,
        0.4795973979603369 + 0.2810297596371718im,
        -1.2000892295608054 - 0.8923206318916687im,
        -0.6077910779725929 + 0.26436888705825917im,
        -1.0376531919986127 - 0.33652306556055805im,
        -0.06733756067158703 - 0.639783597527494im,
        -0.37371460434888953 + 0.24901918161963316im,
        0.017508442680565478 + 0.32123450723164876im,
        1.4128224393512774 + 0.33400143986123293im,
        -0.0434837081190993 - 0.8985222271337256im,
        0.06449022830922942 + 0.04671222198604458im,
        0.24633610502585773 + 0.5801362854382477im,
        -0.6955336053945378 + 1.0796258697355416im,
        -0.6329313759525533 - 0.2354860006860427im,
        0.6109430855309662 - 0.6729029511956512im,
        -0.260922761581385 - 0.12434880231119286im,
        0.059517746441893456 + 0.38136326366327844im,
        0.12550005778394707 + 0.4949701677886087im,
        0.21111192677412854 + 0.6810392555780735im,
        0.6320528544930368 - 0.2833511182719277im,
        -0.6050405544591456 - 0.9440915895571896im,
        -1.4345871717374217 + 0.22556237643401553im,
        -0.6887743690027825 - 0.47027128695679876im,
        -0.6415806120384493 - 0.5014670765374285im,
        0.08502741985519593 - 0.6235217666945221im,
        0.21493766396179834 + 0.8552649062604912im,
        0.3046927960034058 - 1.590707502314377im,
        0.44767647377604874 + 0.8188582740588161im,
        1.1192822043579032 + 0.3234506727151911im,
        -0.008792767666757002 - 0.21480481868217485im,
        -1.1022743248740579 + 1.439084779398887im,
        -1.25202306664751 - 0.4856621088482818im,
        0.5609474151450039 - 0.06309637623414076im,
        -0.20050911884693357 + 0.2973185023874754im,
        -0.09243154166047889 - 0.49984234324259064im,
        -0.28169898290001166 + 0.9680337642860322im,
        1.8202758158992145 - 0.7826768803555774im,
        0.46305418751090566 + 0.19925413382595714im,
        -0.017534482018503578 - 0.6315561160225208im,
        0.28487129868590444 + 1.299813316065981im,
        -0.507158318173951 - 0.7613059977835542im,
        -1.5246336574768562 + 0.15842771871857747im,
        0.19964798257040645 - 0.028394263163747824im,
        -1.3150248862774019 + 0.43865160271978626im,
        -0.1447364027631027 + 0.04047743522664874im,
        0.18766444754121442 + 0.8548396241105418im,
    ]
    sol = ComplexF64[
        -267.34389183407836 + 90.16013119150394im,
        -0.5175728762869246 - 0.4762083613875728im,
        -0.5275621759154175 - 0.48081770228311727im,
        -0.5187465849951617 - 0.49134401394255406im,
        -0.14084183600441835 + 1.181750659496792im,
        -0.4215223684209179 + 0.1331890129058157im,
        -0.42154412086687626 + 0.13324039516624503im,
        -0.42153938328192286 + 0.13323037611055516im,
    ]

    r = certify(F, [sol], p, Certification(); show_progress = false)
    @test statistics(r).certified == 1
    cert = only(certificates(r))
    @test precision(cert) > 53
end

@testset "singular Jacobian is not certified" begin
    # A candidate whose Jacobian is singular has no approximate inverse, so the
    # Krawczyk operator cannot be formed. That is a certificate saying "not
    # certified", not an error: a caller may hand over every endpoint of a solve,
    # including the ones the endgame flagged singular.
    @var x y
    F = System([x^2, y - 1]; variables = [x, y])
    r = certify(F, [[0.0, 1.0]], Certification(); show_progress = false)

    @test statistics(r).candidates == 1
    @test statistics(r).certified == 0
    @test statistics(r).uncertified == 1
    @test isempty(certificates(r))
    @test isempty(clusters(r))
    @test occursin("certified = false", read(write_certificates(tempname(), r), String))
    @test isempty(solutions(r))
    @test_throws ArgumentError certify(F, 1.0, Certification(); show_progress = false)
end

@testset "certification draws no randomness" begin
    @polyvar z w
    F = System([z^2 - 1, w - z]; variables = [z, w])
    candidates = [ComplexF64[1, 1], ComplexF64[-1, -1], ComplexF64[1 + 1.0e-13, 1]]
    Random.seed!(0x5eed)
    before = copy(Random.default_rng())
    runs = map(1:2) do _
        certify(F, candidates, Certification(); executor = SerialExecutor(), show_progress = false)
    end
    distinct = DistinctCertifiedSolutions(F)
    add_solutions!(distinct, candidates; executor = SerialExecutor())
    @test Random.default_rng() == before
    @test certificate_index.(certificates(runs[1])) ==
        certificate_index.(certificates(runs[2])) == [1, 2]
    @test nsolutions(distinct) == 2
end
