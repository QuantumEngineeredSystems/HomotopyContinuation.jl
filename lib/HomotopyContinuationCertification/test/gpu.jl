using Test
using DynamicPolynomials: @polyvar
using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuationCore: @var, System, TotalDegree, SerialExecutor,
    GPUExecutor, solve, solutions, clusters, nsolutions, is_real, solution, statistics
using HomotopyContinuationCertification: Certification, DistinctCertifiedSolutions,
    certify, certificates, enclosure, krawczyk_enclosure,
    is_complex, add_solutions!

@testset "GPU certification" begin
    backend = KernelAbstractions.CPU()
    exec = GPUExecutor(backend; fallback = SerialExecutor(), min_gpu_paths = 1, workgroup_size = 64)
    exec_batched = GPUExecutor(
        backend; fallback = SerialExecutor(), min_gpu_paths = 1, batch_size = 2, workgroup_size = 64,
    )

    @testset "square algebraic system and extended certificates" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x^2 - y]; variables = [x, y])
        R = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
        ref = certify(F, R; executor = SerialExecutor(), show_progress = false)
        gpu_res = certify(F, R; executor = exec, show_progress = false)
        gpu_batched = certify(F, R; executor = exec_batched, show_progress = false)

        @test nsolutions(gpu_res) == nsolutions(ref) == 4
        @test nsolutions(gpu_res; only_real = true) == nsolutions(ref; only_real = true) == 2
        @test nsolutions(gpu_batched) == nsolutions(ref) == 4
        @test clusters(gpu_res) == clusters(ref)
        @test count(is_complex, certificates(gpu_res)) == count(is_complex, certificates(ref)) == 2
        @test all(c -> precision(c) == 53, certificates(gpu_res))

        ext_ref = certify(
            F, R, Certification(; extended_certificate = true);
            executor = SerialExecutor(), show_progress = false,
        )
        ext_gpu = certify(
            F, R, Certification(; extended_certificate = true);
            executor = exec, show_progress = false,
        )
        @test nsolutions(ext_gpu) == nsolutions(ext_ref) == 4
        @test length(krawczyk_enclosure(first(certificates(ext_gpu)))) == 2
        @test length(enclosure(first(certificates(ext_gpu)))) == 2
    end

    @testset "parameterized system with exact rational parameter" begin
        @polyvar x y a
        F = System([x^2 + y^2 - a, x - y]; variables = [x, y], parameters = [a])
        p = [1 // 3]
        c_val = sqrt(1 / 6)
        cands = [ComplexF64[c_val, c_val], ComplexF64[-c_val, -c_val]]
        ref = certify(F, cands, p; executor = SerialExecutor(), show_progress = false)
        gpu_res = certify(F, cands, p; executor = exec, show_progress = false)
        @test nsolutions(gpu_res) == nsolutions(ref) == 2
        @test nsolutions(gpu_res; only_real = true) == 2
    end

    @testset "Arb fallback on ill-conditioned root and singular candidate" begin
        @polyvar x a
        G = System([(x - 1)^2 - a]; variables = [x], parameters = [a])
        cands = [ComplexF64[1.0 + 1.0e-10], ComplexF64[1.0 - 1.0e-10], ComplexF64[1.0]]
        ref = certify(G, cands, [1.0e-20]; executor = SerialExecutor(), show_progress = false)
        gpu_res = certify(G, cands, [1.0e-20]; executor = exec, show_progress = false)
        @test nsolutions(gpu_res) == nsolutions(ref) == 2
        @test nsolutions(gpu_res; only_real = true) == 2
        @test all(c -> precision(c) == 128, certificates(gpu_res))
    end

    @testset "non-algebraic system" begin
        @var x y
        F = System([sin(x) - y / 2, x^2 + y^2 - 1]; variables = [x, y])
        cands = [ComplexF64[0.4601, 0.8878], ComplexF64[-0.4601, -0.8878]]
        ref = certify(F, cands; executor = SerialExecutor(), show_progress = false)
        gpu_res = certify(F, cands; executor = exec, show_progress = false)
        @test nsolutions(gpu_res) == nsolutions(ref) == 2
        @test clusters(gpu_res) == clusters(ref)
    end

    @testset "DistinctCertifiedSolutions with GPUExecutor" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
        S = solutions(
            solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(5), show_progress = false),
        )
        d = add_solutions!(
            DistinctCertifiedSolutions(F), [S; S];
            executor = exec, show_progress = false,
        )
        @test nsolutions(d) == 2
        @test statistics(d).duplicates == 2
    end
end
