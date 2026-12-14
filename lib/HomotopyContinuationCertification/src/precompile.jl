@compile_workload begin
    let seed = UInt32(0x1234)
        certify_default = () -> begin
            x = variable(:x)
            y = variable(:y)
            F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
            R = solve(F, TotalDegree(); executor = SerialExecutor(), seed, show_progress = false)
            cert = certify(F, R)
            certify(F, R; executor = SerialExecutor(), show_progress = false)
            certify(
                F, solutions(R), Certification(; extended_certificate = true);
                executor = ThreadedExecutor(; ntasks = 1), show_progress = false,
            )
            add_solutions!(DistinctCertifiedSolutions(F), solutions(R); show_progress = false)
            clusters(cert)
        end
        certify_parameterized = () -> begin
            x = variable(:x)
            a = variable(:a)
            F = System([x^2 - a]; variables = [x], parameters = [a])
            certify(
                F, [[2.0 + 0im], [-2.0 + 0im]], [4.0 + 0im];
                executor = SerialExecutor(), show_progress = false,
            )
            alg = Monodromy(
                [[1.0 + 0im]], [1.0 + 0im];
                duplicate_check = CertifiedDuplicates(), target_solutions_count = 2,
            )
            R = solve(F, alg; executor = SerialExecutor(), show_progress = false, seed)
            certify(R; executor = SerialExecutor(), show_progress = false)
        end
        for route in (certify_default, certify_parameterized)
            precompile(route, ()) || @warn "cannot precompile $route"
        end
    end
end
