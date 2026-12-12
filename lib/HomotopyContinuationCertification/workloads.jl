module CertificationWorkloads

# One workload per public certification feature, written through the exported
# API only. Each workload builds and solves its own problem first.

using HomotopyContinuation: @polyvar, @var, System, TotalDegree, Monodromy,
    SerialExecutor, ThreadedExecutor, solve, solutions, init
using HomotopyContinuationCertification: Certification, CertifiedDuplicates,
    IteratorCertification, certify,
    certificates, enclosure, DistinctCertifiedSolutions, add_solution!, add_solutions!,
    write_certificates, nsolutions, nreal, statistics, real_solutions, is_real

const SEED = UInt32(0x1234)

function circle_and_line()
    @polyvar x y
    F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
    return F, solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

const WORKLOADS = (
    :certify_result,
    :certify_extended_threaded,
    :certify_parameters,
    :distinct_certified,
    :certificate_queries,
    :iterator_certification,
    :monodromy_certified_duplicates,
)

function run(::Val{:certify_result})
    F, result = circle_and_line()
    return certify(F, result; show_progress = false)
end

function run(::Val{:certify_extended_threaded})
    F, result = circle_and_line()
    alg = Certification(; extended_certificate = true)
    return certify(F, solutions(result), alg; executor = ThreadedExecutor(; ntasks = 1), show_progress = false)
end

function run(::Val{:certify_parameters})
    @polyvar x a
    F = System([x^2 - a]; variables = [x], parameters = [a])
    return certify(
        F, [[2.0 + 0im], [-2.0 + 0im]], [4.0 + 0im];
        executor = SerialExecutor(), show_progress = false,
    )
end

function run(::Val{:distinct_certified})
    F, result = circle_and_line()
    S = solutions(result)
    d = add_solutions!(DistinctCertifiedSolutions(F), [S; S]; show_progress = false)
    add_solution!(d, first(S))
    return statistics(d), real_solutions(d)
end

function run(::Val{:certificate_queries})
    F, result = circle_and_line()
    cert = certify(F, result; show_progress = false)
    c = first(certificates(cert))
    text = mktempdir() do dir
        path = joinpath(dir, "certificates")
        write_certificates(path, cert)
        return read(path, String)
    end
    return nsolutions(cert), nreal(cert), statistics(cert), is_real(c), enclosure(c),
        text
end

function run(::Val{:iterator_certification})
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    alg = IteratorCertification(Certification(); boundaries = -3:3)
    return certify(F, init(F; show_progress = false), alg)
end

function run(::Val{:monodromy_certified_duplicates})
    @polyvar x a
    F = System([x^2 - a]; variables = [x], parameters = [a])
    alg = Monodromy(
        [[1.0 + 0im]], [1.0 + 0im];
        duplicate_check = CertifiedDuplicates(), target_solutions_count = 2,
    )
    return solve(F, alg; executor = SerialExecutor(), show_progress = false, seed = SEED)
end

workloads() = WORKLOADS

end
