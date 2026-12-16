module CertificationWorkloads

# One workload per public certification feature, written through the exported
# API only. Each workload builds and solves its own problem first.

using DynamicPolynomials: @polyvar
using HomotopyContinuationCore: @var, System, TotalDegree,
    SerialExecutor, ThreadedExecutor, solve, solutions, real_solutions, nsolutions,
    clusters, statistics, is_real, init, return_code
using MonodromyHomotopy: Monodromy
using NumericalAlgebraicGeometry: Witness
using HomotopyContinuationCertification: Certification, CertifiedDuplicates,
    IteratorCertification, certify, certify_membership,
    certificates, enclosure, DistinctCertifiedSolutions, add_solution!, add_solutions!,
    write_certificates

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
    :certify_membership,
)

function run(::Val{:certify_result})
    F, result = circle_and_line()
    cert = certify(F, result; show_progress = false)
    return cert, clusters(cert)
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
    counts = statistics(d)
    return counts, real_solutions(d), empty!(d)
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
    return nsolutions(cert), nsolutions(cert; only_real = true), statistics(cert), is_real(c), enclosure(c),
        text
end

function run(::Val{:iterator_certification})
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    alg = IteratorCertification(; boundaries = -3:3)
    res = certify(F, init(F; show_progress = false), alg)
    return res, certificates(res), clusters(res)
end

function run(::Val{:monodromy_certified_duplicates})
    @polyvar x a
    F = System([x^2 - a]; variables = [x], parameters = [a])
    alg = Monodromy(
        [[1.0 + 0im]], [1.0 + 0im];
        duplicate_check = CertifiedDuplicates(), target_solutions_count = 2,
    )
    R = solve(F, alg; executor = SerialExecutor(), show_progress = false, seed = SEED)
    return R, certify(R; executor = SerialExecutor(), show_progress = false)
end

function run(::Val{:certify_membership})
    @var x y
    F = System([(y - 1)^2 - (x - 1)^3]; variables = [x, y])
    W = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed = SEED, show_progress = false)
    return return_code.(certify_membership(W, [[1.0, 1.0], [1.0, 2.0]]; seed = SEED))
end

workloads() = WORKLOADS

end
