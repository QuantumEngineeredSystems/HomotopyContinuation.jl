# Core certifies one monodromy candidate at a time, so the accumulator's own
# certification cache serves every candidate.

HomotopyContinuationCore.monodromy_certified_solutions(
    F::System, p::Vector{ComplexF64}, check::CertifiedDuplicates,
) = DistinctCertifiedSolutions(F, p, Certification(; check.max_precision, check.refine))

# Measured at the certified midpoint by one Newton update, which is discarded so the
# point stays the midpoint of the proven enclosure.
function certified_diagnostics(
        d::DistinctCertifiedSolutions, x::Vector{ComplexF64}, cache::CertificationCache,
    )
    step = newton(
        cache.newton_cache, x, complexF64_params(d.parameters);
        atol = 0.0, rtol = 0.0, max_iters = 1,
    )
    return (
        solution = x,
        accuracy = accuracy(step),
        residual = residual(step),
        condition = LinearAlgebra.cond(cache.newton_cache),
    )
end

# Holds the cache that produced the certificate, since the midpoint diagnostics are
# measured on it; only a `NEW` certificate is filed. Filing may store a certificate
# refined at a higher precision, which then replaces the one held, so the reported
# endpoint is the midpoint of the stored enclosure.
struct MonodromyCandidate{C <: AbstractSolutionCertificate} <: AbstractCertifiedCandidate
    status::AddSolutionCode.T
    representative::Int
    certificate::Base.RefValue{C}
    cache::CertificationCache
end

function HomotopyContinuationCore.monodromy_certify_candidate(
        d::DistinctCertifiedSolutions, sol::Vector{ComplexF64},
    )
    cache = d.cache
    status, representative, cert = certify_candidate!(d, sol, cache, 0)
    return MonodromyCandidate(status, representative, Ref(cert), cache)
end

function HomotopyContinuationCore.monodromy_file_certified!(
        d::DistinctCertifiedSolutions{S, C}, candidate::MonodromyCandidate{C},
        index::Int,
    ) where {S, C}
    candidate.status == AddSolutionCode.NEW ||
        return (candidate.status, candidate.representative)
    Threads.atomic_max!(d.tally.largest_index, index)
    status, representative, stored =
        file_certificate!(d, candidate.certificate[], index, candidate.cache)
    candidate.certificate[] = stored
    return (status, representative)
end

# Diagnostics are measured on filing, not on certification: only distinct candidates
# are reported, and the others outnumber them once the run saturates.
function HomotopyContinuationCore.monodromy_certified_endpoint(
        d::DistinctCertifiedSolutions{S, C}, candidate::MonodromyCandidate{C},
    ) where {S, C}
    midpoint = solution(candidate.certificate[])::Vector{ComplexF64}
    return certified_diagnostics(d, midpoint, candidate.cache)
end
