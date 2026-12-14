# Core certifies one monodromy candidate at a time, so the accumulator holds one
# certification cache.

mutable struct MonodromyCertifiedSolutions{D <: DistinctCertifiedSolutions} <:
    AbstractCertifiedSolutions
    # Kept for `empty!`, which rebuilds `distinct` wholesale since its interval tree of
    # certificates has no `empty!`.
    const parameters::Vector{ComplexF64}
    distinct::D
    # Scratch for the fixed system, so it survives `empty!`.
    const cache::CertificationCache
end

function HomotopyContinuation.monodromy_certified_solutions(
        F::System, p::Vector{ComplexF64}, max_precision::Int, refine_solution::Bool,
    )
    alg = Certification(; max_precision, refine_solution)
    distinct = DistinctCertifiedSolutions(F, p, alg)
    return MonodromyCertifiedSolutions(p, distinct, distinct.cache)
end

function Base.empty!(d::MonodromyCertifiedSolutions)
    d.distinct = DistinctCertifiedSolutions(d.distinct.system, d.parameters, d.distinct.alg)
    return d
end

Base.show(io::IO, d::MonodromyCertifiedSolutions) = print(
    io, "MonodromyCertifiedSolutions with ", length(d.distinct), " distinct solutions",
)

# Measured at the certified midpoint by one Newton update, which is discarded so the
# point stays the midpoint of the proven enclosure.
function certified_diagnostics(
        d::MonodromyCertifiedSolutions, x::Vector{ComplexF64}, cache::CertificationCache,
    )
    step = newton(
        cache.newton_cache, x, d.parameters;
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
# measured on it; only a `CERTIFIED_DISTINCT` certificate is filed.
struct MonodromyCandidate{C <: AbstractSolutionCertificate} <: AbstractCertifiedCandidate
    status::AddSolutionCode.T
    representative::Int
    certificate::C
    cache::CertificationCache
end

function HomotopyContinuation.monodromy_certify_candidate(
        d::MonodromyCertifiedSolutions{D}, sol::Vector{ComplexF64},
    ) where {C, D <: DistinctCertifiedSolutions{<:System, C}}
    cache = d.cache
    status, representative, cert = certify_candidate!(d.distinct, sol, cache, 0)
    return MonodromyCandidate(status, representative, cert, cache)
end

function HomotopyContinuation.monodromy_file_certified!(
        d::MonodromyCertifiedSolutions{D}, candidate::MonodromyCandidate{C},
        index::Int,
    ) where {C, D <: DistinctCertifiedSolutions{<:System, C}}
    candidate.status == AddSolutionCode.CERTIFIED_DISTINCT ||
        return (candidate.status, candidate.representative)
    status, representative, _ =
        file_certificate!(d.distinct, candidate.certificate, index)
    return (status, representative)
end

# Diagnostics are measured on filing, not on certification: only distinct candidates
# are reported, and the others outnumber them once the run saturates.
function HomotopyContinuation.monodromy_certified_endpoint(
        d::MonodromyCertifiedSolutions{D}, candidate::MonodromyCandidate{C},
    ) where {C, D <: DistinctCertifiedSolutions{<:System, C}}
    midpoint = solution(candidate.certificate)::Vector{ComplexF64}
    return certified_diagnostics(d, midpoint, candidate.cache)
end
