module MonodromyHomotopyExt

using PrecompileTools: @compile_workload

using StraightLinePrograms: variable
using HomotopyContinuationCore:
    System, AffineSubspace, AffineChart, chart, system, nvariables,
    full_subspace, rebuild_sliced,
    PathResult, update_path_result, solution, solutions,
    AbstractExecutor, SerialExecutor, ThreadedExecutor, solve
using MonodromyHomotopy:
    Monodromy, MonodromyResult, base_point,
    AbstractDuplicateStore, DuplicateVerdict
import MonodromyHomotopy:
    check_duplicate_check, duplicate_store, prepare_cache, empty_candidates,
    prepare_candidate, admit_candidate!
using HomotopyContinuationCertification:
    HomotopyContinuationCertification as Cert,
    Certification, CertificationCache, CertifiedDuplicates, DistinctCertifiedSolutions,
    AddSolutionCode
import HomotopyContinuationCertification: certify

# Filing and midpoint diagnostics run on the admitting task using `d.cache`, while
# concurrent candidate certification uses each worker's own `CertificationCache`.
struct CertifiedDuplicateStore{D <: DistinctCertifiedSolutions} <: AbstractDuplicateStore
    distinct::D
end

Base.empty!(store::CertifiedDuplicateStore)::CertifiedDuplicateStore =
    (empty!(store.distinct); store)

struct CertifiedCandidate{C <: Cert.AbstractSolutionCertificate}
    status::AddSolutionCode.T
    representative::Int
    certificate::C
end

check_duplicate_check(::CertifiedDuplicates)::Nothing = nothing

function duplicate_store(
        check::CertifiedDuplicates, F::System, p::Vector{ComplexF64},
    )
    return CertifiedDuplicateStore(
        DistinctCertifiedSolutions(F, p, Certification(; check.max_precision, check.refine)),
    )
end

prepare_cache(store::CertifiedDuplicateStore)::CertificationCache =
    Cert.worker_certification_cache(store.distinct)

empty_candidates(
    ::CertifiedDuplicateStore{DistinctCertifiedSolutions{S, C}},
) where {S, C} = CertifiedCandidate{C}[]

function prepare_candidate(
        store::CertifiedDuplicateStore, x::Vector{ComplexF64},
    )
    status, representative, cert = Cert.prepare_distinct_candidate!(store.distinct, x)
    return CertifiedCandidate(status, representative, cert)
end

function prepare_candidate(
        store::CertifiedDuplicateStore, x::Vector{ComplexF64},
        cache::CertificationCache,
    )
    status, representative, cert = Cert.prepare_distinct_candidate!(store.distinct, x, cache)
    return CertifiedCandidate(status, representative, cert)
end

# Diagnostics are measured on filing, not on certification: only distinct candidates
# are reported, and the others outnumber them once the run saturates.
function admit_candidate!(
        store::CertifiedDuplicateStore{DistinctCertifiedSolutions{S, C}},
        candidate::CertifiedCandidate{C},
        res::PathResult,
        index::Int,
    )::Tuple{DuplicateVerdict.T, Int, PathResult} where {S, C}
    d = store.distinct
    status, representative, stored = Cert.file_distinct_candidate!(
        d, candidate.status, candidate.representative, candidate.certificate, index,
    )
    if status == AddSolutionCode.DUPLICATE
        return (DuplicateVerdict.DUPLICATE, representative, res)
    elseif status == AddSolutionCode.INCONCLUSIVE
        return (DuplicateVerdict.DISCARDED, 0, res)
    end
    midpoint = solution(stored)::Vector{ComplexF64}
    diag = Cert.certified_endpoint_diagnostics(d, midpoint)
    # The certified enclosure holds a single solution, so the endpoint is simple whatever
    # the tracker's condition estimate said.
    accepted = update_path_result(
        res;
        solution = midpoint,
        accuracy = diag.accuracy,
        residual = diag.residual,
        condition_jacobian = diag.condition_jacobian,
        singular = false,
    )
    return (DuplicateVerdict.NEW, index, accepted)
end

function certify(
        F::System, R::MonodromyResult, alg::Certification = Certification();
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::Union{CertificationCache, Cert.DefaultCertificationCache} = Cert.DefaultCertificationCache(),
    )
    p = parameter_base_point(R)
    resolved_cache = cache isa Cert.DefaultCertificationCache ? CertificationCache(F) : cache
    return certify(F, solutions(R), p, alg; executor, show_progress, cache = resolved_cache)
end

function certify(
        F::System, R::MonodromyResult, p::AbstractVector, alg::Certification = Certification();
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::Union{CertificationCache, Cert.DefaultCertificationCache} = Cert.DefaultCertificationCache(),
    )
    parameter_base_point(R)
    resolved_cache = cache isa Cert.DefaultCertificationCache ? CertificationCache(F) : cache
    return certify(F, solutions(R), p, alg; executor, show_progress, cache = resolved_cache)
end

function parameter_base_point(R::MonodromyResult)::Vector{ComplexF64}
    p = base_point(R)
    p isa AbstractVector && isempty(chart(R)) && return p
    throw(
        ArgumentError(
            "the solutions of a monodromy run over a subspace or on an affine chart " *
                "solve the sliced or charted system, not `F`; certify them with " *
                "`certify(R)`.",
        ),
    )
end

function certify(
        R::MonodromyResult, alg::Certification = Certification();
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::Union{CertificationCache, Cert.DefaultCertificationCache} = Cert.DefaultCertificationCache(),
    )
    F = certified_system(R)
    resolved_cache = cache isa Cert.DefaultCertificationCache ? CertificationCache(F) : cache
    return certify(
        F, solutions(R), certified_parameters(R), alg;
        executor, show_progress, cache = resolved_cache,
    )
end

certified_system(R::MonodromyResult) = certified_system(system(R), base_point(R), chart(R))

# The run's own chart, not the one `slice` would draw: the solutions lie on it.
certified_system(F::System, ::AbstractVector, c::AffineChart)::System =
    isempty(c) ? F : rebuild_sliced(F, full_subspace(nvariables(F)), c)
certified_system(F::System, L::AffineSubspace, c::AffineChart)::System =
    rebuild_sliced(F, L, c)
certified_system(F, ::Any, ::AffineChart) = throw(
    ArgumentError(
        "`certify(R)` certifies the equations of a `System`, and this monodromy run " *
            "solved a $(nameof(typeof(F))); run it on `System(F)` instead.",
    ),
)

certified_parameters(R::MonodromyResult)::Vector{ComplexF64} =
    certified_parameters(base_point(R))
certified_parameters(p::AbstractVector)::Vector{ComplexF64} = p
certified_parameters(::AffineSubspace)::Vector{ComplexF64} = ComplexF64[]

@compile_workload begin
    let seed = UInt32(0x1234)
        monodromy_certified_route = () -> begin
            x = variable(:x)
            a = variable(:a)
            F = System([x^2 - a]; variables = [x], parameters = [a])
            alg = Monodromy(
                [[1.0 + 0im]], [1.0 + 0im];
                duplicate_check = CertifiedDuplicates(), target_solutions_count = 2,
            )
            R = solve(F, alg; executor = SerialExecutor(), show_progress = false, seed)
            certify(R; executor = SerialExecutor(), show_progress = false)
        end
        precompile(monodromy_certified_route, ()) || @warn "cannot precompile $monodromy_certified_route"
    end
end

end
