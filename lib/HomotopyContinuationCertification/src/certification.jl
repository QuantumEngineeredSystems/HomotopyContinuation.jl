# Breiding, Rose, Timme, "Certifying zeros of polynomial systems using interval
# arithmetic" (arXiv:2011.05000), and Moore's test.

"""
    Certification(; max_precision, refine_solution, extended_certificate)

Options for [`certify`](@ref).

## Options

- `max_precision = 256`: largest precision, in bits, of the Arb fallback. At
  least `53`.
- `refine_solution = true`: refine each solution with Newton's method before
  certifying it.
- `extended_certificate = false`: additionally store the Krawczyk operator data.

Certification carries no tracker, endgame or seed: it evaluates interval
arithmetic at given solutions rather than tracking paths.
"""
struct Certification
    max_precision::Int
    refine_solution::Bool
    extended_certificate::Bool
end

function Certification(;
        max_precision::Int = 256,
        refine_solution::Bool = true,
        extended_certificate::Bool = false,
    )
    max_precision >= 53 ||
        throw(ArgumentError("`max_precision` must be at least 53, got $max_precision."))
    return Certification(max_precision, refine_solution, extended_certificate)
end

abstract type AbstractSolutionCertificate end

"""
    SolutionCertificate

Result of [`certify`](@ref) for a single solution. Holds the solution candidate
and, if certification succeeded, an `Arblib.AcbMatrix` of complex intervals that
contains a unique zero of the system.
"""
struct SolutionCertificate <: AbstractSolutionCertificate
    solution_candidate::Vector{ComplexF64}
    certified::Bool
    real::Bool
    complex::Bool
    index::Int
    prec::Int
    # `0×0` when uncertified; the public accessors refuse to return it.
    I::AcbMatrix
    # Empty when uncertified.
    solution::Vector{ComplexF64}
end

"""
    ExtendedSolutionCertificate

Like [`SolutionCertificate`](@ref) but also stores the Krawczyk operator data
(`I`, `I′` with `I′ ⊊ I`, the refined point `x̃`, and the approximate inverse `Y`).
"""
struct ExtendedSolutionCertificate <: AbstractSolutionCertificate
    solution_candidate::Vector{ComplexF64}
    certified::Bool
    real::Bool
    complex::Bool
    index::Int
    prec::Int
    # `0×0` sentinels mark an uncertified certificate (see `SolutionCertificate`).
    I::AcbMatrix
    I′::AcbMatrix
    x̃::AcbMatrix
    Y::AcbMatrix
    solution::Vector{ComplexF64}
end

empty_acb() = AcbMatrix(0, 0)

"""
    solution_candidate(certificate::AbstractSolutionCertificate)

Return the provided solution candidate.
"""
solution_candidate(C::AbstractSolutionCertificate) = C.solution_candidate

"""
    is_certified(certificate::AbstractSolutionCertificate)

Return `true` if `certificate` proves that its solution interval contains a
unique zero.
"""
is_certified(C::AbstractSolutionCertificate)::Bool = C.certified

"""
    is_real(certificate::AbstractSolutionCertificate)

Return `true` if `certificate` certifies that its solution interval contains a
true real zero. A `false` result does not prove the zero is non-real.
"""
is_real(C::AbstractSolutionCertificate)::Bool = C.real

"""
    is_complex(certificate::AbstractSolutionCertificate)

Return `true` if `certificate` certifies that its solution interval contains a
non-real complex zero.
"""
is_complex(C::AbstractSolutionCertificate)::Bool = C.complex

"""
    is_positive(certificate::AbstractSolutionCertificate)

Return `true` if the certified unique zero is real and positive in every coordinate.
"""
function is_positive(C::AbstractSolutionCertificate)::Bool
    (is_certified(C) && is_real(C)) || return false
    I = C.I
    return all(i -> Arblib.is_positive(real(Arblib.ref(I, i, 1))), 1:size(I, 1))
end

"""
    is_positive(certificate::AbstractSolutionCertificate, i::Integer)

Return `true` if the `i`-th coordinate of the certified unique zero is real and positive.
"""
function is_positive(C::AbstractSolutionCertificate, i::Integer)::Bool
    (is_certified(C) && is_real(C)) || return false
    return Arblib.is_positive(real(Arblib.ref(C.I, i, 1)))
end

"""
    interval(certificate::AbstractSolutionCertificate)

Return the `Arblib.AcbMatrix` of complex intervals containing a unique zero.
Throws an `ArgumentError` if the certificate is not certified; check
[`is_certified`](@ref) first.
"""
function interval(C::AbstractSolutionCertificate)::AcbMatrix
    require_certified(C, "interval")
    return C.I
end

"""
    krawczyk_interval(certificate::ExtendedSolutionCertificate)

Return the enclosure `I′` obtained by applying the Krawczyk operator to the
certified interval. Throws an `ArgumentError` if the certificate is not
certified; check [`is_certified`](@ref) first.
"""
function krawczyk_interval(C::ExtendedSolutionCertificate)::AcbMatrix
    require_certified(C, "krawczyk_interval")
    return C.I′
end

"""
    index(certificate::AbstractSolutionCertificate)

Return the position of the solution candidate this certificate was produced
from among the candidates given, or `0` when none was given.
"""
index(C::AbstractSolutionCertificate)::Int = C.index

function require_certified(C::AbstractSolutionCertificate, accessor::String)::Nothing
    is_certified(C) || throw(
        ArgumentError("`$accessor` needs a certified certificate, and this one is not certified."),
    )
    return nothing
end

# The enclosures are shared, not copied.
with_index(C::SolutionCertificate, index::Int)::SolutionCertificate = SolutionCertificate(
    C.solution_candidate, C.certified, C.real, C.complex, index, C.prec, C.I, C.solution,
)
with_index(C::ExtendedSolutionCertificate, index::Int)::ExtendedSolutionCertificate =
    ExtendedSolutionCertificate(
    C.solution_candidate, C.certified, C.real, C.complex, index, C.prec,
    C.I, C.I′, C.x̃, C.Y, C.solution,
)

"""
    precision(certificate::AbstractSolutionCertificate)

Return the maximal bit precision used to produce this certificate.
"""
Base.precision(C::AbstractSolutionCertificate)::Int = C.prec

"""
    solution(certificate::AbstractSolutionCertificate)

Return the midpoint of the certified interval as a `Vector{ComplexF64}`. Throws
an `ArgumentError` if the certificate is not certified; check
[`is_certified`](@ref) first.
"""
function solution(C::AbstractSolutionCertificate)::Vector{ComplexF64}
    require_certified(C, "solution")
    return C.solution
end

function Base.show(
        io::IO,
        cert::AbstractSolutionCertificate;
        digits::Int = 16,
        more::Bool = false,
    )
    println(io, "SolutionCertificate:")
    println(io, "solution_candidate = [")
    for z in solution_candidate(cert)
        println(io, "  ", z, ",")
    end
    println(io, "]")
    print(io, "is_certified = ", is_certified(cert))
    if is_certified(cert)
        println(io)
        println(io, "interval = [")
        for z in interval(cert)
            println(io, "  ", string(z; digits = digits, more = more), ",")
        end
        println(io, "]")
        println(io, "precision = ", cert.prec)
        print(io, "is_real = ", is_real(cert))
    end
    if cert.index != 0
        println(io)
        print(io, "index = ", cert.index)
    end
    return
end

"""
    CertificationResult

The result of [`certify`](@ref) for multiple solutions. Holds the individual
[`SolutionCertificate`](@ref)s and groups of certificates that share a true solution.
"""
struct CertificationResult{C <: AbstractSolutionCertificate}
    certificates::Vector{C}
    duplicates::Vector{Vector{Int}}
    slp::InstructionSequence
end

"""
    certificates(R::CertificationResult; multiple_results = false, only_real = false)

Return one certified [`SolutionCertificate`](@ref) per distinct certified
solution, the one of the lowest-numbered candidate. `only_real` keeps the
certificates of real solutions. With `multiple_results = true` every certificate
is returned instead, one per candidate in the order given, including the
uncertified ones and the duplicates.
"""
function certificates(
        R::CertificationResult{C};
        multiple_results::Bool = false,
        only_real::Bool = false,
    )::Vector{C} where {C}
    keep = multiple_results ? trues(length(R.certificates)) : distinct_mask(R)
    out = C[]
    for (c, k) in zip(R.certificates, keep)
        k && (!only_real || is_real(c)) && push!(out, c)
    end
    return out
end

function distinct_mask(R::CertificationResult)::BitVector
    keep = BitVector(map(is_certified, R.certificates))
    for group in R.duplicates, k in 2:length(group)
        keep[group[k]] = false
    end
    return keep
end

"""
    ncandidates(R)

Return the number of solution candidates offered to `R`, a
[`CertificationResult`](@ref), an [`IteratorCertificationResult`](@ref) or a
[`DistinctCertifiedSolutions`](@ref). Every candidate is counted once as
certified or uncertified, and a certified one once more as a distinct solution
or a duplicate: `ncandidates(R) == ncertified(R) + nuncertified(R)` and
`ncertified(R) == nsolutions(R) + nduplicates(R)`.
"""
ncandidates(R::CertificationResult)::Int = length(R.certificates)

"""
    ncertified(R)

Return the number of candidates that certified, duplicates included. See
[`ncandidates`](@ref).
"""
ncertified(R::CertificationResult)::Int = count(is_certified, R.certificates)

"""
    nuncertified(R)

Return the number of candidates that could not be certified. See
[`ncandidates`](@ref).
"""
nuncertified(R::CertificationResult)::Int = ncandidates(R) - ncertified(R)

"""
    nduplicates(R)

Return the number of certified candidates whose solution another candidate
certified first. See [`ncandidates`](@ref).
"""
nduplicates(R::CertificationResult)::Int = sum(group -> length(group) - 1, R.duplicates; init = 0)

"""
    nsolutions(R)

Return the number of distinct certified solutions of a [`CertificationResult`](@ref),
an [`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref).
"""
nsolutions(R::CertificationResult)::Int = ncertified(R) - nduplicates(R)

"""
    nreal(R)

Return the number of distinct certified solutions of `R` certified to be real.
A solution not counted here may still be real; see [`is_real`](@ref).
"""
nreal(R::CertificationResult)::Int = count(is_real, certificates(R))

"""
    show_straight_line_program([io::IO], R::CertificationResult)

Print the straight-line program (instruction sequence) of the certified system,
i.e. the interpreter tape that `certify` evaluated.
"""
show_straight_line_program(R::CertificationResult) = show_straight_line_program(stdout, R)
function show_straight_line_program(io::IO, R::CertificationResult)
    show(io, MIME"text/plain"(), R.slp)
    println(io)
    return
end

Base.show(io::IO, R::CertificationResult) = print(
    io, "CertificationResult with ", nsolutions(R), " distinct certified solutions",
)

function Base.show(io::IO, ::MIME"text/plain", R::CertificationResult)
    println(io, "CertificationResult")
    println(io, "===================")
    return show_counts(io, R)
end

"""
    write_certificates(filename, R::CertificationResult)

Write a text representation of `R` and of every certificate in it to
`filename`, and return `filename`.
"""
function write_certificates(filename::AbstractString, R::CertificationResult)
    open(filename, "w") do f
        println(f, "## Summary")
        show(f, MIME"text/plain"(), R)
        println(f, "\n\n## Certificates")
        for cert in certificates(R; multiple_results = true)
            show(f, cert)
            println(f)
        end
    end
    return filename
end

function squared_distance_interval(
        cert::AbstractSolutionCertificate,
        reference_point::Vector{ComplexF64},
    )
    a, b = Arblib.Arf(; prec = 53), Arblib.Arf(; prec = 53)
    I = cert.I::AcbMatrix
    n = length(reference_point)
    d = zero(Interval{Float64})
    for i in 1:n
        yᵢ = IComplexF64(Arblib.ref(I, i, 1), a, b)
        d +=
            sqr(real(yᵢ) - real(reference_point[i])) +
            sqr(imag(yᵢ) - imag(reference_point[i]))
    end
    return IntervalTrees.Interval(d.lo, d.hi)
end
function squared_distance_interval(
        candidate::AbstractVector{ComplexF64},
        reference_point::Vector{ComplexF64},
    )
    n = length(candidate)
    d = zero(Interval{Float64})
    for i in 1:n
        yᵢ = IComplexF64(candidate[i])
        d +=
            sqr(real(yᵢ) - real(reference_point[i])) +
            sqr(imag(yᵢ) - imag(reference_point[i]))
    end
    return IntervalTrees.Interval(d.lo, d.hi)
end

# Certificates are bucketed per interval key: two distinct certificates can share a
# `squared_distance_interval` key, and a one-per-key map would drop one of them.
struct DistinctSolutionCertificates{S <: AbstractSolutionCertificate}
    reference_point::Vector{ComplexF64}
    stored::Vector{S}
    distinct_tree::IntervalTrees.IntervalMap{Float64, Vector{S}}
    acb_solution_candidate::AcbMatrix
end

function DistinctSolutionCertificates(
        reference_point::Vector{ComplexF64};
        extended_certificate::Bool = false,
    )
    return extended_certificate ?
        DistinctSolutionCertificates{ExtendedSolutionCertificate}(reference_point) :
        DistinctSolutionCertificates{SolutionCertificate}(reference_point)
end
DistinctSolutionCertificates{S}(reference_point::Vector{ComplexF64}) where {S} =
    DistinctSolutionCertificates{S}(
    reference_point, S[], IntervalTrees.IntervalMap{Float64, Vector{S}}(),
    AcbMatrix(length(reference_point), 1),
)
DistinctSolutionCertificates(dim::Integer; kwargs...) =
    DistinctSolutionCertificates(randn(ComplexF64, dim); kwargs...)

Base.length(d::DistinctSolutionCertificates) = length(d.stored)

all_certificates(d::DistinctSolutionCertificates{S}) where {S} = copy(d.stored)
Base.show(io::IO, d::DistinctSolutionCertificates) =
    print(io, "DistinctSolutionCertificates with $(length(d)) certificates")

function add_certificate!(
        distinct_sols::DistinctSolutionCertificates{S},
        cert::S,
    ) where {S <: AbstractSolutionCertificate}
    d = squared_distance_interval(cert, distinct_sols.reference_point)
    bucket_for_d = S[]
    for match in intersect(distinct_sols.distinct_tree, d)
        bucket = IntervalTrees.value(match)
        for certᵢ in bucket
            if Bool(Arblib.overlaps(cert.I, certᵢ.I))
                return (false, certᵢ)
            end
        end
        if first(match) == first(d) && last(match) == last(d)
            bucket_for_d = bucket
        end
    end
    isempty(bucket_for_d) && (distinct_sols.distinct_tree[d] = bucket_for_d)
    push!(bucket_for_d, cert)
    push!(distinct_sols.stored, cert)
    return (true, cert)
end

function guaranteed_duplicate_certificate(
        distinct_sols::DistinctSolutionCertificates{S},
        s::AbstractVector{ComplexF64},
    ) where {S}
    d = squared_distance_interval(s, distinct_sols.reference_point)
    assigned = false
    for match in intersect(distinct_sols.distinct_tree, d)
        if !assigned
            for (i, xᵢ) in enumerate(s)
                distinct_sols.acb_solution_candidate[i] = xᵢ
            end
            assigned = true
        end
        for certᵢ in IntervalTrees.value(match)
            if Bool(Arblib.contains(certᵢ.I, distinct_sols.acb_solution_candidate))
                return S[certᵢ]
            end
        end
    end
    return S[]
end

struct CertificationParameters
    params::Vector{ComplexF64}
    interval_params::Vector{IComplexF64}
    arb_interval_params::AcbRefVector
end

function CertificationParameters(p::AbstractVector; prec::Int = 256)
    arb_ip = AcbRefVector(length(p); prec = prec)
    for (i, pᵢ) in enumerate(p)
        arb_ip[i][] = pᵢ
    end
    return CertificationParameters(
        convert(Vector{ComplexF64}, p),
        convert(Vector{IComplexF64}, p),
        arb_ip,
    )
end

function certification_parameters(F::System, p::AbstractVector; prec::Int = 256)
    length(p) == nparameters(F) || throw(
        ArgumentError(
            "The given system expects $(nparameters(F)) parameters, got $(length(p)).",
        ),
    )
    return CertificationParameters(p; prec = prec)
end

complexF64_params(C::CertificationParameters) = C.params
complexF64_interval_params(C::CertificationParameters) = C.interval_params
arb_interval_params(C::CertificationParameters) = C.arb_interval_params

# `set_arb_precision!` re-creates the buffers and tape views at higher precision, so
# the struct is mutable and the buffers are not `const`.
mutable struct AcbCertCache
    prec::Int
    const eval_interpreter::AcbInterpreter
    const jac_interpreter::AcbInterpreter
    C::AcbRefMatrix
    r₀::AcbRefMatrix
    Δx₀::AcbRefMatrix
    x̃₀::AcbRefMatrix
    x₀::AcbRefMatrix
    x₁::AcbRefMatrix
    J_x₀::AcbRefMatrix
    M::AcbRefMatrix
    δx::AcbRefMatrix
    const mag::Mag
end

function AcbCertCache(
        seq_eval::InstructionSequence, seq_jac::InstructionSequence, m::Int; prec::Int = 128,
    )
    eval_interpreter = AcbInterpreter(seq_eval; prec = prec)
    jac_interpreter = AcbInterpreter(seq_jac; prec = prec)
    return AcbCertCache(
        prec,
        eval_interpreter,
        jac_interpreter,
        AcbRefMatrix(m, m; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        AcbRefMatrix(m, m; prec = prec),
        AcbRefMatrix(m, m; prec = prec),
        AcbRefMatrix(m, 1; prec = prec),
        Mag(),
    )
end
function AcbCertCache(F::System; prec::Int = 128)
    seqs = instruction_sequences(F)
    return AcbCertCache(seqs.evaluate, seqs.jacobian, first(size(F)); prec = prec)
end

setprec(A::AcbRefMatrix, p::Int) = Base.setprecision(A, p)

function set_arb_precision!(cache::AcbCertCache, p::Int)
    cache.prec == p && return cache
    cache.prec = p
    cache.C = setprec(cache.C, p)
    cache.r₀ = setprec(cache.r₀, p)
    cache.Δx₀ = setprec(cache.Δx₀, p)
    cache.x̃₀ = setprec(cache.x̃₀, p)
    cache.x₀ = setprec(cache.x₀, p)
    cache.x₁ = setprec(cache.x₁, p)
    cache.J_x₀ = setprec(cache.J_x₀, p)
    cache.M = setprec(cache.M, p)
    cache.δx = setprec(cache.δx, p)
    setprecision!(cache.eval_interpreter, p)
    setprecision!(cache.jac_interpreter, p)
    return cache
end

"""
    CertificationCache(F::System)

Pre-allocated data structures for [`certify`](@ref). The Float64 Krawczyk path
uses interval interpreters built from `F`'s cached instruction sequences.
"""
mutable struct CertificationCache
    # A copy of `F` with its own evaluation buffers for the refinement Newton
    # steps, so the cache is safe to use from its own task.
    const system::System
    const eval_interpreter_F64::Interpreter{Vector{IComplexF64}}
    const jac_interpreter_F64::Interpreter{Vector{IComplexF64}}
    const jac_interpreter_C64::Interpreter{Vector{ComplexF64}}
    const newton_cache::NewtonCache
    const J_C64::Matrix{ComplexF64}
    const C_C64::Matrix{ComplexF64}   # in-place approximate inverse of J_C64
    const u_C64::Vector{ComplexF64}
    const r₀::Vector{IComplexF64}
    const Δx₀::Vector{IComplexF64}
    const ix̃₀::Vector{IComplexF64}
    const u_scratch::Vector{IComplexF64}
    const Jx₀::Matrix{IComplexF64}
    const M::Matrix{IComplexF64}
    const δx::Vector{IComplexF64}
    const x₀::Vector{IComplexF64}
    const x₁::Vector{IComplexF64}
    # Instruction sequences + size, kept so `arb` can be built lazily.
    const seq_eval::InstructionSequence
    const seq_jac::InstructionSequence
    const m::Int
    # Arbitrary-precision fallback state, initialized lazily (see `arb_cert_cache`).
    arb::AcbCertCache

    function CertificationCache(
            system, eval_F64, jac_F64, jac_C64, newton_cache,
            J_C64, C_C64, u_C64, r₀, Δx₀, ix̃₀, u_scratch, Jx₀, M, δx, x₀, x₁,
            seq_eval, seq_jac, m,
        )
        # `arb` is intentionally left undefined here (lazy).
        return new(
            system, eval_F64, jac_F64, jac_C64, newton_cache,
            J_C64, C_C64, u_C64, r₀, Δx₀, ix̃₀, u_scratch, Jx₀, M, δx, x₀, x₁,
            seq_eval, seq_jac, m,
        )
    end
end

function CertificationCache(F::System)
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    seq_eval, seq_jac = instruction_sequences(F)
    return CertificationCache(
        F,
        Interpreter(Vector{IComplexF64}, seq_eval),
        Interpreter(Vector{IComplexF64}, seq_jac),
        Interpreter(Vector{ComplexF64}, seq_jac),
        NewtonCache(F),
        zeros(ComplexF64, m, m),
        zeros(ComplexF64, m, m),
        zeros(ComplexF64, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m, m),
        zeros(IComplexF64, m, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m),
        zeros(IComplexF64, m),
        seq_eval,
        seq_jac,
        m,
    )
end

# Built on first use. Each `CertificationCache` is used by a single task, so this
# lazy initialization is not shared across threads.
function arb_cert_cache(cache::CertificationCache)::AcbCertCache
    isdefined(cache, :arb) || (cache.arb = AcbCertCache(cache.seq_eval, cache.seq_jac, cache.m))
    return cache.arb
end

# `ntasks` caches, one per task, since `certify_solution` mutates a cache's
# buffers. The caller's own cache is reused as the first rather than discarded.
function cache_set(
        F::System, cache::CertificationCache, ntasks::Int,
    )::Vector{CertificationCache}
    caches = CertificationCache[cache]
    for _ in 2:ntasks
        push!(caches, CertificationCache(F))
    end
    return caches
end

# A task takes whichever cache is free, so they are handed out through a channel that
# is cheap enough to rebuild per threaded region.
function cache_pool(caches::Vector{CertificationCache})::Channel{CertificationCache}
    pool = Channel{CertificationCache}(length(caches))
    for cache in caches
        put!(pool, cache)
    end
    return pool
end

# Matrix multiply via muladd; faster than generic `*` for interval elements.
function sqr_mul!(C::AbstractVecOrMat{<:Number}, A::AbstractMatrix{<:Number}, B::AbstractVecOrMat{<:Number})
    n = size(A, 1)
    C .= zero(eltype(C))
    @inbounds for j in 1:size(B, 2)
        for k in 1:n
            bkj = B[k, j]
            for i in 1:n
                C[i, j] = muladd(A[i, k], bkj, C[i, j])
            end
        end
    end
    return C
end

function all2(f::F, a::AbstractVector, b::AbstractVector) where {F}
    @inbounds for i in eachindex(a, b)
        f(a[i], b[i]) || return false
    end
    return true
end

function ε_inflation_krawczyk(
        x̃₀::AbstractVector,
        p::CertificationParameters,
        C::Matrix{ComplexF64},
        cert_cache::CertificationCache,
    )
    r₀ = cert_cache.r₀
    Δx₀ = cert_cache.Δx₀
    ix̃₀ = cert_cache.ix̃₀
    J_x₀ = cert_cache.Jx₀
    M = cert_cache.M
    δx = cert_cache.δx
    x₀ = cert_cache.x₀
    x₁ = cert_cache.x₁
    ip = complexF64_interval_params(p)

    ix̃₀ .= IComplexF64.(x̃₀)
    execute!(r₀, cert_cache.eval_interpreter_F64, ix̃₀, ip)
    sqr_mul!(Δx₀, C, r₀)

    # ε-inflation with a per-coordinate εᵢ (matches the weighted-norm strategy).
    @inbounds for i in eachindex(x̃₀)
        x̃₀_i = x̃₀[i]
        εᵢ = 512 * max(mag(Δx₀[i]), eps())
        x₀[i] = complex(
            Interval(real(x̃₀_i) - εᵢ, real(x̃₀_i) + εᵢ),
            Interval(imag(x̃₀_i) - εᵢ, imag(x̃₀_i) + εᵢ),
        )
    end

    execute!(cert_cache.u_scratch, J_x₀, cert_cache.jac_interpreter_F64, x₀, ip)

    # x₁ = (x̃₀ - Δx₀) - (C * J(x₀) - I) * (x₀ - x̃₀)
    sqr_mul!(M, C, J_x₀)
    @inbounds for i in 1:size(M, 1)
        M[i, i] -= 1
    end
    # Necessary condition ‖M‖ < 1/√2, lower-bounded by 0.7071.
    if inf_norm_bound(M) < 0.7071
        @inbounds for i in eachindex(x₀, x̃₀)
            δx[i] = x₀[i] - x̃₀[i]
        end
        sqr_mul!(x₁, M, δx)
        @inbounds for i in eachindex(x₁)
            x₁[i] = (x̃₀[i] - Δx₀[i]) - x₁[i]
        end
        certified = all2(isinterior, x₁, x₀)
        is_real =
            certified ? all2((a, b) -> isinterior(conj(a), b), x₁, x₀) : false
    else
        certified = false
        is_real = false
    end
    return certified, x₁, x₀, is_real
end

# The certificate type is a type parameter, not a runtime `Bool`, so every
# certification function returns a concrete type rather than a `Union`.

function float64_certificate(
        ::Type{SolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        x₀::Vector{IComplexF64}, x₁::Vector{IComplexF64}, x̃₀::AbstractVector,
        C::Matrix{ComplexF64},
    )
    return SolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, 53,
        AcbMatrix(x₁; prec = 53), collect(mid.(x₁)),
    )
end
function float64_certificate(
        ::Type{ExtendedSolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        x₀::Vector{IComplexF64}, x₁::Vector{IComplexF64}, x̃₀::AbstractVector,
        C::Matrix{ComplexF64},
    )
    return ExtendedSolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, 53,
        AcbMatrix(x₀; prec = 53), AcbMatrix(x₁; prec = 53),
        AcbMatrix(x̃₀; prec = 53), AcbMatrix(C; prec = 53), collect(mid.(x₁)),
    )
end

# `x̃₀_ref` and `C_ref` are copied into an `AcbMatrix` only for the extended variant.
function arb_certificate(
        ::Type{SolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        prec::Int, x₀::AcbMatrix, x₁::AcbMatrix,
        x̃₀_ref::AcbRefMatrix, C_ref::AcbRefMatrix, sol::Vector{ComplexF64},
    )
    return SolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, prec, x₁, sol,
    )
end
function arb_certificate(
        ::Type{ExtendedSolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        prec::Int, x₀::AcbMatrix, x₁::AcbMatrix,
        x̃₀_ref::AcbRefMatrix, C_ref::AcbRefMatrix, sol::Vector{ComplexF64},
    )
    return ExtendedSolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, prec,
        x₀, x₁, AcbMatrix(x̃₀_ref), AcbMatrix(C_ref), sol,
    )
end

uncertified_certificate(::Type{SolutionCertificate}, candidate::Vector{ComplexF64}, index::Int, prec::Int) =
    SolutionCertificate(candidate, false, false, false, index, prec, empty_acb(), ComplexF64[])
uncertified_certificate(::Type{ExtendedSolutionCertificate}, candidate::Vector{ComplexF64}, index::Int, prec::Int) =
    ExtendedSolutionCertificate(
    candidate, false, false, false, index, prec,
    empty_acb(), empty_acb(), empty_acb(), empty_acb(), ComplexF64[],
)

function certify_solution(
        F::System,
        solution_candidate::AbstractVector,
        cert_params::CertificationParameters,
        cert_cache::CertificationCache,
        index::Int,
        is_real_system::Bool,
        ::Type{CertT},
        # Positional, not keywords: this runs once per candidate, and a keyword call there
        # neither specializes nor stays allocation-free.
        max_precision::Int,
        refine_solution::Bool,
    ) where {CertT <: AbstractSolutionCertificate}
    candidate = convert(Vector{ComplexF64}, solution_candidate)
    params_c64 = complexF64_params(cert_params)

    # Refine to machine precision on the cache's own copy of `F`, so concurrent
    # certification tasks never share tape state.
    if refine_solution
        res = newton(
            cert_cache.newton_cache, candidate, params_c64;
            atol = 0.0, rtol = 8 * eps(), max_iters = 8,
            extended_precision = true,
        )
        x̃₀ = solution(res)
    else
        x̃₀ = candidate
    end

    # In place into `C_C64`, since `inv(J)` would allocate per solution.
    execute!(cert_cache.u_C64, cert_cache.J_C64, cert_cache.jac_interpreter_C64, x̃₀, params_c64)
    C = cert_cache.C_C64
    copyto!(C, cert_cache.J_C64)
    J_lu = LinearAlgebra.lu!(C; check = false)
    # A numerically singular Jacobian (an exact zero pivot past condition 1/eps) makes the
    # candidate uncertifiable rather than an error.
    LinearAlgebra.issuccess(J_lu) ||
        return uncertified_certificate(CertT, candidate, index, 53)
    LinearAlgebra.inv!(J_lu)

    certified, x₁, x₀, is_real = ε_inflation_krawczyk(x̃₀, cert_params, C, cert_cache)
    is_real_system || (is_real = false)

    if certified
        is_complex_sol = any(xi -> !(0.0 in imag(xi)), x₁)
        is_complex_sol && (is_real = false)
        return float64_certificate(
            CertT, candidate, is_real, is_complex_sol, index, x₀, x₁, x̃₀, C,
        )
    end

    return extended_prec_certify_solution(
        F, candidate, x̃₀, C, cert_params, cert_cache, index, is_real_system, CertT,
        max_precision,
    )
end

function certify_candidates(
        F::System,
        solution_candidates::AbstractVector{<:AbstractVector{<:Number}},
        p::CertificationParameters,
        cache::CertificationCache,
        alg::Certification,
        exec::Union{SerialExecutor, ThreadedExecutor},
        show_progress::Bool,
    )
    CertT = alg.extended_certificate ? ExtendedSolutionCertificate :
        SolutionCertificate
    return certify_impl(F, solution_candidates, p, cache, CertT, alg, exec, show_progress)
end

function certify_impl(
        F::System,
        solution_candidates::AbstractVector{<:AbstractVector{<:Number}},
        p::CertificationParameters,
        cache::CertificationCache,
        ::Type{CertT},
        alg::Certification,
        exec::Union{SerialExecutor, ThreadedExecutor},
        show_progress::Bool,
    ) where {CertT <: AbstractSolutionCertificate}
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))

    N = length(solution_candidates)
    certs = Vector{CertT}(undef, N)
    # The progress branch is taken once, so each call compiles against one
    # concrete progress type instead of a union.
    if show_progress
        certify_all!(
            certs, F, solution_candidates, p, cache, alg, exec,
            make_progress(N, "Certifying $N solutions... "),
        )
    else
        certify_all!(certs, F, solution_candidates, p, cache, alg, exec, NoProgress())
    end

    distinct_sols = DistinctSolutionCertificates(
        n; extended_certificate = (CertT === ExtendedSolutionCertificate),
    )
    duplicates_dict = Dict{Int, Vector{Int}}()
    for cert in certs
        is_certified(cert) || continue
        is_distinct, distinct_cert = add_certificate!(distinct_sols, cert)
        is_distinct && continue
        key = distinct_cert.index
        if haskey(duplicates_dict, key)
            push!(duplicates_dict[key], cert.index)
        else
            duplicates_dict[key] = [key, cert.index]
        end
    end
    duplicates = isempty(duplicates_dict) ? Vector{Int}[] : collect(values(duplicates_dict))

    return CertificationResult(certs, duplicates, instruction_sequences(F).evaluate)
end

# A quiet run takes no lock: `next_progress!` of a `NoProgress` meter is a no-op.
function certify_all!(
        certs::Vector{CertT},
        F::System,
        solution_candidates::AbstractVector{<:AbstractVector{<:Number}},
        p::CertificationParameters,
        cache::CertificationCache,
        alg::Certification,
        exec::Union{SerialExecutor, ThreadedExecutor},
        progress::Progress,
    )::Nothing where {CertT <: AbstractSolutionCertificate, Progress}
    N = length(solution_candidates)
    is_real_system = is_real(F)
    max_precision = alg.max_precision
    refine_solution = alg.refine_solution
    if ntasks(exec) > 1 && N > 1
        plock = ReentrantLock()
        nt = min(ntasks(exec), N)
        pool = cache_pool(cache_set(F, cache, nt))
        @tasks for i in 1:N
            @set ntasks = nt
            @local task_cache = take!(pool)
            certs[i] = certify_solution(
                F, solution_candidates[i], p, task_cache, i, is_real_system, CertT,
                max_precision, refine_solution,
            )
            next_progress!(progress, plock)
        end
    else
        for i in 1:N
            certs[i] = certify_solution(
                F, solution_candidates[i], p, cache, i, is_real_system, CertT,
                max_precision, refine_solution,
            )
            next_progress!(progress)
        end
    end
    return nothing
end

"""
    certify(F, X, [p], alg = Certification(); executor, show_progress, cache)

Attempt to certify that the solution candidates `X` correspond to true solutions
of the square system `F(x; p)` using interval arithmetic and the Krawczyk method.
Returns a [`CertificationResult`](@ref).

The candidates are
- every vector of a vector of solution vectors, or a single solution vector;
- the solution of every given `PathResult`, singular ones included;
- the nonsingular solutions `solutions(X)` of a `Result` or `MonodromyResult`.
  Pass `results(X)` instead to certify the singular endpoints too.

A `MonodromyResult` supplies its own parameters, so `p` is omitted for it. When
those parameters are a `LinearSubspace` `L`, what is certified is the square
system `System(slice(F, L))`, and `cache` has to be built for that system.

`p` is enclosed to `max_precision` bits, so what is certified is `F` at an
enclosure of `p`. This is a stronger statement than
`certify(fix_parameters(F, p), X)`, which certifies the substituted system, whose
coefficients are already-rounded `ComplexF64` products of `p`.

See [`Certification`](@ref) for the options. The `executor` is a
[`SerialExecutor`](@ref) or a [`ThreadedExecutor`](@ref), the default;
certificates hold Arb data, which does not cross processes.
`show_progress = true` draws a progress bar.
`cache` is a [`CertificationCache`](@ref) of the certified system, used by the
first task.

A `ResultIterator` is certified by its own method, which never holds every
certificate at once; see [`IteratorCertification`](@ref).
"""
function certify end

function certify(
        F::System,
        X,
        # Not `fix_parameters(F, p)`: substituting would round the coefficients,
        # and the enclosure has to be of `p` itself.
        p::AbstractVector,
        alg::Certification = Certification();
        executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::CertificationCache = CertificationCache(F),
    )
    cert_params = certification_parameters(F, p; prec = alg.max_precision)
    return certify_candidates(
        F, candidate_solutions(X), cert_params, cache, alg, executor, show_progress,
    )
end

# A parameter-free system takes no `p` slot at all, so the algorithm may sit
# where `p` would.
certify(
    F::System, X, alg::Certification = Certification();
    executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
    show_progress::Bool = true,
    cache::CertificationCache = CertificationCache(F),
) = certify(F, X, ComplexF64[], alg; executor, show_progress, cache)

certify(
    F::System, X::MonodromyResult, alg::Certification = Certification();
    executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
    show_progress::Bool = true,
    cache::CertificationCache = CertificationCache(certified_system(F, base_point(X))),
) = certify_at(F, solutions(X), base_point(X), alg, executor, show_progress, cache)

certified_system(F::System, ::AbstractVector) = F
certified_system(F::System, L::LinearSubspace) = System(slice(F, L))

certify_at(
    F::System, S, p::AbstractVector, alg::Certification,
    executor::Union{SerialExecutor, ThreadedExecutor}, show_progress::Bool, cache::CertificationCache,
) = certify(F, S, p, alg; executor, show_progress, cache)
certify_at(
    F::System, S, L::LinearSubspace, alg::Certification,
    executor::Union{SerialExecutor, ThreadedExecutor}, show_progress::Bool, cache::CertificationCache,
) = certify(System(slice(F, L)), S, alg; executor, show_progress, cache)

candidate_solutions(X::AbstractVector{<:AbstractVector{<:Number}}) = X
candidate_solutions(x::AbstractVector{<:Number}) = [convert(Vector{ComplexF64}, x)]
candidate_solutions(X::AbstractSolutionResult) = solutions(X)
candidate_solutions(r::PathResult) = [solution(r)]
candidate_solutions(r::AbstractVector{<:PathResult}) = solution.(r)
candidate_solutions(X) = throw(
    ArgumentError(
        "`certify` takes solution vectors, a solution vector, a `Result`, a " *
            "`MonodromyResult`, a `PathResult` or a vector of them, got $(typeof(X)).",
    ),
)

struct DistinctCertifiedSolutionsTally
    candidates::Threads.Atomic{Int}
    duplicates::Threads.Atomic{Int}
    uncertified::Threads.Atomic{Int}
end

DistinctCertifiedSolutionsTally() = DistinctCertifiedSolutionsTally(
    Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
)

"""
    DistinctCertifiedSolutions(F::System, [p], alg = Certification(); reference_point)

An accumulator of the distinct certified solutions of `F` at parameters `p`,
which a parameter-free `F` omits. Unlike [`certify`](@ref), which keeps a
certificate per candidate, this keeps only the distinct certified ones, which is
useful when merging several large solution sets into a single deduplicated set.

Every option of `alg` applies to every candidate offered through [`add_solution!`](@ref),
[`add_solutions!`](@ref) and `merge!`. `reference_point`, a random point unless
given, only decides how the stored certificates are bucketed by distance.

The distinct solutions are read with [`solutions`](@ref), [`real_solutions`](@ref)
and [`certificates`](@ref), and counted with [`ncandidates`](@ref) and its family.
Offering candidates is thread-safe.
"""
struct DistinctCertifiedSolutions{S <: System, C <: AbstractSolutionCertificate}
    system::S
    parameters::CertificationParameters
    alg::Certification
    cache::CertificationCache
    is_real_system::Bool
    access_lock::ReentrantLock
    distinct::DistinctSolutionCertificates{C}
    tally::DistinctCertifiedSolutionsTally
end

function DistinctCertifiedSolutions(
        F::System,
        p::AbstractVector = ComplexF64[],
        alg::Certification = Certification();
        reference_point::AbstractVector{ComplexF64} = randn(ComplexF64, size(F)[2]),
    )
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    length(reference_point) == n || throw(
        ArgumentError("`reference_point` must have $n entries, got $(length(reference_point))."),
    )
    cert_params = certification_parameters(F, p; prec = alg.max_precision)
    distinct = DistinctSolutionCertificates(
        convert(Vector{ComplexF64}, reference_point);
        extended_certificate = alg.extended_certificate,
    )
    return DistinctCertifiedSolutions(
        F,
        cert_params,
        alg,
        CertificationCache(F),
        is_real(F),
        ReentrantLock(),
        distinct,
        DistinctCertifiedSolutionsTally(),
    )
end

DistinctCertifiedSolutions(
    F::System, alg::Certification;
    reference_point::AbstractVector{ComplexF64} = randn(ComplexF64, size(F)[2]),
) = DistinctCertifiedSolutions(F, ComplexF64[], alg; reference_point)

Base.length(d::DistinctCertifiedSolutions) = length(d.distinct)
Base.show(io::IO, d::DistinctCertifiedSolutions) =
    print(io, "DistinctCertifiedSolutions with ", length(d), " distinct certified solutions")

function Base.show(io::IO, ::MIME"text/plain", d::DistinctCertifiedSolutions)
    println(io, "DistinctCertifiedSolutions")
    println(io, "==========================")
    return show_counts(io, d)
end

ncandidates(d::DistinctCertifiedSolutions)::Int = d.tally.candidates[]
nuncertified(d::DistinctCertifiedSolutions)::Int = d.tally.uncertified[]
ncertified(d::DistinctCertifiedSolutions)::Int = ncandidates(d) - nuncertified(d)
nduplicates(d::DistinctCertifiedSolutions)::Int = d.tally.duplicates[]
nsolutions(d::DistinctCertifiedSolutions)::Int = length(d)
nreal(d::DistinctCertifiedSolutions)::Int = count(is_real, certificates(d))

function record_add!(d::DistinctCertifiedSolutions, status::AddSolutionCode.T)
    Threads.atomic_add!(d.tally.candidates, 1)
    if status == AddSolutionCode.DUPLICATE
        Threads.atomic_add!(d.tally.duplicates, 1)
    elseif status == AddSolutionCode.NOT_CERTIFIED
        Threads.atomic_add!(d.tally.uncertified, 1)
    end
    return nothing
end

"""
    add_solution!(d::DistinctCertifiedSolutions, s, k = 0, cache = d.cache)

Certify the candidate `s` with the options of `d` and store it under the index
`k` if it is a new distinct certified solution. Returns `(status,
representative)`: `status` is an `AddSolutionCode` value, and `representative`
is the index of the stored solution `s` certified, `k` itself when `s` was
stored, or `0` when `s` was not certified. Concurrent callers certify outside
the accumulator's lock, so each passes a [`CertificationCache`](@ref) of its own.
"""
function add_solution!(
        d::DistinctCertifiedSolutions,
        s::AbstractVector{<:Number},
        k::Integer = 0,
        cache::CertificationCache = d.cache,
    )::Tuple{AddSolutionCode.T, Int}
    status, representative, cert = certify_candidate!(
        d, convert(Vector{ComplexF64}, s), cache, k,
    )
    status == AddSolutionCode.CERTIFIED_DISTINCT || return (status, representative)
    status, representative, _ = file_certificate!(d, cert, k)
    return (status, representative)
end

# Split from `add_solution!` so a caller holding its own lock can certify outside it and file
# inside it; such a caller certifies under index `0` and learns the index at filing.
function certify_candidate!(
        d::DistinctCertifiedSolutions{S, C},
        s::Vector{ComplexF64},
        cache::CertificationCache,
        k::Integer,
    ) where {S, C}
    Base.@lock d.access_lock begin
        duplicate = guaranteed_duplicate_certificate(d.distinct, s)
        if !isempty(duplicate)
            certᵢ = only(duplicate)
            record_add!(d, AddSolutionCode.DUPLICATE)
            return (AddSolutionCode.DUPLICATE, index(certᵢ), certᵢ)
        end
    end
    # Passing the concrete `C` keeps `certify_solution` from returning a `Union`.
    cert = certify_solution(
        d.system, s, d.parameters, cache, Int(k), d.is_real_system, C,
        d.alg.max_precision, d.alg.refine_solution,
    )
    if !is_certified(cert)
        record_add!(d, AddSolutionCode.NOT_CERTIFIED)
        return (AddSolutionCode.NOT_CERTIFIED, 0, cert)
    end
    return (AddSolutionCode.CERTIFIED_DISTINCT, 0, cert)
end

function file_certificate!(
        d::DistinctCertifiedSolutions{S, C}, cert::C, k::Integer,
    ) where {S, C}
    stored = index(cert) == k ? cert : with_index(cert, Int(k))
    Base.@lock d.access_lock begin
        added, certⱼ = add_certificate!(d.distinct, stored)
        record_add!(
            d, added ? AddSolutionCode.CERTIFIED_DISTINCT : AddSolutionCode.DUPLICATE,
        )
        return added ?
            (AddSolutionCode.CERTIFIED_DISTINCT, Int(k), stored) :
            (AddSolutionCode.DUPLICATE, index(certⱼ), certⱼ::C)
    end
end

"""
    certificates(d::DistinctCertifiedSolutions; only_real = false)

Return the certificates of the distinct certified solutions stored in `d`, or of
the real ones with `only_real`. `d` keeps no duplicate, so there is no
`multiple_results`.
"""
function certificates(
        d::DistinctCertifiedSolutions{S, C}; only_real::Bool = false,
    )::Vector{C} where {S, C}
    cs = all_certificates(d.distinct)
    return only_real ? filter(is_real, cs) : cs
end

"""
    merge!(dest::DistinctCertifiedSolutions, src::DistinctCertifiedSolutions)

Add every certificate stored in `src` to `dest`, keeping only the ones distinct
from what `dest` already holds, and return `dest`. Each one counts as a candidate
of `dest`. Both accumulators must store the same certificate type.
"""
function Base.merge!(
        dest::DistinctCertifiedSolutions{S₁, C},
        src::DistinctCertifiedSolutions{S₂, C},
    ) where {S₁, S₂, C}
    for cert in certificates(src)
        Base.@lock dest.access_lock begin
            added, _ = add_certificate!(dest.distinct, cert)
            record_add!(
                dest,
                added ? AddSolutionCode.CERTIFIED_DISTINCT : AddSolutionCode.DUPLICATE,
            )
        end
    end
    return dest
end

"""
    add_solutions!(d::DistinctCertifiedSolutions, S; executor, show_progress)

Offer every candidate in `S` to `d` through [`add_solution!`](@ref), under its position in
`S`, and return `d`. The `executor` is a [`SerialExecutor`](@ref) or a
[`ThreadedExecutor`](@ref), the default; `show_progress = true` draws a progress bar.
"""
function add_solutions!(
        d::DistinctCertifiedSolutions,
        S::AbstractVector{<:AbstractVector{<:Number}};
        executor::Union{SerialExecutor, ThreadedExecutor} = ThreadedExecutor(),
        show_progress::Bool = true,
    )
    if show_progress
        add_all!(
            d, S, executor, make_progress(length(S), "Certifying $(length(S)) solutions... "),
        )
    else
        add_all!(d, S, executor, NoProgress())
    end
    return d
end

function add_all!(
        d::DistinctCertifiedSolutions,
        S::AbstractVector{<:AbstractVector{<:Number}},
        exec::Union{SerialExecutor, ThreadedExecutor},
        progress::Progress,
    )::Nothing where {Progress}
    if ntasks(exec) > 1
        plock = ReentrantLock()
        @tasks for i in eachindex(S)
            @local cache = CertificationCache(d.system)
            add_solution!(d, S[i], i, cache)
            next_progress!(progress, plock)
        end
    else
        for (i, s) in enumerate(S)
            add_solution!(d, s, i)
            next_progress!(progress)
        end
    end
    return nothing
end
