# Breiding, Rose, Timme, "Certifying zeros of polynomial systems using interval
# arithmetic" (arXiv:2011.05000), and Moore's test.

abstract type AbstractSolutionCertificate end

"""
    Certification(; max_precision, refine, extended_certificate)

Options for [`certify`](@ref).

## Options

- `max_precision = 256`: largest precision, in bits, of the Arb fallback, which
  starts at 128 bits, so below 128 only the `Float64` test runs. At least `53`.
- `refine = true`: refine each solution with Newton's method before
  certifying it.
- `extended_certificate = false`: additionally store the Krawczyk operator data.

Certification carries no tracker, endgame or seed: it evaluates interval
arithmetic at given solutions rather than tracking paths.
"""
struct Certification{C <: AbstractSolutionCertificate}
    max_precision::Int
    refine::Bool
end

Base.@constprop :aggressive function Certification(;
        max_precision::Int = 256,
        refine::Bool = true,
        extended_certificate::Bool = false,
    )
    check_max_precision(max_precision)
    return extended_certificate ?
        Certification{ExtendedSolutionCertificate}(max_precision, refine) :
        Certification{SolutionCertificate}(max_precision, refine)
end

check_max_precision(max_precision::Int)::Nothing = max_precision >= 53 ? nothing :
    throw(ArgumentError("`max_precision` must be at least 53, got $max_precision."))

"""
    AddSolutionCode

The verdict on a solution offered to an accumulator of certified-distinct solutions:
`NEW` (certified, and distinct from every stored solution), `DUPLICATE`
(certified, and the same true solution as a stored one) or `INCONCLUSIVE`.
"""
@enumx AddSolutionCode::Int8 begin
    NEW
    DUPLICATE
    INCONCLUSIVE
end

"""
    CertifiedDuplicates(; max_precision = 256, refine = true)

The `duplicate_check` option of `Monodromy` that accepts a solution only if it
certifies as distinct from every solution found so far, and discards an endpoint
that certifies as neither. Available for `Monodromy` once `MonodromyHomotopy` is
loaded.

* `max_precision = 256`: largest precision, in bits, used when certifying. At
  least `53`.
* `refine = true`: refine an endpoint with Newton's method before certifying it.
"""
struct CertifiedDuplicates
    max_precision::Int
    refine::Bool
end

function CertifiedDuplicates(; max_precision::Int = 256, refine::Bool = true)
    check_max_precision(max_precision)
    return CertifiedDuplicates(max_precision, refine)
end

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
    # Empty for Float64-certified and uncertified certificates (avoiding C-heap
    # `AcbMatrix` finalizers on the Float64 fast path); length 2 (`[I, U]`) for
    # Arb-certified certificates.
    arb_boxes::Vector{AcbMatrix}
    # Populated on Float64-certified certificates; empty for Arb or uncertified.
    I_f64::Vector{IComplexF64}
    U_f64::Vector{IComplexF64}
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
    # A box inside `I`, in which the zero in `I′` is the only one.
    U::AcbMatrix
    solution::Vector{ComplexF64}
end

empty_acb() = AcbMatrix(0, 0)

"""
    solution_candidate(certificate::AbstractSolutionCertificate)

Return the provided solution candidate.
"""
solution_candidate(C::AbstractSolutionCertificate) = C.solution_candidate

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
function is_positive(C::SolutionCertificate)::Bool
    (C.certified && is_real(C)) || return false
    if !isempty(C.I_f64)
        return all(z -> real(z).lo > 0.0, C.I_f64)
    end
    I = C.arb_boxes[1]
    return all(i -> Arblib.is_positive(real(Arblib.ref(I, i, 1))), 1:size(I, 1))
end
function is_positive(C::ExtendedSolutionCertificate)::Bool
    (C.certified && is_real(C)) || return false
    I = C.I
    return all(i -> Arblib.is_positive(real(Arblib.ref(I, i, 1))), 1:size(I, 1))
end

"""
    is_positive(certificate::AbstractSolutionCertificate, i::Integer)

Return `true` if the `i`-th coordinate of the certified unique zero is real and positive.
"""
function is_positive(C::SolutionCertificate, i::Integer)::Bool
    (C.certified && is_real(C)) || return false
    if !isempty(C.I_f64)
        return real(C.I_f64[i]).lo > 0.0
    end
    return Arblib.is_positive(real(Arblib.ref(C.arb_boxes[1], i, 1)))
end
function is_positive(C::ExtendedSolutionCertificate, i::Integer)::Bool
    (C.certified && is_real(C)) || return false
    return Arblib.is_positive(real(Arblib.ref(C.I, i, 1)))
end

"""
    enclosure(certificate::AbstractSolutionCertificate)

Return the `Arblib.AcbMatrix` of complex intervals containing a unique zero.
"""
function enclosure(C::SolutionCertificate)::AcbMatrix
    require_certified(C, "enclosure")
    return isempty(C.arb_boxes) ? acb_matrix(C.I_f64) : C.arb_boxes[1]
end
function enclosure(C::ExtendedSolutionCertificate)::AcbMatrix
    require_certified(C, "enclosure")
    return C.I
end

"""
    krawczyk_enclosure(certificate::ExtendedSolutionCertificate)

Return the enclosure `I′` obtained by applying the Krawczyk operator to the
certified interval.
"""
function krawczyk_enclosure(C::ExtendedSolutionCertificate)::AcbMatrix
    require_certified(C, "krawczyk_enclosure")
    return C.I′
end

"""
    certificate_index(certificate::AbstractSolutionCertificate)

Return the position of the solution candidate this certificate was produced
from among the candidates given, or `0` when none was given.
"""
certificate_index(C::AbstractSolutionCertificate)::Int = C.index

function require_certified(C::AbstractSolutionCertificate, accessor::String)::Nothing
    C.certified || throw(
        ArgumentError("`$accessor` needs a certified certificate, and this one is not certified."),
    )
    return nothing
end

# The enclosures are shared, not copied.
with_index(C::SolutionCertificate, index::Int)::SolutionCertificate = SolutionCertificate(
    C.solution_candidate, C.certified, C.real, C.complex, index, C.prec,
    C.arb_boxes, C.I_f64, C.U_f64, C.solution,
)

# The Krawczyk image, which contains the zero, and the box it is the only zero in.
solution_enclosure(C::SolutionCertificate)::AcbMatrix =
    isempty(C.arb_boxes) ? acb_matrix(C.I_f64) : C.arb_boxes[1]
uniqueness_box(C::SolutionCertificate)::AcbMatrix =
    isempty(C.arb_boxes) ? inner_box(C.U_f64) : C.arb_boxes[2]
solution_enclosure(C::ExtendedSolutionCertificate)::AcbMatrix = C.I′
uniqueness_box(C::ExtendedSolutionCertificate)::AcbMatrix = C.U
with_index(C::ExtendedSolutionCertificate, index::Int)::ExtendedSolutionCertificate =
    ExtendedSolutionCertificate(
    C.solution_candidate, C.certified, C.real, C.complex, index, C.prec,
    C.I, C.I′, C.x̃, C.Y, C.U, C.solution,
)

"""
    precision(certificate::AbstractSolutionCertificate)

Return the maximal bit precision used to produce this certificate.
"""
Base.precision(C::AbstractSolutionCertificate)::Int = C.prec

"""
    solution(certificate::AbstractSolutionCertificate)

Return the midpoint of the certified interval as a `Vector{ComplexF64}`.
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
    print(io, "certified = ", cert.certified)
    if cert.certified
        println(io)
        println(io, "interval = [")
        for z in enclosure(cert)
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

The result of [`certify`](@ref) for multiple solution candidates. It answers
[`solutions`](@ref), [`real_solutions`](@ref), [`nsolutions`](@ref),
[`statistics`](@ref), [`certificates`](@ref) and [`clusters`](@ref).
"""
struct CertificationResult{C <: AbstractSolutionCertificate}
    # One per candidate, in the order given, the uncertified ones included.
    certificates::Vector{C}
    clusters::Vector{Vector{Int}}
    slp::InstructionSequence
end

"""
    certificates(R::CertificationResult; only_real = false)
    certificates(R::IteratorCertificationResult; only_real = false)

Return one certified [`SolutionCertificate`](@ref) per distinct certified
solution, the one of the lowest-numbered candidate, in the order of
[`clusters`](@ref). `only_real` keeps the certificates of solutions certified
real.
"""
function certificates(R::CertificationResult{C}; only_real::Bool = false)::Vector{C} where {C}
    out = C[]
    for cluster in R.clusters
        c = R.certificates[first(cluster)]
        (!only_real || is_real(c)) && push!(out, c)
    end
    return out
end

"""
    clusters(R::CertificationResult) -> Vector{Vector{Int}}
    clusters(R::IteratorCertificationResult) -> Vector{Vector{Int}}

The certified candidates grouped by the true solution they approximate, as
indices into the candidates given to [`certify`](@ref), in the order given, or for
an iterator as positions of its paths. Each
cluster is sorted, so its first index is the representative whose certificate
[`certificates`](@ref) returns, and the clusters are sorted by it. An uncertified
candidate is in no cluster.
"""
clusters(R::CertificationResult)::Vector{Vector{Int}} = map(copy, R.clusters)

"""
    nsolutions(R; only_real = false)

Return the number of distinct certified solutions of a [`CertificationResult`](@ref),
an [`IteratorCertificationResult`](@ref) or a [`DistinctCertifiedSolutions`](@ref);
with `only_real = true`, of those certified to be real. A solution not counted
then may still be real; see [`is_real`](@ref).
"""
function nsolutions(R::CertificationResult; only_real::Bool = false)::Int
    only_real && return count(is_real, certificates(R))
    return length(R.clusters)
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
        for cert in R.certificates
            show(f, cert)
            println(f)
        end
    end
    return filename
end

function squared_distance_interval(
        cert::AbstractSolutionCertificate,
        reference_point::Vector{ComplexF64},
        a::Arblib.Arf = Arblib.Arf(; prec = 53),
        b::Arblib.Arf = Arblib.Arf(; prec = 53),
    )
    if cert isa SolutionCertificate && !isempty(cert.I_f64)
        I_f64 = cert.I_f64
        n = length(reference_point)
        d = zero(Interval{Float64})
        @inbounds for i in 1:n
            yᵢ = I_f64[i]
            d +=
                sqr(real(yᵢ) - real(reference_point[i])) +
                sqr(imag(yᵢ) - imag(reference_point[i]))
        end
        return IntervalTrees.Interval(d.lo, d.hi)
    end
    I = solution_enclosure(cert)
    n = length(reference_point)
    d = zero(Interval{Float64})
    @inbounds for i in 1:n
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
# Mutable because `empty!` replaces the tree, which has no `empty!` of its own.
mutable struct DistinctSolutionCertificates{S <: AbstractSolutionCertificate}
    const reference_point::Vector{ComplexF64}
    const stored::Vector{S}
    distinct_tree::IntervalTrees.IntervalMap{Float64, Vector{S}}
    const acb_solution_candidate::AcbMatrix
    const arf_a::Arblib.Arf
    const arf_b::Arblib.Arf
end

DistinctSolutionCertificates{S}(reference_point::Vector{ComplexF64}) where {S} =
    DistinctSolutionCertificates{S}(
    reference_point, S[], IntervalTrees.IntervalMap{Float64, Vector{S}}(),
    AcbMatrix(length(reference_point), 1),
    Arblib.Arf(; prec = 53),
    Arblib.Arf(; prec = 53),
)

# Duplicates are bucketed by their distance to this point. It is generic and
# non-real, so that conjugate solutions and the orbits of a group action do not
# share a bucket, and fixed, so that the chosen representative is reproducible.
default_reference_point(n::Int)::Vector{ComplexF64} =
    randn(Random.Xoshiro(0x2b9e), ComplexF64, n)

Base.length(d::DistinctSolutionCertificates) = length(d.stored)

function Base.empty!(d::DistinctSolutionCertificates{S}) where {S}
    empty!(d.stored)
    d.distinct_tree = IntervalTrees.IntervalMap{Float64, Vector{S}}()
    return d
end

all_certificates(d::DistinctSolutionCertificates{S}) where {S} = copy(d.stored)
Base.show(io::IO, d::DistinctSolutionCertificates) =
    print(io, "DistinctSolutionCertificates with $(length(d)) certificates")

function add_certificate!(
        distinct_sols::DistinctSolutionCertificates{S},
        cert::S,
    ) where {S <: AbstractSolutionCertificate}
    d = squared_distance_interval(
        cert, distinct_sols.reference_point, distinct_sols.arf_a, distinct_sols.arf_b,
    )
    has_bucket = false
    bucket_for_d = distinct_sols.stored
    # Every match is scanned, so the representative is the lowest-numbered match
    # whatever order the tree yields them in.
    matched = false
    unresolved = false
    representative = cert
    for match in intersect(distinct_sols.distinct_tree, d)
        bucket = IntervalTrees.value(match)
        for certᵢ in bucket
            relation = solution_relation(cert, certᵢ)
            relation == SolutionRelation.DISTINCT && continue
            if relation == SolutionRelation.UNRESOLVED
                unresolved = true
                continue
            end
            if !matched || certificate_index(certᵢ) < certificate_index(representative)
                representative = certᵢ
            end
            matched = true
        end
        if first(match) == first(d) && last(match) == last(d)
            bucket_for_d = bucket
            has_bucket = true
        end
    end
    matched && return (AddSolutionCode.DUPLICATE, representative)
    unresolved && return (AddSolutionCode.INCONCLUSIVE, cert)
    if has_bucket
        push!(bucket_for_d, cert)
    else
        distinct_sols.distinct_tree[d] = S[cert]
    end
    push!(distinct_sols.stored, cert)
    return (AddSolutionCode.NEW, cert)
end

@enumx SolutionRelation::Int8 SAME DISTINCT UNRESOLVED

@inline function ic_contains(
        U::Vector{IComplexF64}, I::Vector{IComplexF64},
    )::Bool
    @inbounds for i in eachindex(U, I)
        ur, ui = real(U[i]), imag(U[i])
        ir, ii = real(I[i]), imag(I[i])
        (ur.lo <= ir.lo && ir.hi <= ur.hi && ui.lo <= ii.lo && ii.hi <= ui.hi) ||
            return false
    end
    return true
end

@inline function ic_overlaps(
        Ia::Vector{IComplexF64}, Ib::Vector{IComplexF64},
    )::Bool
    @inbounds for i in eachindex(Ia, Ib)
        ar, ai = real(Ia[i]), imag(Ia[i])
        br, bi = real(Ib[i]), imag(Ib[i])
        (ar.hi < br.lo || br.hi < ar.lo || ai.hi < bi.lo || bi.hi < ai.lo) &&
            return false
    end
    return true
end

@inline function ic_contains_point(
        U::Vector{IComplexF64}, s::AbstractVector{ComplexF64},
    )::Bool
    @inbounds for i in eachindex(U, s)
        ur, ui = real(U[i]), imag(U[i])
        sr, si = real(s[i]), imag(s[i])
        (ur.lo <= sr && sr <= ur.hi && ui.lo <= si && si <= ui.hi) || return false
    end
    return true
end

# A zero lies in both enclosures, so the zero of `b` lies in the uniqueness box of `a`
# when that box contains `b`'s enclosure, and then it is `a`'s. Disjoint enclosures
# hold different zeros. Overlap alone proves neither: two zeros can each lie in the
# other's enclosure outside the other's uniqueness box.
function solution_relation(
        a::SolutionCertificate, b::SolutionCertificate,
    )::SolutionRelation.T
    if !isempty(a.I_f64) && !isempty(b.I_f64)
        ic_contains(a.U_f64, b.I_f64) && return SolutionRelation.SAME
        ic_contains(b.U_f64, a.I_f64) && return SolutionRelation.SAME
        ic_overlaps(a.I_f64, b.I_f64) || return SolutionRelation.DISTINCT
        return SolutionRelation.UNRESOLVED
    end
    Ia = solution_enclosure(a)
    Ib = solution_enclosure(b)
    Bool(Arblib.contains(uniqueness_box(a), Ib)) && return SolutionRelation.SAME
    Bool(Arblib.contains(uniqueness_box(b), Ia)) && return SolutionRelation.SAME
    Bool(Arblib.overlaps(Ia, Ib)) || return SolutionRelation.DISTINCT
    return SolutionRelation.UNRESOLVED
end
function solution_relation(
        a::AbstractSolutionCertificate, b::AbstractSolutionCertificate,
    )::SolutionRelation.T
    Bool(Arblib.contains(uniqueness_box(a), solution_enclosure(b))) && return SolutionRelation.SAME
    Bool(Arblib.contains(uniqueness_box(b), solution_enclosure(a))) && return SolutionRelation.SAME
    Bool(Arblib.overlaps(solution_enclosure(a), solution_enclosure(b))) ||
        return SolutionRelation.DISTINCT
    return SolutionRelation.UNRESOLVED
end

# Precondition: `!isempty(distinct_sols.stored)`.
function guaranteed_duplicate_certificate(
        distinct_sols::DistinctSolutionCertificates{S},
        s::AbstractVector{ComplexF64},
    )::Tuple{Bool, S} where {S}
    d = squared_distance_interval(s, distinct_sols.reference_point)
    found = false
    best = first(distinct_sols.stored)
    assigned = false
    for match in intersect(distinct_sols.distinct_tree, d)
        for certᵢ in IntervalTrees.value(match)
            contained = if certᵢ isa SolutionCertificate && !isempty(certᵢ.U_f64)
                ic_contains_point(certᵢ.U_f64, s)
            else
                if !assigned
                    for (i, xᵢ) in enumerate(s)
                        distinct_sols.acb_solution_candidate[i] = xᵢ
                    end
                    assigned = true
                end
                Bool(Arblib.contains(uniqueness_box(certᵢ), distinct_sols.acb_solution_candidate))
            end
            contained || continue
            if !found || certificate_index(certᵢ) < certificate_index(best)
                best = certᵢ
                found = true
            end
        end
    end
    return (found, best)
end

struct CertificationParameters
    params::Vector{ComplexF64}
    interval_params::Vector{IComplexF64}
    arb_interval_params::AcbRefVector
    is_real_problem::Bool
end

function CertificationParameters(p::AbstractVector, is_real_problem::Bool; prec::Int = 256)
    arb_ip = AcbRefVector(length(p); prec = prec)
    for (i, pᵢ) in enumerate(p)
        arb_ip[i][] = pᵢ
    end
    return CertificationParameters(
        convert(Vector{ComplexF64}, p),
        convert(Vector{IComplexF64}, p),
        arb_ip,
        is_real_problem,
    )
end

# A real root of `F` at complex parameters need not be real, and neither need one at real
# parameters where a function of a parameter leaves its real domain, as `sqrt(p)` at
# `p = -2`. So realness is decided on `F` at the exact values of `p`. A function of a
# variable needs no such check: a box around a real root that crosses its branch cut
# fails to certify. An irrational parameter has no exact value and makes no root real.
function is_real_at(F::System, p::AbstractVector)::Bool
    all(pᵢ -> isreal(pᵢ) && isfinite(pᵢ) && !(pᵢ isa AbstractIrrational), p) ||
        return false
    nparameters(F) == 0 && return has_real_coefficients(expressions(F))
    values = Expression[Expression(real(pᵢ)) for pᵢ in p]
    return has_real_coefficients(subs(expressions(F), parameters(F) => values))
end

function certification_parameters(F::System, p::AbstractVector; prec::Int = 256)
    length(p) == nparameters(F) || throw(
        ArgumentError(
            "The given system expects $(nparameters(F)) parameters, got $(length(p)).",
        ),
    )
    return CertificationParameters(p, is_real_at(F, p); prec = prec)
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

const BLAS_INT = eltype(LinearAlgebra.lu!(Matrix{ComplexF64}(undef, 0, 0); check = false).ipiv)
const RUMP_MUL_MIN = 8
const LAPACK_INV_MIN = 24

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
    const ipiv::Vector{BLAS_INT}
    const u_C64::Vector{ComplexF64}
    const Δx_C64::Vector{ComplexF64}
    const r₀::Vector{IComplexF64}
    const Δx₀::Vector{IComplexF64}
    const ix̃₀::Vector{IComplexF64}
    const u_scratch::Vector{IComplexF64}
    const Jx₀::Matrix{IComplexF64}
    const M::Matrix{IComplexF64}
    const δx::Vector{IComplexF64}
    const x₀::Vector{IComplexF64}
    const x₁::Vector{IComplexF64}
    # Preallocated Float64 buffers for Rump midpoint-radius BLAS-3 interval matmul (m >= RUMP_MUL_MIN).
    const rump_Cr::Matrix{Float64}
    const rump_Ci::Matrix{Float64}
    const rump_Mr::Matrix{Float64}
    const rump_Mi::Matrix{Float64}
    const rump_Rr::Matrix{Float64}
    const rump_Ri::Matrix{Float64}
    const rump_Pr::Matrix{Float64}
    const rump_Pi::Matrix{Float64}
    # Instruction sequences + size, kept so `arb` can be built lazily.
    const seq_eval::InstructionSequence
    const seq_jac::InstructionSequence
    const m::Int
    # Arbitrary-precision fallback caches keyed by precision (lazy).
    const arb_caches::Dict{Int, AcbCertCache}
end

function CertificationCache(F::System)
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    seq_eval, seq_jac = instruction_sequences(F)
    rm = m >= RUMP_MUL_MIN ? m : 0
    return CertificationCache(
        F,
        Interpreter(Vector{IComplexF64}, seq_eval),
        Interpreter(Vector{IComplexF64}, seq_jac),
        Interpreter(Vector{ComplexF64}, seq_jac),
        NewtonCache(F),
        zeros(ComplexF64, m, m),
        zeros(ComplexF64, m, m),
        zeros(BLAS_INT, m),
        zeros(ComplexF64, m),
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
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        Matrix{Float64}(undef, rm, rm),
        seq_eval,
        seq_jac,
        m,
        Dict{Int, AcbCertCache}(),
    )
end

# Built on first use per precision, avoiding repeated constant re-enclosure when candidates
# escalate across precisions. Each `CertificationCache` belongs to a single task.
function arb_cert_cache(cache::CertificationCache, prec::Int = 128)::AcbCertCache
    return get!(cache.arb_caches, prec) do
        AcbCertCache(cache.seq_eval, cache.seq_jac, cache.m; prec = prec)
    end
end

# `ntasks` caches, one per task, since `certify_solution` mutates a cache's
# buffers. The caller's own cache is reused as the first rather than discarded.
# A cache holds the tapes of one system; one of another system of the same size would
# certify that system instead.
same_certified_system(A::System, B::System)::Bool =
    A === B || (
    expressions(A) == expressions(B) &&
        variables(A) == variables(B) &&
        parameters(A) == parameters(B)
)

function check_cache(cache::CertificationCache, F::System)::Nothing
    same_certified_system(cache.system, F) && return nothing
    throw(
        ArgumentError(
            "`cache` was built for another system; pass `CertificationCache(F)` " *
                "of the system being certified.",
        ),
    )
end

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

# Rigorous Rump midpoint-radius BLAS-3 interval matrix multiply for `M = C * B`
# without rounding-mode switches (thread-safe, zero allocations). Falls back to
# scalar `sqr_mul!` if any input or intermediate is non-finite.
function sqr_mul_rump!(
        M::Matrix{IComplexF64},
        C::Matrix{ComplexF64},
        B::Matrix{IComplexF64},
        cache::CertificationCache,
    )::Matrix{IComplexF64}
    n = size(C, 1)
    n < RUMP_MUL_MIN && return sqr_mul!(M, C, B)

    Cr = cache.rump_Cr
    Ci = cache.rump_Ci
    Mr = cache.rump_Mr
    Mi = cache.rump_Mi
    Rr = cache.rump_Rr
    Ri = cache.rump_Ri
    Pr = cache.rump_Pr
    Pi = cache.rump_Pi

    @inbounds for j in 1:n, i in 1:n
        cij = C[i, j]
        cr, ci = real(cij), imag(cij)
        bij = B[i, j]
        bre, bim = real(bij), imag(bij)
        mr, rr = mid(bre), rad(bre)
        mi, ri = mid(bim), rad(bim)
        if !(isfinite(cr) && isfinite(ci) && isfinite(mr) && isfinite(mi) && isfinite(rr) && isfinite(ri))
            return sqr_mul!(M, C, B)
        end
        Cr[i, j] = cr
        Ci[i, j] = ci
        Mr[i, j] = mr
        Mi[i, j] = mi
        Rr[i, j] = rr
        Ri[i, j] = ri
    end

    # Midpoint products: Pr ≈ Cr*Mr - Ci*Mi, Pi ≈ Cr*Mi + Ci*Mr
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Cr, Mr, 0.0, Pr)
    LinearAlgebra.BLAS.gemm!('N', 'N', -1.0, Ci, Mi, 1.0, Pr)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Cr, Mi, 0.0, Pi)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Ci, Mr, 1.0, Pi)

    # Fold midpoint roundoff γ_{2n+2} * |M| into radii (2n+2 covers any BLAS K-panel
    # or sequential beta=1.0 accumulation across both gemm! calls) and reuse Mr/Mi.
    u = 0.5 * eps(Float64)
    twonp2u = Float64(2 * n + 2) * u
    γ = nextfloat(twonp2u / (1.0 - twonp2u))
    @inbounds for j in 1:n, i in 1:n
        Cr[i, j] = abs(Cr[i, j])
        Ci[i, j] = abs(Ci[i, j])
        Rr[i, j] = nextfloat(Rr[i, j] + nextfloat(γ * abs(Mr[i, j])))
        Ri[i, j] = nextfloat(Ri[i, j] + nextfloat(γ * abs(Mi[i, j])))
    end

    # Radius products: Er = |Cr|*Sr + |Ci|*Si (into Mr), Ei = |Cr|*Si + |Ci|*Sr (into Mi)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Cr, Rr, 0.0, Mr)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Ci, Ri, 1.0, Mr)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Cr, Ri, 0.0, Mi)
    LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, Ci, Rr, 1.0, Mi)

    # Inflate by (1 - γ_{2n+2})^{-1} and gradual-underflow slack so round-to-nearest Er/Ei is an upper bound.
    ϕ = nextfloat(1.0 + 2.0 * twonp2u)
    uf = Float64(4 * n + 8) * floatmin(Float64)
    @inbounds for j in 1:n, i in 1:n
        pr = Pr[i, j]
        pi = Pi[i, j]
        er = nextfloat(ϕ * Mr[i, j] + uf)
        ei = nextfloat(ϕ * Mi[i, j] + uf)
        lo_r = prevfloat(pr - er)
        hi_r = nextfloat(pr + er)
        lo_i = prevfloat(pi - ei)
        hi_i = nextfloat(pi + ei)
        if !(isfinite(lo_r) && isfinite(hi_r) && isfinite(lo_i) && isfinite(hi_i))
            return sqr_mul!(M, C, B)
        end
        M[i, j] = IComplexF64(Interval(lo_r, hi_r), Interval(lo_i, hi_i))
    end
    return M
end

# The Float64 Krawczyk test of the ε-inflated box `x₀` around `x̃₀` with preconditioner
# `C`, for the host and for one device lane. The caller supplies the interval
# enclosures `enclose_residual!(r₀, x̃₀)` of `F(x̃₀)` and `enclose_jacobian!(J_x₀, x₀)`
# of `J(x₀)`, and the interval product `precondition!(M, C, J_x₀)`. Returns
# `(certified, is_real)`; `x₁` and `x₀` hold the boxes.
@inline function krawczyk_test!(
        enclose_residual!::R, enclose_jacobian!::JF, precondition!::P,
        x₁::AbstractVector{IComplexF64}, x₀::AbstractVector{IComplexF64},
        Δx₀::AbstractVector{IComplexF64}, r₀::AbstractVector{IComplexF64},
        δx::AbstractVector{IComplexF64}, J_x₀::AbstractMatrix{IComplexF64},
        M::AbstractMatrix{IComplexF64},
        x̃₀::AbstractVector{ComplexF64}, C::AbstractMatrix{ComplexF64},
    )::Tuple{Bool, Bool} where {R, JF, P}
    # With bounded `r₀`, `x₀` and `J(x₀)` no endpoint below is NaN, so no decision
    # depends on how a device backend's `min` and `max` treat NaN. An unbounded one
    # fails the test anyway.
    enclose_residual!(r₀, x̃₀)
    all(isbounded, r₀) || return (false, false)
    sqr_mul!(Δx₀, C, r₀)

    # ε-inflation with a per-coordinate εᵢ (matches the weighted-norm strategy).
    @inbounds for i in eachindex(x₀, x̃₀)
        x̃₀_i = x̃₀[i]
        εᵢ = 512 * max(mag(Δx₀[i]), eps())
        x₀[i] = complex(
            Interval(real(x̃₀_i) - εᵢ, real(x̃₀_i) + εᵢ),
            Interval(imag(x̃₀_i) - εᵢ, imag(x̃₀_i) + εᵢ),
        )
    end
    all(isbounded, x₀) || return (false, false)

    enclose_jacobian!(J_x₀, x₀)
    all(isbounded, J_x₀) || return (false, false)

    # x₁ = (x̃₀ - Δx₀) - (C * J(x₀) - I) * (x₀ - x̃₀)
    precondition!(M, C, J_x₀)
    @inbounds for i in axes(M, 1)
        M[i, i] -= 1
    end
    # Necessary condition ‖M‖ < 1/√2, lower-bounded by 0.7071.
    inf_norm_bound(M) < 0.7071 || return (false, false)
    @inbounds for i in eachindex(δx, x₀, x̃₀)
        δx[i] = x₀[i] - x̃₀[i]
    end
    sqr_mul!(x₁, M, δx)
    @inbounds for i in eachindex(x₁, x̃₀, Δx₀)
        x₁[i] = (x̃₀[i] - Δx₀[i]) - x₁[i]
    end
    all2(isinterior, x₁, x₀) || return (false, false)
    return (true, all2((a, b) -> isinterior(conj(a), b), x₁, x₀))
end

function ε_inflation_krawczyk(
        x̃₀::AbstractVector,
        p::CertificationParameters,
        C::Matrix{ComplexF64},
        cert_cache::CertificationCache,
    )
    ix̃₀ = cert_cache.ix̃₀
    ip = complexF64_interval_params(p)
    enclose_residual! = (r₀, x) -> begin
        @inbounds for i in eachindex(ix̃₀, x)
            ix̃₀[i] = IComplexF64(x[i])
        end
        execute!(r₀, cert_cache.eval_interpreter_F64, ix̃₀, ip)
    end
    enclose_jacobian! =
        (J_x₀, x₀) -> execute!(cert_cache.u_scratch, J_x₀, cert_cache.jac_interpreter_F64, x₀, ip)
    precondition! = (M, C, J_x₀) -> sqr_mul_rump!(M, C, J_x₀, cert_cache)
    x₁ = cert_cache.x₁
    x₀ = cert_cache.x₀
    certified, is_real = krawczyk_test!(
        enclose_residual!, enclose_jacobian!, precondition!,
        x₁, x₀, cert_cache.Δx₀, cert_cache.r₀, cert_cache.δx, cert_cache.Jx₀, cert_cache.M,
        x̃₀, C,
    )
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
    sol = ComplexF64[mid(xi) for xi in x₁]
    return SolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, 53,
        AcbMatrix[], copy(x₁), copy(x₀), sol,
    )
end
function float64_certificate(
        ::Type{ExtendedSolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        x₀::Vector{IComplexF64}, x₁::Vector{IComplexF64}, x̃₀::AbstractVector,
        C::Matrix{ComplexF64},
    )
    sol = ComplexF64[mid(xi) for xi in x₁]
    return ExtendedSolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, 53,
        acb_matrix(x₀), acb_matrix(x₁),
        AcbMatrix(x̃₀; prec = 53), AcbMatrix(C; prec = 53), inner_box(x₀), sol,
    )
end

# Uniqueness is proven for the Float64 box `x₀` itself, and a ball around its midpoint
# with the half-width rounded up would reach outside it. The ball stored instead has its
# radius cut below the smaller distance from the midpoint to an end, with room for the
# upward rounding of the radius to `Mag`.
function inner_box(x::Vector{IComplexF64})::AcbMatrix
    U = AcbMatrix(length(x), 1; prec = 53)
    for (i, xᵢ) in enumerate(x)
        z = Arblib.ref(U, i, 1)
        set_inner!(Arblib.realref(z), real(xᵢ))
        set_inner!(Arblib.imagref(z), imag(xᵢ))
    end
    return U
end

function set_inner!(b::ArbRef, x::Interval{Float64})::ArbRef
    m = mid(x)
    distance = min(m - x.lo, x.hi - m)
    Arblib.midref(b)[] = m
    Arblib.radref(b)[] = max(0.0, prevfloat(distance) * (1 - 2.0^-20))
    return b
end

# `x̃₀_ref` and `C_ref` are copied into an `AcbMatrix` only for the extended variant.
function arb_certificate(
        ::Type{SolutionCertificate},
        candidate::Vector{ComplexF64}, is_real::Bool, is_complex_sol::Bool, index::Int,
        prec::Int, x₀::AcbMatrix, x₁::AcbMatrix,
        x̃₀_ref::AcbRefMatrix, C_ref::AcbRefMatrix, sol::Vector{ComplexF64},
    )
    return SolutionCertificate(
        candidate, true, is_real, is_complex_sol, index, prec,
        AcbMatrix[x₁, x₀], IComplexF64[], IComplexF64[], sol,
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
        x₀, x₁, AcbMatrix(x̃₀_ref), AcbMatrix(C_ref), x₀, sol,
    )
end

uncertified_certificate(::Type{SolutionCertificate}, candidate::Vector{ComplexF64}, index::Int, prec::Int) =
    SolutionCertificate(
    candidate, false, false, false, index, prec,
    AcbMatrix[], IComplexF64[], IComplexF64[], ComplexF64[],
)
uncertified_certificate(::Type{ExtendedSolutionCertificate}, candidate::Vector{ComplexF64}, index::Int, prec::Int) =
    ExtendedSolutionCertificate(
    candidate, false, false, false, index, prec,
    empty_acb(), empty_acb(), empty_acb(), empty_acb(), empty_acb(), ComplexF64[],
)

@inline complex_inf_mag(z::ComplexF64)::Float64 = max(abs(real(z)), abs(imag(z)))

# Allocation-free LU inversion of `J` (overwritten in place with its LU factors) into `C`.
# Uses LAPACK `getrf!` + BLAS-3 `ldiv!(LU, I)` for `n >= LAPACK_INV_MIN`, and the unblocked
# `lu_factor!` for smaller `n`. Returns `false` on a zero or non-finite pivot/entry.
function invert_preconditioner!(
        C::Matrix{ComplexF64}, J::Matrix{ComplexF64}, ipiv::Vector{BLAS_INT},
    )::Bool
    n = size(J, 1)
    if n >= LAPACK_INV_MIN
        @inbounds for j in 1:n, i in 1:n
            isfinite(J[i, j]) || return false
        end
        _, _, info = LinearAlgebra.LAPACK.getrf!(J, ipiv; check = false)
        info == 0 || return false
        fill!(C, zero(ComplexF64))
        @inbounds for i in 1:n
            C[i, i] = one(ComplexF64)
        end
        LinearAlgebra.ldiv!(LinearAlgebra.LU(J, ipiv, info), C)
        @inbounds for j in 1:n, i in 1:n
            isfinite(C[i, j]) || return false
        end
        return true
    end
    return lu_factor!(J, ipiv) && lu_inverse!(C, J, ipiv)
end

# Unblocked partial-pivoting LU of `J` in place, for one host matrix or one device lane.
# Returns `false` on a zero or non-finite pivot.
@inline function lu_factor!(J::AbstractMatrix{ComplexF64}, ipiv::AbstractVector)::Bool
    n = size(J, 1)
    @inbounds for k in 1:n
        kp = k
        amax = complex_inf_mag(J[k, k])
        for i in (k + 1):n
            absi = complex_inf_mag(J[i, k])
            if isnan(absi)
                return false
            elseif absi > amax
                kp = i
                amax = absi
            end
        end
        (iszero(amax) || !isfinite(amax)) && return false
        ipiv[k] = kp
        if k != kp
            for col in 1:n
                J[k, col], J[kp, col] = J[kp, col], J[k, col]
            end
        end
        inv_piv = inv(J[k, k])
        isfinite(inv_piv) || return false
        for i in (k + 1):n
            J[i, k] *= inv_piv
        end
        for col in (k + 1):n
            J_kcol = J[k, col]
            for i in (k + 1):n
                J[i, col] -= J[i, k] * J_kcol
            end
        end
    end
    return true
end

# Solves `J x = b` in place on `b` with the factors of `lu_factor!`. Returns `false` on a
# non-finite entry of `x`.
@inline function lu_solve!(
        b::AbstractVector{ComplexF64}, LU::AbstractMatrix{ComplexF64}, ipiv::AbstractVector,
    )::Bool
    n = length(b)
    @inbounds begin
        for k in 1:n
            kp = ipiv[k]
            if kp != k
                b[k], b[kp] = b[kp], b[k]
            end
        end
        for j in 1:n
            bj = b[j]
            iszero(bj) && continue
            for i in (j + 1):n
                b[i] -= LU[i, j] * bj
            end
        end
        for j in n:-1:1
            bj = b[j] / LU[j, j]
            isfinite(bj) || return false
            b[j] = bj
            for i in 1:(j - 1)
                b[i] -= LU[i, j] * bj
            end
        end
    end
    return true
end

@inline function lu_inverse!(
        C::AbstractMatrix{ComplexF64}, LU::AbstractMatrix{ComplexF64}, ipiv::AbstractVector,
    )::Bool
    @inbounds for col in axes(C, 2)
        c = view(C, :, col)
        fill!(c, zero(ComplexF64))
        c[col] = one(ComplexF64)
        lu_solve!(c, LU, ipiv) || return false
    end
    return true
end

function vec_inf_norm(v::AbstractVector{ComplexF64})::Float64
    m = 0.0
    @inbounds for z in v
        a = abs(z)
        if isnan(a)
            return a
        elseif a > m
            m = a
        end
    end
    return m
end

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
        refine::Bool,
        start_precision::Int,
    ) where {CertT <: AbstractSolutionCertificate}
    candidate = convert(Vector{ComplexF64}, solution_candidate)
    params_c64 = complexF64_params(cert_params)
    C = cert_cache.C_C64

    # Fast path for already-converged roots (e.g. from `solve`): check one Float64 Newton
    # step using the preconditioner `C` we need anyway, and certify directly if converged.
    if refine && start_precision <= 53
        execute!(cert_cache.u_C64, cert_cache.J_C64, cert_cache.jac_interpreter_C64, candidate, params_c64)
        if invert_preconditioner!(C, cert_cache.J_C64, cert_cache.ipiv)
            LinearAlgebra.mul!(cert_cache.Δx_C64, C, cert_cache.u_C64)
            norm_Δ = vec_inf_norm(cert_cache.Δx_C64)
            norm_x = vec_inf_norm(candidate)
            if isfinite(norm_Δ) && norm_Δ <= 8 * eps() * max(1.0, norm_x)
                certified, x₁, x₀, is_real = ε_inflation_krawczyk(candidate, cert_params, C, cert_cache)
                is_real_system || (is_real = false)
                if certified
                    is_complex_sol = any(xi -> !(0.0 in imag(xi)), x₁)
                    is_complex_sol && (is_real = false)
                    # If a real system has a straddling box where reality is undecided, refine
                    # before accepting so tiny imaginary noise does not drop `is_real`.
                    if !is_real_system || is_real || is_complex_sol
                        return float64_certificate(
                            CertT, candidate, is_real, is_complex_sol, index, x₀, x₁, candidate, C,
                        )
                    end
                end
            end
        end
    end

    # Refine to machine precision on the cache's own copy of `F`, so concurrent
    # certification tasks never share tape state.
    if refine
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
    # A numerically singular Jacobian (an exact zero pivot past condition 1/eps) makes the
    # candidate uncertifiable rather than an error.
    invert_preconditioner!(C, cert_cache.J_C64, cert_cache.ipiv) ||
        return uncertified_certificate(CertT, candidate, index, 53)

    if start_precision <= 53
        certified, x₁, x₀, is_real = ε_inflation_krawczyk(x̃₀, cert_params, C, cert_cache)
        is_real_system || (is_real = false)

        if certified
            is_complex_sol = any(xi -> !(0.0 in imag(xi)), x₁)
            is_complex_sol && (is_real = false)
            return float64_certificate(
                CertT, candidate, is_real, is_complex_sol, index, x₀, x₁, x̃₀, C,
            )
        end
    end

    # The Arb fallback starts at 128 bits or `start_precision`, which a lower
    # `max_precision` rules out.
    arb_precision = max(128, start_precision)
    max_precision < arb_precision && return uncertified_certificate(CertT, candidate, index, 53)
    return extended_prec_certify_solution(
        F, candidate, x̃₀, C, cert_params, cert_cache, index, is_real_system, CertT,
        max_precision, arb_precision, refine,
    )
end

# Overlapping enclosures that prove neither one zero nor two are decided again by a
# certificate above `cert`'s precision, whose tighter enclosure can separate the zeros
# or place one in the other's uniqueness box. `add` files a certificate and `recertify`
# certifies `cert`'s candidate at a given precision; past `max_precision` the overlap
# stays undecided and the candidate uncertified, at the last precision tried.
function add_refining!(
        add::Add, recertify::Recertify, cert::C, max_precision::Int,
    ) where {Add, Recertify, C <: AbstractSolutionCertificate}
    code, representative = add(cert)
    while code == AddSolutionCode.INCONCLUSIVE
        prec = max(128, precision(cert) + 64)
        prec > max_precision && break
        cert = recertify(cert, prec)
        cert.certified || break
        code, representative = add(cert)
    end
    return (code, representative, cert)
end

function certify_candidates(
        F::System,
        solution_candidates::AbstractVector{<:AbstractVector{<:Number}},
        p::CertificationParameters,
        cache::CertificationCache,
        alg::Certification{CertT},
        exec::Union{SerialExecutor, ThreadedExecutor, GPUExecutor},
        show_progress::Bool,
    ) where {CertT <: AbstractSolutionCertificate}
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    check_cache(cache, F)

    N = length(solution_candidates)
    candidates = solution_candidates isa Vector{Vector{ComplexF64}} ?
        solution_candidates :
        Vector{ComplexF64}[convert(Vector{ComplexF64}, s) for s in solution_candidates]
    certs = Vector{CertT}(undef, N)
    # The progress branch is taken once, so each call compiles against one
    # concrete progress type instead of a union.
    if show_progress
        certify_all!(
            certs, F, candidates, p, cache, alg, exec,
            make_progress(N, "Certifying $N solutions... "),
        )
    else
        certify_all!(certs, F, candidates, p, cache, alg, exec, NoProgress())
    end

    distinct_sols = DistinctSolutionCertificates{CertT}(default_reference_point(n))
    # Filed in index order, so a representative is the lowest index of its cluster
    # and the clusters come out sorted by it.
    clusters = Vector{Int}[]
    cluster_of_representative = Dict{Int, Int}()
    for (i, cert₀) in enumerate(certs)
        cert₀.certified || continue
        code, distinct_cert, cert = add_refining!(
            c -> add_certificate!(distinct_sols, c),
            (c, prec) -> certify_solution(
                F, solution_candidate(c), p, cache, c.index, p.is_real_problem, CertT,
                alg.max_precision, alg.refine, prec,
            ),
            cert₀, alg.max_precision,
        )
        certs[i] = cert
        if code == AddSolutionCode.NEW
            push!(clusters, [cert.index])
            cluster_of_representative[cert.index] = length(clusters)
        elseif code == AddSolutionCode.DUPLICATE
            push!(clusters[cluster_of_representative[distinct_cert.index]], cert.index)
        else
            certs[i] = uncertified_certificate(
                CertT, cert.solution_candidate, cert.index, cert.prec,
            )
        end
    end

    return CertificationResult(certs, clusters, instruction_sequences(F).evaluate)
end

struct CertifySolutionsWork{CertT <: AbstractSolutionCertificate} <: PathWork{CertT}
    system::System
    candidates::Vector{Vector{ComplexF64}}
    params::CertificationParameters
    is_real_system::Bool
    max_precision::Int
    refine::Bool
end

path_worker(w::CertifySolutionsWork)::CertificationCache = CertificationCache(w.system)

function (w::CertifySolutionsWork{CertT})(cache::CertificationCache, i::Int)::CertT where {CertT}
    return certify_solution(
        w.system, w.candidates[i], w.params, cache, i, w.is_real_system, CertT,
        w.max_precision, w.refine, 53,
    )
end

function certify_all!(
        certs::Vector{CertT},
        F::System,
        candidates::Vector{Vector{ComplexF64}},
        p::CertificationParameters,
        cache::CertificationCache,
        alg::Certification{CertT},
        exec::Union{SerialExecutor, ThreadedExecutor},
        progress::Progress,
    )::Nothing where {CertT <: AbstractSolutionCertificate, Progress}
    N = length(candidates)
    N == 0 && return nothing
    work = CertifySolutionsWork{CertT}(
        F, candidates, p, p.is_real_problem, alg.max_precision, alg.refine,
    )
    pool = WorkerPool(CertificationCache[cache])
    copyto!(certs, map_paths(exec, pool, work, 1:N; progress))
    return nothing
end

"""
    certify(F::System, X, [p], alg = Certification(); executor, show_progress, cache)
    certify(S::SlicedSystem, X, [p], alg = Certification(); executor, show_progress, cache)
    certify(R::MonodromyResult, alg = Certification(); executor, show_progress, cache)

Attempt to certify that the solution candidates `X` correspond to true solutions
of the square system `F(x; p)` (or the symbolic system `System(S)` of a
`SlicedSystem`) using interval arithmetic and the Krawczyk method.
Returns a [`CertificationResult`](@ref).

The candidates are
- every vector of a vector of solution vectors, or a single solution vector;
- the solution of every given `PathResult`, singular ones included;
- the nonsingular solutions `solutions(X)` of a `Result`, or of a `MonodromyResult`
  over a parameter base without an affine chart, which supplies `p` as its base
  point. Pass `results(X; singularity = Singularity.ANY)` instead to certify the
  singular endpoints too.

A `MonodromyResult` over a subspace, or on an affine chart, is certified with
`certify(R)`, which certifies its nonsingular solutions as solutions of the square
system they solve (`system(R)` at `base_point(R)`, sliced by `base_point(R)` and on
`HomotopyContinuationCore.chart(R)` when the run drew one); passing such a result to
`certify(F, R)` is an `ArgumentError`.

`p` is enclosed to `max_precision` bits, so what is certified is `F` at an
enclosure of `p`. This is a stronger statement than
`certify(fix_parameters(F, p), X)`, which certifies the substituted system, whose
coefficients are already-rounded `ComplexF64` products of `p`.

See [`Certification`](@ref) for the options. The `executor` is a
[`SerialExecutor`](@ref), a [`ThreadedExecutor`](@ref) (the default), or a
[`GPUExecutor`](@ref) (which runs the `Float64` Krawczyk pass of a system of arithmetic
operations on device and falls back to its CPU executor for any uncertified candidates,
and for every candidate of a system with other functions such as `sin` or `sqrt`, whose
device math libraries have no rigorous error bound);
certificates hold Arb data, which does not cross processes, so a
`DistributedExecutor` is an `ArgumentError`.
`show_progress = true` draws a progress bar.
`cache` is a [`CertificationCache`](@ref) of `F` (or of the certified system of `R`),
used by the first task.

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
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::CertificationCache = CertificationCache(F),
    )
    check_cache(cache, F)
    exec = local_executor(executor)
    cert_params = certification_parameters(F, p; prec = alg.max_precision)
    return certify_candidates(
        F, candidate_solutions(X), cert_params, cache, alg, exec, show_progress,
    )
end

# A parameter-free system takes no `p` slot at all, so the algorithm may sit
# where `p` would.
certify(
    F::System, X, alg::Certification = Certification();
    executor::AbstractExecutor = ThreadedExecutor(),
    show_progress::Bool = true,
    cache::CertificationCache = CertificationCache(F),
) = certify(F, X, ComplexF64[], alg; executor, show_progress, cache)

struct DefaultCertificationCache end

function certify(
        S::SlicedSystem,
        X,
        p::AbstractVector,
        alg::Certification = Certification();
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::Union{CertificationCache, DefaultCertificationCache} = DefaultCertificationCache(),
    )
    F = System(S)
    resolved_cache = cache isa DefaultCertificationCache ? CertificationCache(F) : cache
    return certify(F, X, p, alg; executor, show_progress, cache = resolved_cache)
end

function certify(
        S::SlicedSystem,
        X,
        alg::Certification = Certification();
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::Union{CertificationCache, DefaultCertificationCache} = DefaultCertificationCache(),
    )
    F = System(S)
    resolved_cache = cache isa DefaultCertificationCache ? CertificationCache(F) : cache
    return certify(F, X, ComplexF64[], alg; executor, show_progress, cache = resolved_cache)
end

# Certificates hold Arb data, which does not cross processes.
local_executor(exec::Union{SerialExecutor, ThreadedExecutor, GPUExecutor}) = exec
local_executor(exec::AbstractExecutor) = throw(
    ArgumentError(
        "certification runs on a `SerialExecutor`, a `ThreadedExecutor`, or a " *
            "`GPUExecutor`, not a $(nameof(typeof(exec))): certificates hold Arb data, " *
            "which does not cross processes.",
    ),
)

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
    largest_index::Threads.Atomic{Int}
end

DistinctCertifiedSolutionsTally() = DistinctCertifiedSolutionsTally(
    Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
    Threads.Atomic{Int}(0),
)

"""
    DistinctCertifiedSolutions(F::System, [p], alg = Certification())

An accumulator of the distinct certified solutions of `F` at parameters `p`,
which a parameter-free `F` omits. Unlike [`certify`](@ref), which keeps a
certificate per candidate, this keeps only the distinct certified ones, which is
useful when merging several large solution sets into a single deduplicated set.

Every option of `alg` applies to every candidate offered through [`add_solution!`](@ref),
[`add_solutions!`](@ref) and `merge!`. Each stored certificate carries an index, its
[`certificate_index`](@ref); the next index of `d` is one more than the largest
index it has seen.

The distinct solutions are read with [`solutions`](@ref), [`real_solutions`](@ref)
and [`certificates`](@ref), and counted with [`nsolutions`](@ref) and [`statistics`](@ref).
Offering candidates is thread-safe.
"""
struct DistinctCertifiedSolutions{S <: System, C <: AbstractSolutionCertificate}
    system::S
    parameters::CertificationParameters
    alg::Certification{C}
    cache::CertificationCache
    is_real_system::Bool
    access_lock::ReentrantLock
    distinct::DistinctSolutionCertificates{C}
    tally::DistinctCertifiedSolutionsTally
end

function DistinctCertifiedSolutions(
        F::System,
        p::AbstractVector = ComplexF64[],
        alg::Certification{C} = Certification(),
    ) where {C}
    m, n = size(F)
    m == n || throw(ArgumentError("We can only certify solutions to square systems."))
    cert_params = certification_parameters(F, p; prec = alg.max_precision)
    return DistinctCertifiedSolutions(
        F,
        cert_params,
        alg,
        CertificationCache(F),
        cert_params.is_real_problem,
        ReentrantLock(),
        DistinctSolutionCertificates{C}(default_reference_point(n)),
        DistinctCertifiedSolutionsTally(),
    )
end

DistinctCertifiedSolutions(F::System, alg::Certification) =
    DistinctCertifiedSolutions(F, ComplexF64[], alg)

Base.length(d::DistinctCertifiedSolutions) = length(d.distinct)
Base.show(io::IO, d::DistinctCertifiedSolutions) =
    print(io, "DistinctCertifiedSolutions with ", length(d), " distinct certified solutions")

function Base.show(io::IO, ::MIME"text/plain", d::DistinctCertifiedSolutions)
    println(io, "DistinctCertifiedSolutions")
    println(io, "==========================")
    return show_counts(io, d)
end

nsolutions(d::DistinctCertifiedSolutions; only_real::Bool = false)::Int =
    only_real ? count(is_real, certificates(d)) : length(d)

"""
    empty!(d::DistinctCertifiedSolutions)

Remove every stored certificate from `d` and reset its [`statistics`](@ref) and its
next index, keeping its system, parameters and options, and return `d`.
"""
function Base.empty!(d::DistinctCertifiedSolutions)
    Base.@lock d.access_lock begin
        empty!(d.distinct)
        d.tally.candidates[] = 0
        d.tally.duplicates[] = 0
        d.tally.uncertified[] = 0
        d.tally.largest_index[] = 0
    end
    return d
end

function record_add!(d::DistinctCertifiedSolutions, status::AddSolutionCode.T)
    Threads.atomic_add!(d.tally.candidates, 1)
    if status == AddSolutionCode.DUPLICATE
        Threads.atomic_add!(d.tally.duplicates, 1)
    elseif status == AddSolutionCode.INCONCLUSIVE
        Threads.atomic_add!(d.tally.uncertified, 1)
    end
    return nothing
end

# Reserves `n` consecutive indices after the largest one seen and returns the first.
reserve_indices!(d::DistinctCertifiedSolutions, n::Int)::Int =
    Threads.atomic_add!(d.tally.largest_index, n) + 1

"""
    add_solution!(d::DistinctCertifiedSolutions, s, k = next index; cache = d.cache)

Certify the candidate `s` with the options of `d` and store it under the index `k`
if it is a new distinct certified solution. `k` defaults to the next index of `d`,
one more than the largest index it has seen, so concurrent calls with the default
get indices in the order they arrive.

Returns `(code, representative)`: `code` is an [`AddSolutionCode`](@ref) value, and
`representative` is the index of the stored certificate `s` matched or was filed
as, the lowest one if several match, and `0` with `AddSolutionCode.INCONCLUSIVE`.
Concurrent callers certify outside the accumulator's lock, so each passes a
[`CertificationCache`](@ref) of its own.
"""
function add_solution!(
        d::DistinctCertifiedSolutions,
        s::AbstractVector{<:Number},
        k::Integer = reserve_indices!(d, 1);
        cache::CertificationCache = d.cache,
    )::Tuple{AddSolutionCode.T, Int}
    k >= 1 || throw(ArgumentError("a solution index must be at least 1, got $k."))
    check_cache(cache, d.system)
    Threads.atomic_max!(d.tally.largest_index, Int(k))
    return offer!(d, convert(Vector{ComplexF64}, s), Int(k), cache)
end

function offer!(
        d::DistinctCertifiedSolutions, s::Vector{ComplexF64}, k::Int,
        cache::CertificationCache,
    )::Tuple{AddSolutionCode.T, Int}
    status, representative, cert = certify_candidate!(d, s, cache, k)
    status == AddSolutionCode.NEW || return (status, representative)
    status, representative, _ = file_certificate!(d, cert, k, cache)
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
        if !isempty(d.distinct.stored)
            found, certᵢ = guaranteed_duplicate_certificate(d.distinct, s)
            if found
                record_add!(d, AddSolutionCode.DUPLICATE)
                return (AddSolutionCode.DUPLICATE, certificate_index(certᵢ), certᵢ)
            end
        end
    end
    cert = certify_against(d, s, cache, k)
    if !cert.certified
        record_add!(d, AddSolutionCode.INCONCLUSIVE)
        return (AddSolutionCode.INCONCLUSIVE, 0, cert)
    end
    return (AddSolutionCode.NEW, 0, cert)
end

# Passing the concrete `C` keeps `certify_solution` from returning a `Union`.
certify_against(
    d::DistinctCertifiedSolutions{S, C}, s::Vector{ComplexF64},
    cache::CertificationCache, k::Integer, start_precision::Int = 53,
) where {S, C} = certify_solution(
    d.system, s, d.parameters, cache, Int(k), d.is_real_system, C,
    d.alg.max_precision, d.alg.refine, start_precision,
)

# Filing takes the lock; refining an undecided overlap runs outside it.
function file_certificate!(
        d::DistinctCertifiedSolutions{S, C}, cert::C, k::Integer,
        cache::CertificationCache,
    ) where {S, C}
    stored = certificate_index(cert) == k ? cert : with_index(cert, Int(k))
    code, certⱼ, stored = add_refining!(
        c -> Base.@lock(d.access_lock, add_certificate!(d.distinct, c)),
        (c, prec) -> certify_against(d, solution_candidate(c), cache, k, prec),
        stored, d.alg.max_precision,
    )
    record_add!(d, code)
    code == AddSolutionCode.NEW && return (code, Int(k), stored)
    code == AddSolutionCode.DUPLICATE && return (code, certificate_index(certⱼ), certⱼ)
    return (code, 0, stored)
end

worker_certification_cache(d::DistinctCertifiedSolutions)::CertificationCache =
    CertificationCache(d.system)

prepare_distinct_candidate!(
    d::DistinctCertifiedSolutions, x::Vector{ComplexF64},
    cache::CertificationCache = d.cache,
) = certify_candidate!(d, x, cache, 0)

function file_distinct_candidate!(
        d::DistinctCertifiedSolutions{S, C}, status::AddSolutionCode.T,
        representative::Int, cert::C, index::Int,
    ) where {S, C}
    if status == AddSolutionCode.DUPLICATE
        return (AddSolutionCode.DUPLICATE, representative, cert)
    end
    # A certificate filed by an earlier job after this worker certified may already
    # enclose this candidate; checking before branching on INCONCLUSIVE vs NEW keeps
    # verdicts and precision refinement identical to serial admission.
    s = solution_candidate(cert)
    found, certᵢ = Base.@lock d.access_lock begin
        isempty(d.distinct.stored) ? (false, cert) :
            guaranteed_duplicate_certificate(d.distinct, s)
    end
    found && return (AddSolutionCode.DUPLICATE, certificate_index(certᵢ), certᵢ)
    status == AddSolutionCode.INCONCLUSIVE &&
        return (AddSolutionCode.INCONCLUSIVE, 0, cert)
    Threads.atomic_max!(d.tally.largest_index, index)
    return file_certificate!(d, cert, index, d.cache)
end

# Measured at the certified midpoint by one Newton update, which is discarded so the
# point stays the midpoint of the proven enclosure.
function certified_endpoint_diagnostics(
        d::DistinctCertifiedSolutions, midpoint::Vector{ComplexF64},
    )::@NamedTuple{accuracy::Float64, residual::Float64, condition_jacobian::Float64}
    nc = d.cache.newton_cache
    step = newton(
        nc, midpoint, complexF64_params(d.parameters);
        atol = 0.0, rtol = 0.0, max_iters = 1,
    )
    return (;
        accuracy = accuracy(step),
        residual = residual(step),
        condition_jacobian = LinearAlgebra.cond(nc),
    )
end

# The decision `offer!` reaches for `s`, given the certificate it would compute, so
# that certificates computed concurrently file exactly as a serial run files them.
function file_offered!(
        d::DistinctCertifiedSolutions{S, C}, s::Vector{ComplexF64}, cert::C, k::Int,
        cache::CertificationCache,
    ) where {S, C}
    known = Base.@lock d.access_lock (
        !isempty(d.distinct.stored) && first(guaranteed_duplicate_certificate(d.distinct, s))
    )
    if known
        record_add!(d, AddSolutionCode.DUPLICATE)
    elseif !cert.certified
        record_add!(d, AddSolutionCode.INCONCLUSIVE)
    else
        file_certificate!(d, cert, k, cache)
    end
    return nothing
end

"""
    certificates(d::DistinctCertifiedSolutions; only_real = false)

Return the certificates of the distinct certified solutions stored in `d`, or of
the ones certified real with `only_real`.
"""
function certificates(
        d::DistinctCertifiedSolutions{S, C}; only_real::Bool = false,
    )::Vector{C} where {S, C}
    cs = all_certificates(d.distinct)
    return only_real ? filter(is_real, cs) : cs
end

"""
    merge!(dest::DistinctCertifiedSolutions, src::DistinctCertifiedSolutions)

File every certificate stored in `src` into `dest` after the ones `dest` holds,
keeping only the ones distinct from what `dest` already holds, and return `dest`.
A certificate whose enclosure overlaps a stored one without deciding it is
certified again at a higher precision on the cache of `dest`, so `merge!` must
not run concurrently with calls that use that cache. The certificate of index `i` in `src` is filed under `next + i - 1`, where `next`
is the next index of `dest`, and each one counts as a candidate of `dest`. Both
accumulators must store the same certificate type.
"""
function Base.merge!(
        dest::DistinctCertifiedSolutions{S₁, C},
        src::DistinctCertifiedSolutions{S₂, C},
    ) where {S₁, S₂, C}
    (
        same_certified_system(dest.system, src.system) &&
            complexF64_params(dest.parameters) == complexF64_params(src.parameters)
    ) || throw(
        ArgumentError(
            "`merge!` requires both `DistinctCertifiedSolutions` accumulators to certify " *
                "the same system at the same parameter values.",
        ),
    )
    next = reserve_indices!(dest, src.tally.largest_index[])
    for cert in sort!(certificates(src); by = certificate_index)
        file_certificate!(dest, cert, next + certificate_index(cert) - 1, dest.cache)
    end
    return dest
end

"""
    add_solutions!(d::DistinctCertifiedSolutions, S; executor, show_progress, cache = d.cache)

Offer every candidate in `S` to `d` as [`add_solution!`](@ref) does, `S[i]` under
the index `next + i - 1`, where `next` is the next index of `d`, and return `d`.
The candidates are certified on `executor`, a [`SerialExecutor`](@ref) or a
[`ThreadedExecutor`](@ref), the default, and filed in index order on either, so
both store the same certificates. `show_progress = true` draws a progress bar.
`cache` is a [`CertificationCache`](@ref) of the system of `d`, used by the first
task.
"""
function add_solutions!(
        d::DistinctCertifiedSolutions,
        S::AbstractVector{<:AbstractVector{<:Number}};
        executor::AbstractExecutor = ThreadedExecutor(),
        show_progress::Bool = true,
        cache::CertificationCache = d.cache,
    )
    check_cache(cache, d.system)
    exec = local_executor(executor)
    next = reserve_indices!(d, length(S))
    if show_progress
        add_all!(
            d, S, next, cache, exec,
            make_progress(length(S), "Certifying $(length(S)) solutions... "),
        )
    else
        add_all!(d, S, next, cache, exec, NoProgress())
    end
    return d
end

struct DistinctCertifyWork{
        C <: AbstractSolutionCertificate, D <: DistinctCertifiedSolutions,
    } <: PathWork{C}
    distinct::D
    candidates::Vector{Vector{ComplexF64}}
    next::Int
end

path_worker(w::DistinctCertifyWork)::CertificationCache = CertificationCache(w.distinct.system)

function (w::DistinctCertifyWork{C})(cache::CertificationCache, i::Int)::C where {C}
    s, k = w.candidates[i], w.next + i - 1
    known = Base.@lock w.distinct.access_lock (
        !isempty(w.distinct.distinct.stored) &&
            first(guaranteed_duplicate_certificate(w.distinct.distinct, s))
    )
    return known ? uncertified_certificate(C, s, k, 53) :
        certify_against(w.distinct, s, cache, k)
end

struct FileDistinctReport{D <: DistinctCertifiedSolutions, P}
    distinct::D
    candidates::Vector{Vector{ComplexF64}}
    next::Int
    cache::CertificationCache
    progress::P
end

function (r::FileDistinctReport)(i::Int, cert)::Nothing
    file_offered!(r.distinct, r.candidates[i], cert, r.next + i - 1, r.cache)
    next_progress!(r.progress)
    return nothing
end

function add_all!(
        d::DistinctCertifiedSolutions{T, C},
        S::AbstractVector{<:AbstractVector{<:Number}},
        next::Int,
        cache::CertificationCache,
        exec::GPUExecutor,
        progress::Progress,
    )::Nothing where {T, C, Progress}
    N = length(S)
    N == 0 && return nothing
    candidates = Vector{ComplexF64}[convert(Vector{ComplexF64}, s) for s in S]
    certs = Vector{C}(undef, N)
    certify_all!(certs, d.system, candidates, d.parameters, cache, d.alg, exec, NoProgress())
    for i in 1:N
        file_offered!(d, candidates[i], certs[i], next + i - 1, cache)
        next_progress!(progress)
    end
    return nothing
end

function add_all!(
        d::DistinctCertifiedSolutions{T, C},
        S::AbstractVector{<:AbstractVector{<:Number}},
        next::Int,
        cache::CertificationCache,
        exec::Union{SerialExecutor, ThreadedExecutor},
        progress::Progress,
    )::Nothing where {T, C, Progress}
    N = length(S)
    N == 0 && return nothing
    candidates = Vector{ComplexF64}[convert(Vector{ComplexF64}, s) for s in S]
    work = DistinctCertifyWork{C, typeof(d)}(d, candidates, next)
    # `map_paths` invokes `report` in index order while worker tasks may still hold pool
    # caches, so a threaded run gives `report` its own cache; serial shares `cache`.
    report_cache = ntasks(exec) > 1 && N > 1 ? CertificationCache(d.system) : cache
    pool = WorkerPool(CertificationCache[cache])
    report = FileDistinctReport{typeof(d), Progress}(
        d, candidates, next, report_cache, progress,
    )
    map_paths(exec, pool, work, 1:N; report)
    return nothing
end
