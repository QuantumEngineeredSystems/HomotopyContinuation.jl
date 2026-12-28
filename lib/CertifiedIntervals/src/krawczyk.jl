# Sound uniqueness-box deduplication and Krawczyk box status primitives.

"""
    SolutionRelation

Relation between two certified `(enclosure, uniqueness_box)` pairs:
- `SolutionRelation.SAME`: one enclosure lies inside the other's uniqueness box (same root).
- `SolutionRelation.DISTINCT`: enclosures are disjoint (distinct roots).
- `SolutionRelation.UNRESOLVED`: enclosures overlap without inclusion (must tighten boxes).
"""
@enumx SolutionRelation::Int8 SAME DISTINCT UNRESOLVED

"""
    KrawczykStatus

Outcome of a single Krawczyk step on a box `X`:
- `KrawczykStatus.EXCLUDED`: proved zero-free (`K(X) ∩ X = ∅`).
- `KrawczykStatus.CERTIFIED`: proved unique root (`K(X) ⊂ int(X)`).
- `KrawczykStatus.UNDECIDED`: contracted box still requires further steps or bisection.
"""
@enumx KrawczykStatus::Int8 EXCLUDED CERTIFIED UNDECIDED

"""
    box_contains(U, I) -> Bool

Return `true` when box `U` contains box `I` coordinatewise (`I ⊆ U`).
"""
@inline function box_contains(U::AbstractVector{IntervalF64}, I::AbstractVector{IntervalF64})::Bool
    @inbounds for i in eachindex(U, I)
        u, x = U[i], I[i]
        (u.lo <= x.lo && x.hi <= u.hi) || return false
    end
    return true
end

@inline function box_contains(U::AbstractVector{IComplexF64}, I::AbstractVector{IComplexF64})::Bool
    @inbounds for i in eachindex(U, I)
        ur, ui = real(U[i]), imag(U[i])
        ir, ii = real(I[i]), imag(I[i])
        (ur.lo <= ir.lo && ir.hi <= ur.hi && ui.lo <= ii.lo && ii.hi <= ui.hi) ||
            return false
    end
    return true
end

"""
    box_overlaps(Ia, Ib) -> Bool

Return `true` when boxes `Ia` and `Ib` have non-empty intersection (`Ia ∩ Ib ≠ ∅`).
"""
@inline function box_overlaps(Ia::AbstractVector{IntervalF64}, Ib::AbstractVector{IntervalF64})::Bool
    @inbounds for i in eachindex(Ia, Ib)
        a, b = Ia[i], Ib[i]
        (a.hi < b.lo || b.hi < a.lo) && return false
    end
    return true
end

@inline function box_overlaps(Ia::AbstractVector{IComplexF64}, Ib::AbstractVector{IComplexF64})::Bool
    @inbounds for i in eachindex(Ia, Ib)
        ar, ai = real(Ia[i]), imag(Ia[i])
        br, bi = real(Ib[i]), imag(Ib[i])
        (ar.hi < br.lo || br.hi < ar.lo || ai.hi < bi.lo || bi.hi < ai.lo) &&
            return false
    end
    return true
end

"""
    box_contains_point(U, s) -> Bool

Return `true` when point `s` lies inside box `U`.
"""
@inline function box_contains_point(U::AbstractVector{IntervalF64}, s::AbstractVector{<:Real})::Bool
    @inbounds for i in eachindex(U, s)
        u = U[i]
        si = s[i]
        (u.lo <= si && si <= u.hi) || return false
    end
    return true
end

@inline function box_contains_point(
        U::AbstractVector{IComplexF64}, s::AbstractVector{ComplexF64},
    )::Bool
    @inbounds for i in eachindex(U, s)
        ur, ui = real(U[i]), imag(U[i])
        sr, si = real(s[i]), imag(s[i])
        (ur.lo <= sr && sr <= ur.hi && ui.lo <= si && si <= ui.hi) || return false
    end
    return true
end

"""
    box_relation(Ia, Ua, Ib, Ub) -> SolutionRelation.T

Decide whether two certified root records `(Ia, Ua)` and `(Ib, Ub)` (where each `I`
contains a root and `U ⊇ I` is its proven uniqueness box) represent the `SAME` root
(`Ib ⊆ Ua` or `Ia ⊆ Ub`), `DISTINCT` roots (`Ia ∩ Ib = ∅`), or are `UNRESOLVED`.
"""
@inline function box_relation(
        Ia::AbstractVector{T}, Ua::AbstractVector{T},
        Ib::AbstractVector{T}, Ub::AbstractVector{T},
    )::SolutionRelation.T where {T <: Union{IntervalF64, IComplexF64}}
    box_contains(Ua, Ib) && return SolutionRelation.SAME
    box_contains(Ub, Ia) && return SolutionRelation.SAME
    box_overlaps(Ia, Ib) || return SolutionRelation.DISTINCT
    return SolutionRelation.UNRESOLVED
end
