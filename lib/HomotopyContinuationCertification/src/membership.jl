"""
    CertifiedMembershipCode

The answer of [`certify_membership`](@ref), with the codes of NumericalAlgebraicGeometry's
`MembershipCode`, each proven rather than observed:
* `CertifiedMembershipCode.MEMBER` when a point of the set lies within the query
  radius of the query point;
* `CertifiedMembershipCode.NOT_MEMBER` when no point of the solution set of the
  system lies within the query radius;
* `CertifiedMembershipCode.INCONCLUSIVE` when neither is proven.
"""
@enumx CertifiedMembershipCode::Int8 begin
    MEMBER
    INCONCLUSIVE
    NOT_MEMBER
end

"""
    CertifiedMembershipResult

The answer of a [`certify_membership`](@ref) query: its [`return_code`](@ref), a
[`CertifiedMembershipCode`](@ref), and in its [`statistics`](@ref) the seed of the
query, so that an `INCONCLUSIVE` answer can be reproduced.
"""
struct CertifiedMembershipResult
    code::CertifiedMembershipCode.T
    seed::UInt32
end

return_code(m::CertifiedMembershipResult)::CertifiedMembershipCode.T = m.code

statistics(m::CertifiedMembershipResult)::@NamedTuple{seed::UInt32} = (; seed = m.seed)

Base.show(io::IO, m::CertifiedMembershipResult) =
    print(io, "CertifiedMembershipResult: ", m.code)

"""
    certify_membership(W::WitnessSet, x; atol = 1e-14, rtol = sqrt(eps()), seed)
    certify_membership(W::WitnessSet, xs; atol, rtol, seed)

Prove whether the point `x`, or each point of `xs`, lies within the query radius of
the algebraic set that the affine NumericalAlgebraicGeometry witness set `W` encodes.
Returns a [`CertifiedMembershipResult`](@ref), or a vector of them; the second form
builds the evaluators and certifies `W` once for all points. Available once
NumericalAlgebraicGeometry is loaded.

The point is rounded to `ComplexF64`, and the query radius
`rad = max(atol, rtol * norm(x, Inf))` is computed in `Float64`; the proofs are
about these two values. Distances are in the infinity norm of the coordinates. The
codes prove:
* `NOT_MEMBER`: some equation `fᵢ` of the system has no zero `z` with
  `|Re(zⱼ - xⱼ)| ≤ rad` and `|Im(zⱼ - xⱼ)| ≤ rad` for all `j`, so no point of the
  solution set, which contains the set of `W`, lies within `rad` of `x`. The
  enclosure is the second-order Taylor form of `fᵢ` around `x`, with the Hessian
  enclosed over the box.
* `MEMBER`: the system is one polynomial `f` of degree `D` in `n ≥ 2` variables, the
  witness set has dimension `n - 1`, and its `D` points are certified by Krawczyk's
  method as distinct zeros of `f` on its line. Then `f` is squarefree and every
  component of `V(f)` meets the line, so the set of `W` is `V(f)`. Pellet's test on
  enclosures of the Taylor coefficients of `s ↦ f(x + s v)` proves `k ≥ 1` zeros with
  `|s| max|vⱼ| < rad`, so a point of `V(f)` lies within `rad` of `x`.
* `INCONCLUSIVE`: neither is proven, as for any other witness set when `NOT_MEMBER`
  fails.
The box of `NOT_MEMBER` contains the ball of `MEMBER`, so the two exclude each other.
Values, derivatives and Taylor samples are evaluated in double precision interval
arithmetic and, if that proves nothing, in 256-bit Arb balls; the enclosures are
then combined in double precision interval arithmetic. Each point is decided
independently with the same `seed`, so a point gets the same code alone or in a
batch.

Throws an `ArgumentError` for a projective witness set, a negative `atol` or `rtol`,
a `seed` outside the range of `UInt32`, or a point of the wrong length or with a
non-finite coordinate.

## Options

* `atol`, `rtol`: the query radius, as for NumericalAlgebraicGeometry's
  `membership`. Non-negative.
* `seed`: the seed of the random direction `v`, tried when the conjugate gradient of
  `f` at the point proves nothing; a fresh random one by default.
"""
function certify_membership(args...; kwargs...)
    Base.@nospecialize args kwargs
    # The extension's typed methods on `WitnessSet` are more specific than this
    # `Vararg` fallback, so they take over once NumericalAlgebraicGeometry is loaded.
    throw(
        ArgumentError(
            "`certify_membership` needs the NumericalAlgebraicGeometry extension. " *
                "Run `using NumericalAlgebraicGeometry`.",
        ),
    )
end
