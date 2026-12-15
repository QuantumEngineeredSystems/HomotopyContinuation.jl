"""
    DEFAULT_REAL_TOL

The default `real_tol` of [`is_real`](@ref), [`real_solutions`](@ref) and the other
realness filters, the relative size of an imaginary part below which a
coordinate counts as real.
"""
const DEFAULT_REAL_TOL = 1.0e-6
"""
    DEFAULT_CLUSTER_ATOL

Default absolute tolerance used when clustering nearby solutions in [`UniquePoints`](@ref)
and [`recluster`](@ref).
"""
const DEFAULT_CLUSTER_ATOL = 1.0e-14

"""
    DEFAULT_CLUSTER_RTOL

Default relative tolerance used when clustering nearby solutions in [`UniquePoints`](@ref)
and [`recluster`](@ref).
"""
const DEFAULT_CLUSTER_RTOL = 1.0e-8

# Stored and loaded as one atomic unit, so a reader sees an empty slot or a complete
# value; `Base.RefValue{T}` publishes a multi-field `T` one pointer at a time.
mutable struct LazyRef{T}
    @atomic value::T
    LazyRef{T}() where {T} = new{T}()
end

@inline is_installed(cache::LazyRef)::Bool = isdefined(cache, :value, :acquire)
@inline install!(cache::LazyRef{T}, value::T) where {T} =
    (@atomic :release cache.value = value; nothing)
@inline Base.getindex(cache::LazyRef{T}) where {T} = @atomic :acquire cache.value

@noinline throw_linalg_dim_mismatch() =
    throw(DimensionMismatch("workspace and vector dimensions do not match"))

"""
    init!(obj, args...)

Reset mutable numerical state `obj` for a new computation.
"""
function init! end

function update! end

@noinline invalid_option(name::Symbol, value, requirement::String) =
    throw(ArgumentError("`$name` must be $requirement, got $value."))

"""
    check_option(ok::Bool, name::Symbol, value, requirement::String)

Throw an `ArgumentError` reporting that option `name` violates `requirement` when `ok`
is `false`.
"""
check_option(ok::Bool, name::Symbol, value, requirement::String)::Nothing =
    ok ? nothing : invalid_option(name, value, requirement)

"""
    random_seed() -> UInt32

Draw a fresh `UInt32` seed from `Random.RandomDevice()`.
"""
random_seed()::UInt32 = rand(Random.RandomDevice(), UInt32)

"""
    checked_seed(seed::Integer) -> UInt32

Validate that `seed` fits in `UInt32` (throwing `ArgumentError` otherwise) and convert it.
"""
function checked_seed(seed::Integer)::UInt32
    check_option(0 <= seed <= typemax(UInt32), :seed, seed, "in 0:typemax(UInt32)")
    return UInt32(seed)
end

# The constructor call that rebuilds `x`, listing only the fields that differ from
# `default`. It is valid input when the field names are the keyword names; the first
# `npositional` fields are positional arguments.
function show_call(io::IO, x::T, default::T, npositional::Int = 0)::Nothing where {T}
    print(io, nameof(T), "(")
    sep = ""
    for (i, name) in enumerate(fieldnames(T))
        v = getfield(x, i)
        isequal(v, getfield(default, i)) && continue
        print(io, sep)
        i > npositional && print(io, name, " = ")
        show(io, v)
        sep = ", "
    end
    print(io, ")")
    return nothing
end

pluralize(n::Int, word::String)::String = n == 1 ? "$n $word" : "$n $(word)s"

"""
    random_gamma(rng::Random.AbstractRNG) -> ComplexF64
    random_gamma(seed::UInt32) -> ComplexF64

A uniformly random point `cis(2πθ)` on the unit circle, the γ of a γ-trick homotopy.
It draws `θ` with one `rand(rng)`, or from a fresh `MersenneTwister(seed)`.
"""
random_gamma(rng::Random.AbstractRNG)::ComplexF64 = cis(2π * rand(rng))
random_gamma(seed::UInt32)::ComplexF64 = random_gamma(Random.MersenneTwister(seed))

# The γ of a homotopy constructed without one, fixed so that construction is
# reproducible and leaves the global generator alone.
const DEFAULT_GAMMA = random_gamma(UInt32(0))

function nthroot(x::Real, N::Integer)
    return if N == 4
        sqrt(sqrt(x))
    elseif N == 2
        sqrt(x)
    elseif N == 3
        cbrt(x)
    elseif N == 1
        x
    elseif N == 0
        one(x)
    else
        x^(1 / N)
    end
end

mutable struct SegmentStepper
    start::ComplexF64
    target::ComplexF64
    abs_Δ::Float64
    forward::Bool
    s::Float64
    s′::Float64
end

function SegmentStepper(start::ComplexF64, target::ComplexF64)
    abs_Δ = abs(target - start)
    forward = abs(start) < abs(target)
    s = forward ? 0.0 : abs_Δ
    return SegmentStepper(start, target, abs_Δ, forward, s, s)
end
SegmentStepper(start::Number, target::Number) =
    SegmentStepper(ComplexF64(start), ComplexF64(target))

function reinit!(S::SegmentStepper, start::ComplexF64, target::ComplexF64)::Nothing
    S.start = start
    S.target = target
    S.abs_Δ = abs(target - start)
    S.forward = abs(start) < abs(target)
    S.s = S.forward ? 0.0 : S.abs_Δ
    S.s′ = S.s
    return nothing
end
reinit!(S::SegmentStepper, start::Number, target::Number) =
    reinit!(S, ComplexF64(start), ComplexF64(target))

is_done(S::SegmentStepper)::Bool = S.forward ? S.s == S.abs_Δ : S.s == 0.0

step_success!(S::SegmentStepper) = (S.s = S.s′; S)

function propose_step!(S::SegmentStepper, Δs::Real)
    if S.forward
        S.s′ = min(S.s + Δs, S.abs_Δ)
    else
        S.s′ = max(S.s - Δs, 0.0)
    end
    return S
end

dist_to_target(S::SegmentStepper)::Float64 = S.forward ? S.abs_Δ - S.s : S.s

function t_helper(
        start::ComplexF64,
        target::ComplexF64,
        s::Float64,
        Δ::Float64,
        forward::Bool,
    )::ComplexF64
    return if forward
        if s == 0.0
            return start
        elseif s == Δ
            return target
        else
            return start + (s / Δ) * (target - start)
        end
    else
        if s == Δ
            return start
        elseif s == 0.0
            return target
        else
            return target + (s / Δ) * (start - target)
        end
    end
end

function Base.getproperty(S::SegmentStepper, sym::Symbol)
    if sym === :Δs
        s = getfield(S, :s)
        s′ = getfield(S, :s′)
        forward = getfield(S, :forward)
        return forward ? s′ - s : s - s′
    elseif sym === :t
        return t_helper(
            getfield(S, :start),
            getfield(S, :target),
            getfield(S, :s),
            getfield(S, :abs_Δ),
            getfield(S, :forward),
        )
    elseif sym === :t′
        return t_helper(
            getfield(S, :start),
            getfield(S, :target),
            getfield(S, :s′),
            getfield(S, :abs_Δ),
            getfield(S, :forward),
        )
    elseif sym === :Δt
        s = getfield(S, :s)
        s′ = getfield(S, :s′)
        abs_Δ = getfield(S, :abs_Δ)
        start = getfield(S, :start)
        target = getfield(S, :target)
        forward = getfield(S, :forward)
        return if forward
            ((s′ - s) / abs_Δ) * (target - start)
        else
            ((s - s′) / abs_Δ) * (target - start)
        end
    else
        return getfield(S, sym)
    end
end

function Base.show(io::IO, S::SegmentStepper)
    print(io, "SegmentStepper:")
    for field in (:start, :target, :t, :Δt)
        print(io, "\n • ", field, " → ", getproperty(S, field))
    end
    return
end

with_fields(x::T, updates::NamedTuple) where {T} = T(
    ntuple(
        i -> get(updates, fieldname(T, i), getfield(x, i)), Val(fieldcount(T)),
    )...,
)
