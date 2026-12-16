"""
    PathCode

How a tracked path ended, as [`return_code`](@ref) reports it:

* `SUCCESS`: the path reached a finite endpoint at `t = 0`.
* `AT_INFINITY`, `AT_ZERO`: the endgame found the path diverging to
  infinity, or for a torus-only solve to a coordinate zero.
* `EXCESS_SOLUTION`: the endpoint solves the squared-up system of an
  overdetermined input but not the input itself.
* `TERMINATED_ACCURACY`, `TERMINATED_MAX_STEPS`,
  `TERMINATED_STEP_SIZE`, `TERMINATED_INVALID_START`,
  `TERMINATED_INVALID_START_SINGULAR_JACOBIAN`: tracking stopped for a
  numerical reason, see [`is_failed`](@ref).
"""
@enumx PathCode::Int8 begin
    SUCCESS
    AT_INFINITY
    AT_ZERO
    EXCESS_SOLUTION
    TERMINATED_ACCURACY
    TERMINATED_MAX_STEPS
    TERMINATED_STEP_SIZE
    TERMINATED_INVALID_START
    TERMINATED_INVALID_START_SINGULAR_JACOBIAN
end

"""
    PathResult

The outcome of tracking one path: its [`return_code`](@ref), the endpoint
[`solution`](@ref) with its [`accuracy`](@ref), [`residual`](@ref) and
[`condition_jacobian`](@ref), and the tracking effort ([`steps`](@ref),
[`winding_number`](@ref)). Read it through those accessors and the predicates
[`is_success`](@ref), [`is_singular`](@ref), [`is_real`](@ref),
[`is_at_infinity`](@ref), [`is_excess_solution`](@ref) and [`is_failed`](@ref).
Exactly one of `is_success`, `is_at_infinity`, `is_excess_solution` and
`is_failed` holds.
"""
struct PathResult
    return_code::PathCode.T
    solution::Vector{ComplexF64}
    t::Float64
    accuracy::Float64
    ω::Float64
    μ::Float64
    residual::Float64
    condition_jacobian::Float64
    winding_number::Int
    singular::Bool
    accepted_steps::Int
    rejected_steps::Int
    steps_eg::Int
    extended_precision_used::Bool
    last_path_point::Vector{ComplexF64}
    last_path_t::Float64
    path_number::Int
    start_solution::Vector{ComplexF64}
    valuation::Vector{Float64}
    multiplicity::Int
    projective_groups::Vector{Vector{Int}}
end

function PathResult(
        code::PathCode.T,
        solution::Vector{ComplexF64};
        t::Float64 = 0.0,
        accuracy::Float64 = NaN,
        ω::Float64 = NaN,
        μ::Float64 = NaN,
        residual::Float64 = NaN,
        condition_jacobian::Float64 = NaN,
        winding_number::Int = 0,
        singular::Bool = false,
        accepted_steps::Int = 0,
        rejected_steps::Int = 0,
        endgame_steps::Int = 0,
        extended_precision_used::Bool = false,
        last_path_point::Vector{ComplexF64} = copy(solution),
        last_path_t::Float64 = t,
        path_number::Int = 0,
        start_solution::Vector{ComplexF64} = ComplexF64[],
        valuation::Vector{Float64} = Float64[],
        multiplicity::Int = 0,
        projective_groups::Vector{Vector{Int}} = Vector{Int}[],
    )::PathResult
    return PathResult(
        code, solution, t, accuracy, ω, μ, residual, condition_jacobian,
        winding_number, singular, accepted_steps, rejected_steps, endgame_steps,
        extended_precision_used, last_path_point, last_path_t, path_number,
        start_solution, valuation, multiplicity, projective_groups,
    )
end

"""
    update_path_result(r::PathResult; return_code, solution, accuracy, residual,
                       condition_jacobian, singular, accepted_steps, rejected_steps,
                       last_path_point, multiplicity, projective_groups) -> PathResult

Return a copy of `r` with any supplied keyword fields replaced.
"""
function update_path_result(
        r::PathResult;
        return_code::PathCode.T = r.return_code,
        solution::Vector{ComplexF64} = r.solution,
        accuracy::Float64 = r.accuracy,
        residual::Float64 = r.residual,
        condition_jacobian::Float64 = r.condition_jacobian,
        singular::Bool = r.singular,
        accepted_steps::Int = r.accepted_steps,
        rejected_steps::Int = r.rejected_steps,
        last_path_point::Vector{ComplexF64} = r.last_path_point,
        multiplicity::Int = r.multiplicity,
        projective_groups::Vector{Vector{Int}} = r.projective_groups,
    )::PathResult
    return PathResult(
        return_code, solution, r.t, accuracy, r.ω, r.μ, residual,
        condition_jacobian, r.winding_number, singular, accepted_steps,
        rejected_steps, r.steps_eg, r.extended_precision_used, last_path_point,
        r.last_path_t, r.path_number, r.start_solution, r.valuation,
        multiplicity, projective_groups,
    )
end

track_seed(
    r::PathResult;
    ω::Real = r.ω,
    μ::Real = r.μ,
    extended_precision::Bool = r.extended_precision_used,
    max_initial_step_size::Real = Inf,
    keep_steps::Bool = false,
)::TrackSeed = TrackSeed(
    Float64(ω), Float64(μ), extended_precision, Float64(max_initial_step_size), keep_steps,
)

"""
    CertifiedEndpoint

Named tuple `(; solution, accuracy, residual, condition)` carrying midpoint diagnostics
for a certified endpoint passed to [`certified_endpoint`](@ref).
"""
const CertifiedEndpoint = @NamedTuple{
    solution::Vector{ComplexF64}, accuracy::Float64, residual::Float64,
    condition::Float64,
}

# The certified enclosure holds a single solution, so the endpoint is simple whatever
# the tracker's condition estimate said.
"""
    certified_endpoint(r::PathResult, e::CertifiedEndpoint) -> PathResult

Return a copy of `r` with its solution, accuracy, residual, and condition replaced by
the certified midpoint diagnostics `e`.
"""
certified_endpoint(r::PathResult, e::CertifiedEndpoint)::PathResult = with_fields(
    r,
    (
        solution = e.solution, accuracy = e.accuracy, residual = e.residual,
        condition_jacobian = e.condition, singular = false,
    ),
)

"""
    is_success(r::PathResult) -> Bool

`true` if the path reached a finite endpoint at `t = 0`, regular or singular.
Only such a path carries a solution of the system.
"""
is_success(r::PathResult)::Bool = r.return_code == PathCode.SUCCESS

"""
    return_code(r::PathResult)::PathCode.T

Return how the path ended: `PathCode.SUCCESS`, `AT_INFINITY`,
`AT_ZERO`, `EXCESS_SOLUTION`, or one of the `TERMINATED_*` codes
for a failed path (`ACCURACY`, `MAX_STEPS`, `STEP_SIZE`,
`INVALID_START`, `INVALID_START_SINGULAR_JACOBIAN`).
"""
return_code(r::PathResult)::PathCode.T = r.return_code

"""
    is_singular(r::PathResult)

`true` if the path succeeded and its endpoint is a multiple root, or is too
ill-conditioned to be told apart from one at the precision used. A `true` result is
therefore not a proof of multiplicity; `certify` decides that question rigorously.
"""
is_singular(r::PathResult)::Bool = is_success(r) && counts_as_singular(r)

"""
    is_nonsingular(r::PathResult)

`true` if the path succeeded and its endpoint is a regular root (see
[`is_singular`](@ref)).
"""
is_nonsingular(r::PathResult)::Bool = is_success(r) && !counts_as_singular(r)

# Derived on read, so `recluster` at a different tolerance cannot inherit a stale `true`.
counts_as_singular(r::PathResult)::Bool = r.singular || r.multiplicity > 1

"""
    is_at_infinity(r::PathResult) -> Bool

`true` if the endgame found the path diverging: to infinity, or, for a solve
restricted to the torus, to a coordinate zero (`AT_INFINITY` or
`AT_ZERO`).
"""
is_at_infinity(r::PathResult)::Bool =
    r.return_code == PathCode.AT_INFINITY ||
    r.return_code == PathCode.AT_ZERO

"""
    is_excess_solution(r::PathResult) -> Bool

`true` if the endpoint solves the squared-up system of an overdetermined input
but not the input itself. Never `true` for a square system.
"""
is_excess_solution(r::PathResult)::Bool = r.return_code == PathCode.EXCESS_SOLUTION

"""
    is_failed(r::PathResult)

`true` if the path neither succeeded, diverged to infinity/zero, nor was flagged
as an excess solution (i.e. tracking terminated for a numerical reason).
"""
is_failed(r::PathResult)::Bool =
    !(is_success(r) || is_at_infinity(r) || is_excess_solution(r))

"""
    solution(r::PathResult)

The solution vector stored in `r`.
"""
solution(r::PathResult)::Vector{ComplexF64} = r.solution

"""
    accuracy(r::PathResult)

Estimated accuracy of the solution (the final Newton update norm at the endpoint).
"""
accuracy(r::PathResult)::Float64 = r.accuracy

"""
    residual(r::PathResult)

Infinity norm `‖H(x, t)‖∞` of the homotopy at the reported endpoint.
"""
residual(r::PathResult)::Float64 = r.residual

"""
    accepted_steps(r::PathResult)

Number of accepted tracker steps along the path.
"""
accepted_steps(r::PathResult)::Int = r.accepted_steps

"""
    rejected_steps(r::PathResult)

Number of rejected tracker steps along the path.
"""
rejected_steps(r::PathResult)::Int = r.rejected_steps

"""
    steps(r::PathResult)

Total number of steps the path tracker performed (accepted + rejected).
Endgame steps are reported separately (see [`Base.show`](@ref)).
"""
steps(r::PathResult)::Int = accepted_steps(r) + rejected_steps(r)

"""
    winding_number(r::PathResult)

Estimated winding number of a singular endpoint (`0` when not estimated).
"""
winding_number(r::PathResult)::Int = r.winding_number

"""
    condition_jacobian(r::PathResult)

Estimated condition number of the Jacobian at the endpoint. Above `1e8`, unless the
endgame already found the endpoint singular, it is measured at the endpoint refined
in double-double precision, and is `Inf` when that refinement does not converge or
the condition number keeps growing under Newton, as at a multiple root.
"""
condition_jacobian(r::PathResult)::Float64 = r.condition_jacobian

"""
    last_path_point(r::PathResult)

The tracker's last `(point, t)` on the path before the endgame extrapolation.
"""
last_path_point(r::PathResult)::Tuple{Vector{ComplexF64}, Float64} =
    (r.last_path_point, r.last_path_t)

"""
    path_number(r::PathResult)

Index of the path (start solution) that produced `r`, or `0` if not recorded.
"""
path_number(r::PathResult)::Int = r.path_number

"""
    start_solution(r::PathResult)

The start solution the path was tracked from, or an empty vector if not recorded.
"""
start_solution(r::PathResult)::Vector{ComplexF64} = r.start_solution

"""
    valuation(r::PathResult)

The per-coordinate Puiseux valuation estimated during the endgame, or an empty
vector when the endgame did not sample a valuation for this path.
"""
valuation(r::PathResult)::Vector{Float64} = r.valuation

"""
    multiplicity(r::PathResult)

Multiplicity of the solution (the number of paths that converged to the same
point), filled in by the enclosing [`Result`](@ref). `0` for non-success paths or
an unclustered result.
"""
multiplicity(r::PathResult)::Int = r.multiplicity

function Base.show(io::IO, ::MIME"text/plain", r::PathResult)
    println(io, "PathResult:")
    println(io, " • return_code: ", r.return_code)
    println(io, " • solution: ", r.solution)
    println(io, " • accuracy: ", r.accuracy)
    println(io, " • residual: ", r.residual)
    println(io, " • condition_jacobian: ", r.condition_jacobian)
    r.winding_number > 0 && println(io, " • winding_number: ", r.winding_number)
    print(
        io, " • steps: ", steps(r), " (", r.accepted_steps, " accepted, ",
        r.rejected_steps, " rejected); ", r.steps_eg, " endgame",
    )
    return
end

with_return_code(r::PathResult, code::PathCode.T)::PathResult =
    with_fields(r, (return_code = code,))

with_multiplicity(r::PathResult, m::Int)::PathResult = with_fields(r, (multiplicity = m,))

# Each point converts at the `t` it was reported at; the diagnostics and `valuation`
# stay intrinsic.
"""
    to_ambient(r::PathResult, H::IntrinsicSubspaceHomotopy) -> PathResult

Convert an intrinsic-coordinate [`PathResult`](@ref) produced on `H` back into ambient
coordinates.
"""
function to_ambient(r::PathResult, H::IntrinsicSubspaceHomotopy)::PathResult
    n = length(H.x)
    solution = Vector{ComplexF64}(undef, n)
    ambient_coordinates!(solution, H, r.solution, complex(r.t))
    last_point = Vector{ComplexF64}(undef, n)
    ambient_coordinates!(last_point, H, r.last_path_point, complex(r.last_path_t))
    return with_fields(r, (solution = solution, last_path_point = last_point))
end

with_projective_groups(r::PathResult, groups::Vector{Vector{Int}})::PathResult =
    with_fields(r, (projective_groups = groups,))

# The largest-modulus coordinate is the pivot because it is the best conditioned
# divisor. A zero group is the zero vector, which is real.
function group_pivot(x::Vector{ComplexF64}, g::Vector{Int})::ComplexF64
    _, k = findmax(i -> abs(x[i]), g)
    pivot = x[g[k]]
    return iszero(pivot) ? one(ComplexF64) : pivot
end

function real_representative(r::PathResult)::Vector{ComplexF64}
    x = copy(r.solution)
    for g in r.projective_groups
        pivot = group_pivot(x, g)
        @views x[g] ./= pivot
    end
    return x
end

is_real_coordinate(x::ComplexF64, real_tol::Float64)::Bool =
    abs(imag(x)) < real_tol * max(1.0, abs(x))

"""
    is_real(r::PathResult; real_tol = 1e-6) -> Bool

`true` if the path succeeded and every coordinate `x` of its endpoint has
`abs(imag(x)) < real_tol * max(1, abs(x))`. When the endpoint represents a point
of a projective space or of a product of projective spaces, as for a
homogeneous or multi-homogeneous system, each variable group is first divided by
its coordinate of largest modulus, so the test is relative to that coordinate
and decides realness of the point rather than of its representative.
"""
function is_real(r::PathResult; real_tol::Float64 = DEFAULT_REAL_TOL)::Bool
    is_success(r) || return false
    x = r.solution
    isempty(r.projective_groups) && return all(xi -> is_real_coordinate(xi, real_tol), x)
    # Check each projective group up to its pivot, then any remaining affine coordinates.
    covered = 0
    for g in r.projective_groups
        pivot = group_pivot(x, g)
        for i in g
            is_real_coordinate(x[i] / pivot, real_tol) || return false
        end
        covered += length(g)
    end
    covered == length(x) && return true
    for i in eachindex(x)
        any(g -> i in g, r.projective_groups) && continue
        is_real_coordinate(x[i], real_tol) || return false
    end
    return true
end

function tracker_code_to_path_code(code::TrackerCode.T)::PathCode.T
    if code == TrackerCode.SUCCESS
        return PathCode.SUCCESS
    elseif code == TrackerCode.TERMINATED_MAX_STEPS
        return PathCode.TERMINATED_MAX_STEPS
    elseif code == TrackerCode.TERMINATED_ACCURACY_LIMIT
        return PathCode.TERMINATED_ACCURACY
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE
        return PathCode.TERMINATED_INVALID_START
    elseif code == TrackerCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
        return PathCode.TERMINATED_INVALID_START_SINGULAR_JACOBIAN
    elseif code == TrackerCode.TERMINATED_STEP_SIZE_TOO_SMALL
        return PathCode.TERMINATED_STEP_SIZE
    else
        return PathCode.TERMINATED_MAX_STEPS
    end
end

function endgame_code_to_path_code(code::EndgameCode.T)::PathCode.T
    if code == EndgameCode.SUCCESS
        return PathCode.SUCCESS
    elseif code == EndgameCode.AT_INFINITY
        return PathCode.AT_INFINITY
    elseif code == EndgameCode.AT_ZERO
        return PathCode.AT_ZERO
    elseif code == EndgameCode.TERMINATED_MAX_STEPS ||
            code == EndgameCode.TERMINATED_MAX_EXTENDED_STEPS ||
            code == EndgameCode.TERMINATED_MAX_WINDING_NUMBER
        return PathCode.TERMINATED_MAX_STEPS
    elseif code == EndgameCode.TERMINATED_ACCURACY_LIMIT
        return PathCode.TERMINATED_ACCURACY
    elseif code == EndgameCode.TERMINATED_INVALID_STARTVALUE
        return PathCode.TERMINATED_INVALID_START
    elseif code == EndgameCode.TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
        return PathCode.TERMINATED_INVALID_START_SINGULAR_JACOBIAN
    elseif code == EndgameCode.TERMINATED_STEP_SIZE_TOO_SMALL
        return PathCode.TERMINATED_STEP_SIZE
    else
        return PathCode.TERMINATED_MAX_STEPS
    end
end

# `scratch` is the corrector residual buffer, which is free once the path has ended.
function homotopy_residual!(
        scratch::FSVec{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Float64
    evaluate!(scratch, H, x, t)
    return InfNorm()(scratch)
end

function PathResult(
        tracker::Tracker;
        path_number::Int = 0,
        start_solution::Vector{ComplexF64} = ComplexF64[],
    )
    state = tracker.state
    t = real(state.segment.t)
    residual = homotopy_residual!(
        tracker.corrector.r, tracker.homotopy, state.x, state.segment.t,
    )
    return PathResult(
        tracker_code_to_path_code(state.code),
        Vector{ComplexF64}(state.x),
        t,
        state.accuracy,
        state.ω,
        state.μ,
        residual,
        state.cond_J_ẋ,
        0,
        false,
        state.accepted_steps,
        state.rejected_steps,
        0,
        state.used_extended_prec,
        Vector{ComplexF64}(state.x),
        t,
        path_number,
        start_solution,
        Float64[],
        0,
        Vector{Int}[],
    )
end

function PathResult(
        eg::EndgameTracker;
        path_number::Int = 0,
        start_solution::Vector{ComplexF64} = ComplexF64[],
    )
    state = eg.state
    ts = eg.tracker.state
    success = state.code == EndgameCode.SUCCESS

    solution = if success
        Vector{ComplexF64}(state.solution)
    else
        Vector{ComplexF64}(ts.x)
    end

    t = if success
        0.0
    else
        real(ts.segment.t)
    end

    accuracy = isnan(state.accuracy) ? ts.accuracy : state.accuracy

    residual = if success
        homotopy_residual!(eg.tracker.corrector.r, eg.tracker.homotopy, state.solution, complex(0.0))
    else
        homotopy_residual!(eg.tracker.corrector.r, eg.tracker.homotopy, ts.x, ts.segment.t)
    end

    valuation = eg.val.samples > 0 ? Vector{Float64}(eg.val.val_x) : Float64[]

    return PathResult(
        endgame_code_to_path_code(state.code),
        solution,
        t,
        accuracy,
        ts.ω,
        ts.μ,
        residual,
        state.cond,
        state.winding_number,
        state.singular,
        ts.accepted_steps,
        ts.rejected_steps,
        state.steps_eg,
        ts.used_extended_prec,
        Vector{ComplexF64}(ts.x),
        real(ts.segment.t),
        path_number,
        start_solution,
        valuation,
        0,
        Vector{Int}[],
    )
end

projective_groups(tracker::Tracker)::Vector{Vector{Int}} = projective_groups(tracker.homotopy)
projective_groups(eg::EndgameTracker)::Vector{Vector{Int}} = projective_groups(eg.tracker)

"""
    track(tracker, x₀, t₁ => t₀ = 1.0 => 0.0) -> PathResult
    track(tracker::SubspaceTracker, x₀) -> PathResult

Track the path that starts at `x₀` for `t = t₁` with a [`Tracker`](@ref) or an
[`EndgameTracker`](@ref), as [`track!`](@ref) does, and return its outcome as a
[`PathResult`](@ref) whose `start_solution` is `x₀`. A [`SubspaceTracker`](@ref)
tracks from its start subspace to its target subspace.

```julia
@var x t
H = Homotopy([x^2 - (1 + 3t)], t)
track(EndgameTracker(H), [2.0])
```
"""
function track(
        tracker::Union{Tracker, EndgameTracker}, x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number} = 1.0 => 0.0,
    )::PathResult
    track!(tracker, x₀, interval)
    return with_projective_groups(
        PathResult(tracker; start_solution = Vector{ComplexF64}(x₀)),
        projective_groups(tracker),
    )
end
