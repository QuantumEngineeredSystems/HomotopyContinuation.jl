"""
    MembershipCode

The answer of one membership query, see [`membership`](@ref):
* `MembershipCode.MEMBER` when a moved witness point reaches the query point;
* `MembershipCode.NOT_MEMBER` when the point is off the system, or when every move
  ends elsewhere and the witness set is `WitnessSetCode.SUCCESS` without
  [`inconclusive_points`](@ref);
* `MembershipCode.INCONCLUSIVE` when no move reaches it and a move failed
  (`is_failed`), or the witness set may miss the witness points whose moves would, so
  the query cannot rule it out.
"""
@enumx MembershipCode::Int8 begin
    MEMBER
    INCONCLUSIVE
    NOT_MEMBER
end

"""
    MembershipResult

The answer of a [`membership`](@ref) query: its [`return_code`](@ref), a
[`MembershipCode`](@ref), and in its [`statistics`](@ref) the seed of the run, so
an `INCONCLUSIVE` answer can be reproduced.
"""
struct MembershipResult
    code::MembershipCode.T
    seed::UInt32
end

return_code(m::MembershipResult)::MembershipCode.T = m.code

"""
    statistics(m::MembershipResult) -> NamedTuple

The seed of the run that answered the query, under the key `seed`.
"""
statistics(m::MembershipResult)::@NamedTuple{seed::UInt32} = (; seed = m.seed)

Base.show(io::IO, m::MembershipResult) = print(io, "MembershipResult: ", m.code)

const MembershipOptions = @NamedTuple{
    atol::Float64, rtol::Float64, tracker_options::TrackerOptions,
    endgame_options::EndgameOptions,
}

function check_point_tolerances(atol::Real, rtol::Real)::Nothing
    check_option(0 <= atol < Inf, :atol, atol, "non-negative and finite")
    check_option(0 <= rtol < Inf, :rtol, rtol, "non-negative and finite")
    return nothing
end

function normalize_query_point(W::WitnessSet, x::AbstractVector)::Vector{ComplexF64}
    n = nvariables(W.F)
    length(x) == n || throw(
        ArgumentError("query point has length $(length(x)), expected $n."),
    )
    xc = Vector{ComplexF64}(undef, n)
    nonzero = false
    for i in 1:n
        v = ComplexF64(x[i])
        isfinite(v) || throw(
            ArgumentError("query points must have finite coordinates."),
        )
        nonzero |= !iszero(v)
        xc[i] = v
    end
    if W.geometry == Geometry.PROJECTIVE && !nonzero
        throw(ArgumentError("a projective query point cannot be the zero vector."))
    end
    return xc
end

"""
    membership(W::WitnessSet, x; atol, rtol, tracker_options, endgame_options, run...)
    membership(W::WitnessSet, xs::AbstractVector{<:AbstractVector}; options..., run...)

Test whether the point `x` (resp. each point of `xs`) lies on the algebraic set
the witness set `W` encodes, by moving the witness points to a subspace through
the point. Returns a [`MembershipResult`](@ref) (resp. one per point, from one
run with one seed) whose [`return_code`](@ref) is `MEMBER`, `NOT_MEMBER`, or
`INCONCLUSIVE` when no witness-point move reached the point and the query cannot rule
it out: a move failed, and asking again with another `seed` usually decides it, or `W`
is not `WitnessSetCode.SUCCESS` or holds [`inconclusive_points`](@ref), so a witness
point it lacks might have reached it. A point off the system is `NOT_MEMBER` in every
case. For a projective witness set the query points are projective
representatives (any scaling).

## Options

* `atol = 1e-14`, `rtol = sqrt(eps())`: a moved witness point `y` equals the query
  point `x` when their infinity-norm distance is below
  `max(atol, rtol * norm(x, Inf))`. For a projective witness set `x` and `y` are
  representatives on one fixed affine chart, so the test does not depend on the
  scaling of the query. Non-negative.
* `tracker_options = TrackerOptions()`, `endgame_options`: the
  [`TrackerOptions`](@ref) and [`EndgameOptions`](@ref) of the moves. The default
  `endgame_options` differ from `EndgameOptions()`: `max_endgame_steps = 100` and
  `max_endgame_extended_steps = 100`, so a move that degenerates (the query point
  is not on the component) fails fast instead of grinding through the full
  endgame.

The run keywords are those of [`solve`](@ref).
"""
function membership(
        W::WitnessSet, x::AbstractVector;
        atol::Real = 1.0e-14, rtol::Real = sqrt(eps()),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = WITNESS_ENDGAME, run...,
    )
    check_point_tolerances(atol, rtol)
    opts = (; atol = Float64(atol), rtol = Float64(rtol), tracker_options, endgame_options)
    return membership(W, x, opts, RunSettings(; run...))
end

membership(
    W::WitnessSet, x::AbstractVector{<:Number}, opts::MembershipOptions, run::RunSettings,
)::MembershipResult = only(membership(W, [normalize_query_point(W, x)], opts, run))

function membership(
        W::WitnessSet, xs::AbstractVector{<:AbstractVector}, opts::MembershipOptions,
        run::RunSettings,
    )::Vector{MembershipResult}
    pts = Vector{ComplexF64}[normalize_query_point(W, x) for x in xs]
    codes = membership_codes(pts, W, opts, run, !may_miss_points(W))
    return [MembershipResult(code, seed(run)) for code in codes]
end

# Intrinsic coordinates, because the extrinsic system `[F; A x − b]` is singular at
# the start points when `dim(W.L) <= codim(W.L)` and its tracks die there.
struct MembershipState
    mover::SubspaceTracker
    xc::Vector{ComplexF64}
    q_chart::Vector{ComplexF64}
end

# `A` and `b` are fresh per query: `AffineSubspace` keeps them by reference and the
# homotopy reads them during tracking.
function membership_query!(
        st::MembershipState, W::WitnessSet, chart::Vector{ComplexF64},
        x0::Vector{ComplexF64}, x::Vector{ComplexF64},
        R::Matrix{ComplexF64}, atol::Float64, rtol::Float64, complete::Bool,
    )::MembershipCode.T
    n = length(st.xc)
    length(x) == n || throw(
        ArgumentError("query point has length $(length(x)), expected $n."),
    )
    all(isfinite, x) || return MembershipCode.NOT_MEMBER
    copyto!(st.xc, x)
    # The chart representative makes every rescaling of x run the same query up
    # to rounding.
    if W.geometry == Geometry.PROJECTIVE
        λ = zero(ComplexF64)
        for i in eachindex(chart)
            λ += chart[i] * st.xc[i]
        end
        iszero(λ) && return MembershipCode.INCONCLUSIVE
        on_chart!(st.xc, chart)
        all(isfinite, st.xc) || return MembershipCode.INCONCLUSIVE
    end

    scale = LA.norm(st.xc, Inf)
    y0 = evaluate(W.F, scale .* x0)
    y = evaluate(W.F, st.xc)
    all(isfinite, y) || return MembershipCode.NOT_MEMBER
    all(isfinite, y0) && LA.norm(y, Inf) > 1.0e-2 * LA.norm(y0, Inf) &&
        return MembershipCode.NOT_MEMBER

    L_x = if W.geometry == Geometry.PROJECTIVE
        kernel_subspace(orthonormal_rows_through!(R, st.xc), zeros(ComplexF64, size(R, 1)))
    else
        kernel_subspace(R, R * st.xc)
    end
    set_parameters!(st.mover, W.L => L_x)

    rad = max(atol, LA.norm(st.xc, Inf) * rtol)
    failed = false
    for (k, q0) in enumerate(W.R)
        q = if W.geometry == Geometry.PROJECTIVE
            copyto!(st.q_chart, q0)
            on_chart!(st.q_chart, chart)
            st.q_chart
        else
            q0
        end
        pr = track(st.mover, q)
        if is_failed(pr)
            failed = true
        elseif is_success(pr) && InfNorm()(solution(pr), st.xc) < rad
            return MembershipCode.MEMBER
        end
    end
    return (failed || !complete) ? MembershipCode.INCONCLUSIVE : MembershipCode.NOT_MEMBER
end


# With `complete = false` the moves ending elsewhere rule nothing out, since a
# witness point `W` lacks might reach the point.
function membership_codes(
        P::AbstractVector{<:AbstractVector},
        W::WitnessSet,
        opts::MembershipOptions,
        run::RunSettings,
        complete::Bool,
    )::Vector{MembershipCode.T}
    pts = P isa Vector{Vector{ComplexF64}} ? P :
        Vector{ComplexF64}[normalize_query_point(W, x) for x in P]
    rng = Random.MersenneTwister(seed(run))
    n = size(W.F)[2]
    # One chart for all queries, so the compared representatives are consistent.
    chart = W.geometry == Geometry.PROJECTIVE ? randn(rng, ComplexF64, n) : ComplexF64[]
    x0 = LA.normalize!(randn(rng, ComplexF64, n))
    # Drawn here off `rng`, so serial and threaded runs consume the same stream.
    gamma = random_gamma(rng)
    k = codim(W.L)
    Rs = [randn(rng, ComplexF64, k, n) for _ in eachindex(pts)]
    W.geometry == Geometry.PROJECTIVE || map!(orthonormal_rows, Rs, Rs)
    work = MembershipWork(
        W, pts, chart, gamma, x0, Rs, opts.tracker_options, opts.endgame_options,
        opts.atol, opts.rtol, complete,
    )
    return run_membership(work, run, show_progress(run))
end

struct MembershipWork <: PathWork{MembershipCode.T}
    W::WitnessSet
    points::Vector{Vector{ComplexF64}}
    chart::Vector{ComplexF64}
    gamma::ComplexF64
    x0::Vector{ComplexF64}
    Rs::Vector{Matrix{ComplexF64}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    atol::Float64
    rtol::Float64
    complete::Bool
end

# Each caller draws the randomness of its queries first, in its own order.
function run_membership(
        work::MembershipWork, run::RunSettings, show_progress::Bool,
    )::Vector{MembershipCode.T}
    P = work.points
    pool = WorkerPool{MembershipState}()
    # Branching once compiles each call against one concrete report type.
    return if show_progress
        progress = make_progress(length(P), "Testing membership: ")
        map_paths(executor(run), pool, work, 1:length(P), StepReport(progress), NoStop())
    else
        map_paths(executor(run), pool, work, 1:length(P), NoReport(), NoStop())
    end
end

function MembershipState(w::MembershipWork)::MembershipState
    n = size(w.W.F)[2]
    return MembershipState(
        SubspaceTracker(
            w.W.F, w.W.L => w.W.L;
            chart = w.chart, gamma = w.gamma, tracker_options = w.tracker_options,
            endgame_options = w.endgame_options,
        ),
        zeros(ComplexF64, n),
        zeros(ComplexF64, n),
    )
end

path_worker(w::MembershipWork)::MembershipState = MembershipState(w)

(w::MembershipWork)(st::MembershipState, i::Int)::MembershipCode.T = membership_query!(
    st, w.W, w.chart, w.x0, w.points[i], w.Rs[i], w.atol, w.rtol, w.complete,
)

# The kernel basis of `M` itself, because the moves are tracked in these intrinsic
# coordinates and `AffineSubspace(M, c)` would take them from an orthonormalised `M`.
function kernel_subspace(
        M::Matrix{ComplexF64}, c::Vector{ComplexF64},
    )::AffineSubspace{ComplexF64}
    svd = LA.svd(M; full = true)
    A = Matrix((@view svd.Vt[(size(M, 1) + 1):end, :])')
    b = all(iszero, c) ? zeros(ComplexF64, size(A, 1)) : svd \ c
    return AffineSubspace(IntrinsicDescription(A, b))
end

function orthonormal_rows(R::Matrix{ComplexF64})::Matrix{ComplexF64}
    size(R, 1) == 0 && return R
    return Matrix(LA.svd(R).Vt)
end

function orthonormal_rows_through!(
        R::Matrix{ComplexF64}, x::Vector{ComplexF64},
    )::Matrix{ComplexF64}
    k, n = size(R)
    k == 0 && return R
    k < n || throw(
        ArgumentError(
            "cannot build $k orthonormal rows orthogonal to a point in dimension $n",
        ),
    )
    x̂ = x ./ LA.norm(x)
    R .-= (R * x̂) * x̂'
    return Matrix(LA.svd(R).Vt)
end

const MEMBERSHIP_RETRIES = 2

# A query decided on the first attempt draws nothing here, so seeded runs without
# a failed path are unchanged.
function decide_membership!(query::Q, codes::Vector{MembershipCode.T})::Vector{MembershipCode.T} where {Q}
    for _ in 1:MEMBERSHIP_RETRIES
        idx = findall(==(MembershipCode.INCONCLUSIVE), codes)
        isempty(idx) && break
        codes[idx] = query(idx)
    end
    return codes
end

# Junk removal takes each set as complete: a point it could not place would count
# towards no component, and the decomposition verdict already reports a set that may
# miss points, with every dimension below it.
function is_contained(
        X::WitnessPoints, Y::WitnessSet, state::RegenerationState,
        run::RunSettings, atol::Float64, rtol::Float64,
    )::Vector{MembershipCode.T}
    P = solutions(X)
    (isempty(solutions(Y)) || isempty(P)) &&
        return fill(MembershipCode.NOT_MEMBER, length(P))
    codes = contained_codes(P, subspace(X), Y, state, run, atol, rtol)
    return decide_membership!(codes) do idx
        contained_codes(P[idx], subspace(X), Y, state, run, atol, rtol)
    end
end

function contained_codes(
        P::Vector{Vector{ComplexF64}}, LX::AffineSubspace, Y::WitnessSet,
        state::RegenerationState, run::RunSettings, atol::Float64, rtol::Float64,
    )::Vector{MembershipCode.T}
    rng = state.rng
    n = ambient_dim(subspace(Y))
    cY = codim(subspace(Y))
    projective = Y.geometry == Geometry.PROJECTIVE
    Rs = if projective
        [randn(rng, ComplexF64, cY, n) for _ in P]
    else
        A = membership_matrix(LX, subspace(Y), rng)
        fill(A, length(P))
    end
    chart = projective ? randn(rng, ComplexF64, n) : ComplexF64[]
    x0 = LA.normalize!(randn(rng, ComplexF64, n))
    gamma = random_gamma(rng)
    work = MembershipWork(
        Y, P, chart, gamma, x0, Rs, state.tracker_options, state.endgame_options,
        atol, rtol, true,
    )
    return run_membership(work, run, false)
end

# Row 1 fixes `u`, the last variable; the rows after the `k` random ones reuse X's.
function membership_matrix(
        LX::AffineSubspace, LY::AffineSubspace, rng::Random.MersenneTwister,
    )::Matrix{ComplexF64}
    n = ambient_dim(LY)
    cX = codim(LX)
    cY = codim(LY)
    k = cY - cX
    A = zeros(ComplexF64, cY, n)
    AX = extrinsic(LX).A
    A[1, n] = one(ComplexF64)
    for i in 2:(k + 1), j in 1:n
        A[i, j] = randn(rng, ComplexF64)
    end
    for i in 2:cX
        ℓ = k + i
        for j in 1:n
            A[ℓ, j] = AX[i, j]
        end
    end
    return A
end

membership_options(atol::Float64, rtol::Float64)::MembershipOptions = (;
    atol, rtol, tracker_options = TrackerOptions(), endgame_options = WITNESS_ENDGAME,
)

# A singular endpoint on a higher-dimensional set of the stage is junk, and any other
# is a point of a non-reduced component, which its path could not deliver. The query
# radius takes the endpoint's own accuracy, which near a singular point is far coarser
# than `rtol`.
function place_singular_endpoints!(
        out::Vector{WitnessPoints}, F::System, geometry::Geometry.T,
        rng::Random.MersenneTwister, run::RunSettings, atol::Float64, rtol::Float64,
    )::Nothing
    for c in eachindex(out)
        E = out[c].singular
        isempty(E) && continue
        higher = [u_transform(out[k], F, geometry) for k in 1:(c - 1) if degree(out[k]) > 0]
        for e in E
            x = e.point[1:(end - 1)]
            opts = membership_options(atol, max(rtol, e.rtol))
            on_higher = any(higher) do Y
                query(_) = membership_codes(
                    [x], Y, opts, nested_run(run, rand(rng, UInt32)), true,
                )
                only(decide_membership!(query, query(1))) == MembershipCode.MEMBER
            end
            on_higher || (out[c].lost_paths += 1)
        end
        empty!(E)
    end
    return nothing
end

# Takes each set as complete, as `is_contained` does.
function remove_contained_points!(
        out::Vector{<:WitnessSet}, rng::Random.MersenneTwister,
        run::RunSettings, atol::Float64, rtol::Float64,
    )
    stable_sort!(out, dim_greater)
    for i in eachindex(out)
        Wi = out[i]
        P = [Wi.R; Wi.inconclusive]
        isempty(P) && continue
        keep = trues(length(P))
        inconclusive = [falses(length(Wi.R)); trues(length(Wi.inconclusive))]
        for j in 1:(i - 1)
            dim(out[j]) > dim(Wi) || continue
            idx = findall(keep)
            isempty(idx) && break
            query(sub) = membership_codes(
                P[sub], out[j], membership_options(atol, rtol),
                nested_run(run, rand(rng, UInt32)), true,
            )
            codes = decide_membership!(query(idx)) do k
                query(idx[k])
            end
            for (k, code) in zip(idx, codes)
                code == MembershipCode.MEMBER && (keep[k] = false)
                code == MembershipCode.INCONCLUSIVE && (inconclusive[k] = true)
            end
        end
        out[i] = WitnessSet(
            Wi.F, Wi.L, P[keep .& .!inconclusive]; ambient_vars = Wi.ambient_vars,
            geometry = Wi.geometry, inconclusive = P[keep .& inconclusive],
            inconclusive_queries = Wi.inconclusive_queries,
            lost_paths = Wi.lost_paths, monodromy_stopped = Wi.monodromy_stopped,
        )
    end
    return nothing
end
