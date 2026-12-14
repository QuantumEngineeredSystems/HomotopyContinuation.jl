"""
    trace_test(R::MonodromyResult; trace_opts..., run...) -> TraceTestResult
    trace_test(F::System, xs, p; trace_opts..., run...) -> TraceTestResult

The trace test of a set of points[^LRS18]: move the slice through them to two parallel
translates and check that the sums of the points move affinely, which holds exactly when
the points are all the points of the slice on the components through them. The verdict is
the [`return_code`](@ref) of the returned [`TraceTestResult`](@ref): `COMPLETE` when the
[`trace_residual`](@ref) is below `trace_tol`, `INCOMPLETE` above `incomplete_tol`, and
`INCONCLUSIVE` in between, at either threshold, or when a point is lost on the way or the
residual is not finite. NumericalAlgebraicGeometry adds `trace_test(W)` for a witness set.

* `trace_test(R)` of a subspace monodromy whose in-run trace test collected a trace reads
  that residual at the run's `trace_tol`: `COMPLETE` or `INCONCLUSIVE`, never `INCOMPLETE`,
  since the in-run translates are not refined. It ignores every keyword and reports `R`'s
  seed. Any other subspace `R`, and one that returned `MonodromyCode.INCOMPLETE`, runs
  the witness-set test on its system, slice, solutions and chart.
* `trace_test(F, xs, p)`, and `trace_test(R)` of a parameter monodromy, test the points `xs`
  of the fiber of the parametric system `F` over `p` (del Campo and Rodriguez): an
  auxiliary monodromy run adds witnesses on a second component of an augmented system,
  and two parameter homotopies give the three sums. These forms return `COMPLETE` or
  `INCONCLUSIVE` only, and `COMPLETE` means complete on the components of the incidence
  variety through the points: for `F = [x^2 - p^2]` the single point `p` passes. They
  ignore `incomplete_tol`.

## Options

* `trace_tol = 1e-14`: the residual below which the points are complete. Positive and
  finite.
* `incomplete_tol = max(1e-6, trace_tol)`: the residual above which a point is
  missing. At least `trace_tol`. A test on a slice, `trace_test(W)` and `trace_test(R)`
  of a subspace run without a collected trace, raises it to a hundred times the
  residual that the errors of its points can cause, measured by one Newton step at
  each point, so the points' own error never reads as `INCOMPLETE`;
  `incomplete_tol(t)` reports the value used.
* `tracker_options = TrackerOptions()`: for every path the test tracks.
* `endgame_options = EndgameOptions()`: for the homotopies between slices or fibers; the
  auxiliary run of the parameter forms is a monodromy and has no endgame.
* `monodromy_options = MonodromyOptions()`: for the auxiliary run of the parameter forms.

The run keywords `executor`, `seed` and `show_progress` apply as in [`solve`](@ref). The
parameter forms track their two homotopies serially, so `executor` reaches only their
auxiliary run.

A [`MonodromyResult`](@ref) over a `CompositionSystem` or a `FixedParameterSystem` is an
`ArgumentError`: solve `System(F)` to test it.

[^LRS18]: Leykin, Rodriguez, Sottile. "Trace test." Arnold Math. J. 4.1 (2018).
"""
function trace_test end

"""
    TraceTestCode.COMPLETE
    TraceTestCode.INCONCLUSIVE
    TraceTestCode.INCOMPLETE

The verdict of a [`trace_test`](@ref): `COMPLETE` when the residual is below `trace_tol`,
`INCOMPLETE` when it is above `incomplete_tol`, which proves a point missing, and
`INCONCLUSIVE` otherwise, which includes a point lost on the way, a failed auxiliary run
and a residual that is not finite.
"""
@enumx TraceTestCode::Int8 begin
    COMPLETE
    INCONCLUSIVE
    INCOMPLETE
end

"""
    TraceTestResult

The outcome of a [`trace_test`](@ref): its [`return_code`](@ref), [`trace_residual`](@ref),
the thresholds [`trace_tol`](@ref) and [`incomplete_tol`](@ref) the verdict was reached
at, and [`statistics`](@ref) with the key `seed`.
"""
struct TraceTestResult
    code::TraceTestCode.T
    residual::Float64
    trace_tol::Float64
    incomplete_tol::Float64
    seed::UInt32
end

return_code(t::TraceTestResult)::TraceTestCode.T = t.code

"""
    statistics(t::TraceTestResult) -> NamedTuple

The seed of the run that reached the verdict, under the key `seed`.
"""
statistics(t::TraceTestResult)::@NamedTuple{seed::UInt32} = (; seed = t.seed)

"""
    trace_residual(t::TraceTestResult) -> Float64

The second difference of the sums of the points on three equally spaced parallel
slices, over the sum of the norms of all these points. It vanishes for a complete
witness set, up to the points' relative accuracy, and does not depend on the scale of
the coordinates. `NaN` when the verdict is `INCONCLUSIVE` because a point was lost, the
auxiliary run failed or the residual was not finite.
"""
trace_residual(t::TraceTestResult)::Float64 = t.residual

"""
    trace_tol(t::TraceTestResult) -> Float64

The residual below which `t` says `COMPLETE`.
"""
trace_tol(t::TraceTestResult)::Float64 = t.trace_tol

"""
    incomplete_tol(t)

The residual above which a trace test says `INCOMPLETE`: for a [`TraceTestResult`](@ref),
the threshold its verdict was reached at, `Inf` for the parameter forms and a stored
verdict, which never say `INCOMPLETE`.
"""
function incomplete_tol end

incomplete_tol(t::TraceTestResult)::Float64 = t.incomplete_tol

function Base.show(io::IO, t::TraceTestResult)
    print(io, "TraceTestResult: ", t.code)
    isnan(t.residual) || print(io, ", residual ", t.residual)
    return nothing
end

const TraceTestOptions = @NamedTuple{
    trace_tol::Float64, incomplete_tol::Float64, tracker_options::TrackerOptions,
    endgame_options::EndgameOptions, monodromy_options::MonodromyOptions,
}

"""
    trace_test_settings(; trace_opts..., run...) -> Tuple{NamedTuple, RunSettings}

The options of a [`trace_test`](@ref), checked, and its run settings. Every form of
`trace_test`, in either package, reads its keywords here.
"""
function trace_test_settings(;
        trace_tol::Real = 1.0e-14, incomplete_tol::Real = max(INCOMPLETE_TRACE_TOL, trace_tol),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
        monodromy_options::MonodromyOptions = MonodromyOptions(), run...,
    )
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    incomplete_tol >= trace_tol || throw(
        ArgumentError(
            "`incomplete_tol` ($incomplete_tol) must be at least `trace_tol` ($trace_tol).",
        ),
    )
    opts = (;
        trace_tol = Float64(trace_tol), incomplete_tol = Float64(incomplete_tol),
        tracker_options, endgame_options, monodromy_options,
    )
    return opts, RunSettings(; run...)
end

# The boundaries belong to `INCONCLUSIVE`, and a residual that is not finite decides
# nothing.
function trace_test_result(
        residual::Float64, trace_tol::Float64, incomplete_tol::Float64, seed::UInt32,
    )::TraceTestResult
    isfinite(residual) ||
        return TraceTestResult(TraceTestCode.INCONCLUSIVE, NaN, trace_tol, incomplete_tol, seed)
    code = residual < trace_tol ? TraceTestCode.COMPLETE :
        residual > incomplete_tol ? TraceTestCode.INCOMPLETE : TraceTestCode.INCONCLUSIVE
    return TraceTestResult(code, residual, trace_tol, incomplete_tol, seed)
end

# A regular endpoint near a singular one is still a witness point, so each path is
# judged on its own endgame: at zero tolerance only an identical singular endpoint
# merges with it. Two regular paths on one point mean a path jumped: one copy is
# kept and the caller counts the other.
function all_distinct_default_cluster(R::Vector{Vector{ComplexF64}})::Bool
    m = length(R)
    @inbounds for j in 2:m, i in 1:(j - 1)
        points_match(InfNorm(), R[i], R[j], 0.0, 0.0, DEFAULT_CLUSTER_ATOL, DEFAULT_CLUSTER_RTOL) &&
            return false
    end
    return true
end

"""
    arrived_points(r::Result) -> Vector{Vector{ComplexF64}}

The distinct nonsingular endpoints of `r`, each once and in the order of the first path
that reaches it: the points a move of witness points delivers. A caller compares their
number with the number of paths to count the lost ones.
"""
function arrived_points(res::Result)::Vector{Vector{ComplexF64}}
    paths = any(pr -> pr.singular, path_results(res)) ?
        path_results(recluster(res; atol = 0.0, rtol = 0.0)) : path_results(res)
    R = Vector{ComplexF64}[solution(pr) for pr in paths if is_nonsingular(pr)]
    length(R) <= 1 && return R
    if length(R) <= 32 && all_distinct_default_cluster(R)
        return R
    end
    return R[first.(clusters(R))]
end

"""
    trace_test_on_slice(F, L, points, chart, rng, opts, run) -> TraceTestResult

The witness-set trace test of `points` on the slice `L` of `F`, with the sums taken on
`chart` (empty for affine points) and the translates drawn from `rng`. The one
implementation behind `trace_test(R)` of a subspace monodromy and NumericalAlgebraicGeometry's
`trace_test(W)`; it sums the [`slice_traces`](@ref) of the points.
"""
function trace_test_on_slice(
        F::System, L₀::AffineSubspace{ComplexF64},
        points::Vector{Vector{ComplexF64}}, chart::Union{Vector{ComplexF64}, AffineChart},
        rng::Random.AbstractRNG, opts::TraceTestOptions, run::RunSettings;
        trace_vars::Int = nvariables(F),
    )::TraceTestResult
    isempty(points) && throw(ArgumentError("the trace test needs at least one point."))
    check_option(1 <= trace_vars <= nvariables(F), :trace_vars, trace_vars, "in 1:$(nvariables(F))")
    s = seed(run)
    # A slice of codimension zero has no translate, and isolated points are complete
    # on the components through them.
    codim(L₀) == 0 && return trace_test_result(0.0, opts.trace_tol, opts.incomplete_tol, s)
    T = slice_traces(
        F, L₀, points, chart, rng, run; opts.tracker_options, opts.endgame_options, trace_vars,
    )
    isempty(T.traces) && return trace_test_result(NaN, opts.trace_tol, opts.incomplete_tol, s)
    scale = sum(T.norms)
    residual = trace_residual(sum(T.traces), scale)
    # Below a hundred times the residual the points' own errors can cause, a residual
    # proves no point missing.
    bound = 100 * sum(T.errors) / scale
    threshold = isfinite(bound) ? max(opts.incomplete_tol, bound) : Inf
    return trace_test_result(residual, opts.trace_tol, threshold, s)
end

const SliceTraces = @NamedTuple{
    traces::Vector{Matrix{ComplexF64}}, norms::Vector{Float64}, errors::Vector{Float64},
}

"""
    slice_traces(F, L, points, chart, rng, run; tracker_options, endgame_options,
                 step_scale = 1.0)
        -> @NamedTuple{traces::Vector{Matrix{ComplexF64}}, norms::Vector{Float64},
                       errors::Vector{Float64}}

The witness-set trace test of `points` on the slice `L` of `F`, point by point. The slice
moves by `step_scale` times the median norm of the points, in a direction drawn from
`rng`, to two parallel translates, and `traces[i] = [x₋ x₀ x₊]` holds `points[i]` on the
three slices, on `chart` (empty for affine points). `norms[i]` is the sum of their norms,
and `errors[i] = e₋ + 2e₀ + e₊` bounds the error of their second difference to first
order, each `e` the norm of one Newton step at the point. For a set `S` of the points,
`trace_residual(sum(traces[S]), sum(norms[S]))` is its trace residual, which vanishes
when `S` holds every point of the slice on the components through it, so a subset whose
residual vanishes is a union of components. All three are empty when a point is lost on
the way. `L` has positive codimension and `step_scale` is positive and finite.
"""
function slice_traces(
        F::System, L₀::AffineSubspace{ComplexF64}, points::Vector{Vector{ComplexF64}},
        chart::Union{Vector{ComplexF64}, AffineChart}, rng::Random.AbstractRNG, run::RunSettings;
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(), step_scale::Float64 = 1.0,
        trace_vars::Int = nvariables(F),
    )::SliceTraces
    isempty(points) && throw(ArgumentError("the trace test needs at least one point."))
    codim(L₀) > 0 || throw(ArgumentError("a slice of codimension zero has no translates."))
    check_option(0 < step_scale < Inf, :step_scale, step_scale, "positive and finite")
    check_option(1 <= trace_vars <= nvariables(F), :trace_vars, trace_vars, "in 1:$(nvariables(F))")
    direction = LA.normalize!(randn(rng, ComplexF64, codim(L₀)))
    P = pencil_points(
        F, L₀, points, chart, direction, [step_scale, -step_scale, 0.0], rng, run;
        tracker_options, endgame_options, trace_vars,
    )
    isempty(P) && return (; traces = Matrix{ComplexF64}[], norms = Float64[], errors = Float64[])
    C₁, C₋₁, C₀ = (T.points for T in P)
    traces = [
        hcat(view(C₋₁[i], 1:trace_vars), view(C₀[i], 1:trace_vars), view(C₁[i], 1:trace_vars))
            for i in eachindex(C₀)
    ]
    norms = [
        LA.norm(view(C₋₁[i], 1:trace_vars)) + LA.norm(view(C₀[i], 1:trace_vars)) +
            LA.norm(view(C₁[i], 1:trace_vars)) for i in eachindex(C₀)
    ]
    errors = P[2].errors .+ 2 .* P[3].errors .+ P[1].errors
    return (; traces, norms, errors)
end

on_chart_points(X::Vector{Vector{ComplexF64}}, chart::AffineChart)::Vector{Vector{ComplexF64}} =
    isempty(chart) ? X : map(X) do x
        y = copy(x)
        on_chart!(y, chart)
        return y
end

"""
    PencilTranslate = @NamedTuple{step::Float64, points::Vector{Vector{ComplexF64}},
                                  errors::Vector{Float64}}

One translate of a pencil of slices, as [`pencil_points`](@ref) returns it: its `step`, the
points on it, and the error bound of each point.
"""
const PencilTranslate = @NamedTuple{
    step::Float64, points::Vector{Vector{ComplexF64}}, errors::Vector{Float64},
}

mutable struct PencilIntrinsicState
    const homotopy::IntrinsicSubspaceHomotopy
    const tracker::EndgameTracker
    const u::FSVec{ComplexF64}
    const projective_groups::Vector{Vector{Int}}
    current_target::Int
end

mutable struct PencilExtrinsicState
    const homotopy::ExtrinsicSubspaceHomotopy
    const tracker::EndgameTracker
    const projective_groups::Vector{Vector{Int}}
    current_target::Int
end

struct PencilIntrinsicWork <: PathWork{PathResult}
    system::System
    start::AffineSubspace{ComplexF64}
    targets::Vector{AffineSubspace{ComplexF64}}
    starts::Vector{Vector{ComplexF64}}
    chart::AffineChart
    gamma::ComplexF64
    projective_groups::Vector{Vector{Int}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

struct PencilExtrinsicWork <: PathWork{PathResult}
    system::System
    start::AffineSubspace{ComplexF64}
    targets::Vector{AffineSubspace{ComplexF64}}
    starts::Vector{Vector{ComplexF64}}
    chart::AffineChart
    gamma::ComplexF64
    projective_groups::Vector{Vector{Int}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function check_pencil_dimensions(eg::EndgameTracker, regime::String)::Nothing
    m, n = size(eg.tracker.homotopy)
    m >= n || throw(
        ArgumentError(
            "The $regime subspace homotopy has $m equation(s) in $n unknown(s). " *
                "Tracking between subspaces requires at least as many equations as " *
                "unknowns; check the dimension of the subspaces against the number " *
                "of equations.",
        ),
    )
    return nothing
end

function path_worker(w::PencilIntrinsicWork)::PencilIntrinsicState
    ev = system_evaluator(w.system)
    charted = isempty(w.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, w.chart))
    H = IntrinsicSubspaceHomotopy(charted, w.start => w.targets[1]; gamma = w.gamma)
    eg = endgame_tracker(H, w.tracker_options, w.endgame_options)
    check_pencil_dimensions(eg, "intrinsic")
    u = FSVec{ComplexF64}(zeros(ComplexF64, size(H)[2]))
    return PencilIntrinsicState(H, eg, u, w.projective_groups, 1)
end

function path_worker(w::PencilExtrinsicWork)::PencilExtrinsicState
    ev = system_evaluator(w.system)
    H = ExtrinsicSubspaceHomotopy(ev, w.start => w.targets[1]; gamma = w.gamma)
    eg = isempty(w.chart) ? endgame_tracker(H, w.tracker_options, w.endgame_options) :
        endgame_tracker(AffineChartHomotopy(H, w.chart), w.tracker_options, w.endgame_options)
    check_pencil_dimensions(eg, "extrinsic")
    return PencilExtrinsicState(H, eg, w.projective_groups, 1)
end

function retarget_pencil!(
        H::IntrinsicSubspaceHomotopy, target::AffineSubspace{ComplexF64},
    )::Nothing
    H.target = target
    H.path = cached_geodesic!(H.geodesics, intrinsic(H.start), intrinsic(target))
    H.a_minus_b .= intrinsic(H.start).b .- intrinsic(target).b
    H.offset .= intrinsic(target).b
    H.t_cache[] = complex(NaN)
    H.offset_t_cache[] = complex(NaN)
    H.taylor_t_cache[] = complex(NaN)
    return nothing
end

function retarget_pencil!(
        H::ExtrinsicSubspaceHomotopy, target::AffineSubspace{ComplexF64},
    )::Nothing
    H.target = target
    H.path = cached_geodesic!(H.geodesics, extrinsic(H.start), extrinsic(target))
    LA.mul!(H.b0, H.path.B_target, extrinsic(target).b)
    H.a_minus_b .= H.a0 .- H.b0
    H.offset .= H.b0
    H.t_cache[] = complex(NaN)
    H.offset_t_cache[] = complex(NaN)
    H.taylor_t_cache[] = complex(NaN)
    return nothing
end

function (w::PencilIntrinsicWork)(ws::PencilIntrinsicState, item::Int)::PathResult
    m = length(w.starts)
    t_idx = (item - 1) ÷ m + 1
    p_idx = (item - 1) % m + 1
    if ws.current_target != t_idx
        retarget_pencil!(ws.homotopy, w.targets[t_idx])
        ws.current_target = t_idx
    end
    x₀ = w.starts[p_idx]
    intrinsic_coordinates!(ws.u, ws.homotopy, x₀, complex(1.0))
    track!(ws.tracker, ws.u)
    pr = PathResult(ws.tracker; path_number = p_idx, start_solution = copy(x₀))
    return with_projective_groups(to_ambient(pr, ws.homotopy), ws.projective_groups)
end

function (w::PencilExtrinsicWork)(ws::PencilExtrinsicState, item::Int)::PathResult
    m = length(w.starts)
    t_idx = (item - 1) ÷ m + 1
    p_idx = (item - 1) % m + 1
    if ws.current_target != t_idx
        retarget_pencil!(ws.homotopy, w.targets[t_idx])
        ws.current_target = t_idx
    end
    x₀ = w.starts[p_idx]
    track!(ws.tracker, x₀)
    pr = PathResult(ws.tracker; path_number = p_idx, start_solution = copy(x₀))
    return with_projective_groups(pr, ws.projective_groups)
end

pencil_path_failed(pr::PathResult)::Bool = !is_success(pr) || pr.singular

function track_pencil_paths(
        exec::E, work::W, n::Int, show_progress::Bool,
    )::Vector{PathResult} where {E <: AbstractExecutor, W <: PathWork{PathResult}}
    pool = WorkerPool([path_worker(work)])
    return show_progress ? track_pencil_paths_progress(exec, pool, work, n) :
        map_paths(exec, pool, work, 1:n, NoReport(), pencil_path_failed)
end

@noinline function track_pencil_paths_progress(
        exec::E, pool::WorkerPool{S}, work::W, n::Int,
    )::Vector{PathResult} where {E <: AbstractExecutor, S, W <: PathWork{PathResult}}
    return map_paths(exec, pool, work, 1:n, path_report(make_progress(n)), pencil_path_failed)
end

function make_pencil_newton_cache(
        F::System, L::AffineSubspace{ComplexF64}, chart::AffineChart,
    )::Tuple{LinearRowsSystem{SystemEvaluator}, NewtonCache}
    E = extrinsic(L)
    lrs = LinearRowsSystem{SystemEvaluator}(
        system_evaluator(F),
        FSMat{ComplexF64}(collect(transpose(E.A))),
        FSVec{ComplexF64}(copy(E.b)),
        chart,
    )
    return lrs, newton_cache(SystemEvaluator(lrs))
end

function update_linear_rows!(
        lrs::LinearRowsSystem{SystemEvaluator}, L::AffineSubspace{ComplexF64},
    )::Nothing
    E = extrinsic(L)
    k, n = size(E.A)
    @inbounds for j in 1:n, i in 1:k
        lrs.Aᵗ[j, i] = E.A[i, j]
    end
    copyto!(lrs.b, E.b)
    return nothing
end

function point_errors!(
        ncache::NewtonCache, lrs::LinearRowsSystem{SystemEvaluator},
        L::AffineSubspace{ComplexF64}, C::Vector{Vector{ComplexF64}}, trace_vars::Int,
    )::Vector{Float64}
    update_linear_rows!(lrs, L)
    errs = Vector{Float64}(undef, length(C))
    @inbounds for idx in eachindex(C)
        x = C[idx]
        r = newton(ncache, x; max_iters = 1)
        if isfinite(accuracy(r))
            sol = solution(r)
            max_d = 0.0
            for i in 1:trace_vars
                d = abs(x[i] - sol[i])
                max_d = ifelse(isnan(d) || d > max_d, d, max_d)
            end
            if iszero(max_d) || !isfinite(max_d)
                errs[idx] = max_d
            else
                inv_m = inv(max_d)
                s2 = 0.0
                for i in 1:trace_vars
                    s2 += abs2((x[i] - sol[i]) * inv_m)
                end
                errs[idx] = max_d * sqrt(s2)
            end
        else
            errs[idx] = Inf
        end
    end
    return errs
end

"""
    pencil_points(F, L, points, chart, direction, steps, rng, run; tracker_options,
                  endgame_options) -> Vector{PencilTranslate}

The `points` of `V(F) ∩ L` moved along a pencil of parallel translates of `L`, one
translate `L + t·s·direction` for each `t` in `steps`, where `s` is the median norm of the
points on `chart` (empty for affine points), the step of [`slice_traces`](@ref). Entry `k`
holds `steps[k]`, the points on its translate in the order of `points` and on `chart`, and
at each the norm of one Newton step, which bounds its error to first order, or `Inf` where
that step is not finite. Each move starts at `L`, in the order of `steps`, on a seed drawn
from `rng`, and a step of zero moves nothing: with an empty `chart` its entry holds
`points` itself, not a copy. Empty when a move loses a point or arrives with two on one. `L` has
positive codimension, `direction` length `codim(L)`, and the steps are finite.
"""
function pencil_points(
        F::System, L₀::AffineSubspace{ComplexF64}, points::Vector{Vector{ComplexF64}},
        chart_in::Union{Vector{ComplexF64}, AffineChart}, direction::Vector{ComplexF64},
        steps::Vector{Float64},
        rng::Random.AbstractRNG, run::RunSettings;
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
        trace_vars::Int = nvariables(F),
    )::Vector{PencilTranslate}
    isempty(points) && throw(ArgumentError("a pencil needs at least one point."))
    codim(L₀) > 0 || throw(ArgumentError("a slice of codimension zero has no translates."))
    length(direction) == codim(L₀) || throw(
        ArgumentError("the direction has length $(length(direction)), not codim(L) = $(codim(L₀))."),
    )
    all(isfinite, steps) || throw(ArgumentError("the steps $steps are not all finite."))
    check_option(1 <= trace_vars <= nvariables(F), :trace_vars, trace_vars, "in 1:$(nvariables(F))")
    chart = chart_in isa AffineChart ? chart_in : AffineChart(chart_in)
    # On a single full-space chart `c·x = 1`, a translate `A x = b` is the linear
    # `(A - b cᵀ) x = 0`, which a projective move tracks between linear subspaces.
    full_projective = length(chart) == 1 && length(chart.groups[1]) == nvariables(F)
    on_chart_subspace(L::AffineSubspace{ComplexF64}) = !full_projective ? L :
        AffineSubspace(
            extrinsic(L).A - extrinsic(L).b * transpose(chart.normals[1]),
            zeros(ComplexF64, codim(L)),
        )
    charted_points = on_chart_points(points, chart)
    s = trace_step([view(x, 1:trace_vars) for x in charted_points])

    nsteps = length(steps)
    m = length(points)
    step_subspaces = Vector{AffineSubspace{ComplexF64}}(undef, nsteps)
    targets = AffineSubspace{ComplexF64}[]
    target_index = zeros(Int, nsteps)
    L₀_charted = on_chart_subspace(L₀)
    for k in 1:nsteps
        t = steps[k]
        if iszero(t)
            step_subspaces[k] = L₀_charted
        else
            L_k = on_chart_subspace(translate(L₀, (t * s) * direction))
            step_subspaces[k] = L_k
            push!(targets, L_k)
            target_index[k] = length(targets)
        end
    end

    prs = PathResult[]
    if !isempty(targets)
        check_parameter_free(F, "A `Continuation` between subspaces")
        check_subspace_pair(F, L₀, targets[1])
        check_start_length(points, nvariables(F))
        move_rng = Random.Xoshiro(rand(rng, UInt32))
        for _ in 2:length(targets)
            rand(rng, UInt32)
        end
        gamma = random_gamma(move_rng)
        move_groups = Vector{Int}[
            g for g in projective_groups(F)
                if group_compatible_with_subspace(L₀, g) &&
                group_compatible_with_subspace(targets[1], g)
        ]
        move_chart = isempty(move_groups) ? AffineChart() :
            random_affine_chart(move_rng, move_groups, nvariables(F))
        starts = if !isempty(move_chart)
            copied = Vector{ComplexF64}[copy(p) for p in points]
            place_on_chart!(copied, move_chart)
            copied
        else
            points
        end
        groups = projective_groups(F, move_chart)
        coords = resolved_coords(SubspaceCoords.AUTO, L₀)
        total_items = length(targets) * m
        prs = if coords == SubspaceCoords.INTRINSIC
            work_in = PencilIntrinsicWork(
                F, L₀, targets, starts, move_chart, gamma, groups, tracker_options, endgame_options,
            )
            track_pencil_paths(run.executor, work_in, total_items, run.show_progress)
        else
            work_ex = PencilExtrinsicWork(
                F, L₀, targets, starts, move_chart, gamma, groups, tracker_options, endgame_options,
            )
            track_pencil_paths(run.executor, work_ex, total_items, run.show_progress)
        end
        length(prs) == total_items || return PencilTranslate[]
        for pr in prs
            pencil_path_failed(pr) && return PencilTranslate[]
        end
    end

    lrs, ncache = make_pencil_newton_cache(F, L₀_charted, chart)
    pencil = Vector{PencilTranslate}(undef, nsteps)
    for k in 1:nsteps
        t = steps[k]
        L = step_subspaces[k]
        if iszero(t)
            C = charted_points
        else
            offset = (target_index[k] - 1) * m
            R = Vector{ComplexF64}[solution(prs[offset + j]) for j in 1:m]
            if m > 1
                if m <= 32
                    all_distinct_default_cluster(R) || return PencilTranslate[]
                else
                    length(clusters(R)) == m || return PencilTranslate[]
                end
            end
            C = on_chart_points(R, chart)
        end
        pencil[k] = (; step = t, points = C, errors = point_errors!(ncache, lrs, L, C, trace_vars))
    end
    return pencil
end

# The 2-norm of one Newton step at each point of `C` on `V(F) ∩ L`, its error to first
# order; `Inf` for a step that is not finite.
function point_errors(
        F::System, L::AffineSubspace{ComplexF64}, chart::AffineChart,
        C::Vector{Vector{ComplexF64}}, trace_vars::Int = nvariables(F),
    )::Vector{Float64}
    lrs, ncache = make_pencil_newton_cache(F, L, chart)
    return point_errors!(ncache, lrs, L, C, trace_vars)
end

function trace_test(R::MonodromyResult; kwargs...)::TraceTestResult
    opts, run = trace_test_settings(; kwargs...)
    return trace_test(R, opts, run)
end

function trace_test(
        R::MonodromyResult{<:System, AffineSubspace{ComplexF64}}, opts::TraceTestOptions,
        run::RunSettings,
    )::TraceTestResult
    stats = statistics(R)
    # A run that returned `INCOMPLETE` had this test confirm it.
    if stats.trace_collected && return_code(R) != MonodromyCode.INCOMPLETE
        return trace_test_result(R.trace_residual, R.trace_tol, Inf, stats.seed)
    end
    return trace_test_on_slice(
        system(R), base_point(R), solutions(R), chart(R),
        Random.Xoshiro(seed(run)), opts, run,
    )
end

function trace_test(
        R::MonodromyResult{<:System, Vector{ComplexF64}}, opts::TraceTestOptions,
        run::RunSettings,
    )::TraceTestResult
    sols = solutions(R)
    isempty(sols) && throw(ArgumentError("the trace test needs at least one point."))
    F = system(R)
    c = chart(R)
    G = isempty(c) ? F : rebuild_sliced(F, full_subspace(nvariables(F)), c)
    return trace_test(G, sols, base_point(R), opts, run)
end

trace_test(R::MonodromyResult, ::TraceTestOptions, ::RunSettings) = throw(
    ArgumentError(
        "the trace test of a monodromy result needs it over a `System`, but it is over a " *
            "`$(nameof(typeof(system(R))))`; solve `System(F)` to test it.",
    ),
)

function trace_test(
        F::System, xs::AbstractVector{<:AbstractVector{<:Number}}, p::AbstractVector{<:Number};
        kwargs...,
    )::TraceTestResult
    opts, run = trace_test_settings(; kwargs...)
    isempty(xs) && throw(ArgumentError("the trace test needs at least one point."))
    np = nparameters(F)
    np > 0 || throw(ArgumentError("the parameter trace test requires a system with parameters."))
    length(p) == np || throw(
        ArgumentError("expected $np parameter value(s), got $(length(p))."),
    )
    n = nvariables(F)
    all(x -> length(x) == n, xs) || throw(
        ArgumentError("each point for the trace test must have length $n."),
    )
    return trace_test(
        F, Vector{ComplexF64}[Vector{ComplexF64}(x) for x in xs], Vector{ComplexF64}(p),
        opts, run,
    )
end

# The augmented system `[F(x, p + λv); (Σᵢ aᵢxᵢ - 1)λ + t]` in `[x; λ]` with parameters
# `[t; p; v; a]` (del Campo and Rodriguez 2017).
function build_verification_system(
        polys::AbstractVector{Expression},
        x::AbstractVector{Expression}, p::AbstractVector{Expression}, n::Int, m::Int,
    )::System
    taken = Expression[x; p]
    fresh(name)::Expression = (w = unique_variable(name, taken, Expression[]); push!(taken, w); w)

    t = fresh(:t)
    λ = fresh(:λ)
    v = Expression[fresh(Symbol("v", map_subscripts(i))) for i in 1:m]
    a = Expression[fresh(Symbol("a", map_subscripts(i))) for i in 1:n]

    exprs = Expression[subs(f, p => p .+ λ .* v) for f in polys]
    push!(exprs, (sum(a .* x) - 1) * λ + t)
    return System(
        exprs; variables = Expression[x; λ], parameters = Expression[t; p; v; a],
    )
end

function zero_first_parameter_sampler(
        rng::Random.AbstractRNG, pp::AbstractVector,
    )::Vector{ComplexF64}
    return [0.0 + 0.0im; pp[2:end] .+ randn(rng, ComplexF64, length(pp) - 1)]
end

# Unreachable: the auxiliary system always has vector parameters.
function zero_first_parameter_sampler(::Random.AbstractRNG, ::AffineSubspace)
    throw(ArgumentError("the completeness verification sampler only supports vector parameters"))
end

function vanishes_on_fiber(
        a::Vector{ComplexF64}, xs::Vector{Vector{ComplexF64}},
    )::Bool
    for x in xs
        acc = zero(ComplexF64)
        @inbounds for i in eachindex(a, x)
            acc += a[i] * x[i]
        end
        abs(acc - 1.0) < 1.0e-6 || return false
    end
    return true
end

# Sums at `t = 0, γ/2, γ`. A residual above `trace_tol` is `INCONCLUSIVE`, never
# `INCOMPLETE`: on a reducible incidence variety a complete fiber can have a nonlinear
# trace.
function trace_test(
        F::System, sols::Vector{Vector{ComplexF64}}, q0::Vector{ComplexF64},
        opts::TraceTestOptions, run::RunSettings,
    )::TraceTestResult
    s = seed(run)
    inconclusive = trace_test_result(NaN, opts.trace_tol, Inf, s)
    show_progress = run.show_progress
    tracker_options = opts.tracker_options
    endgame_options = opts.endgame_options
    n = nvariables(F)
    m = nparameters(F)

    verify_system = build_verification_system(
        F.polys, collect(F.variables), collect(F.parameters), n, m,
    )

    # t = 0 and λ ≠ 0 keep the monodromy run on a different irreducible component.
    show_progress && @info "Compute additional witnesses for completeness check..."

    rng = Random.MersenneTwister(s)
    qq = randn(rng, ComplexF64, m)
    nonzero_sols = Vector{ComplexF64}[x for x in sols if LA.norm(x) > 1.0e-12]
    pool_sols = isempty(nonzero_sols) ? sols : nonzero_sols
    k = min(n, length(pool_sols))
    qq_res = solve(
        F, Continuation(pool_sols[1:k], q0 => qq; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    if nsolutions(qq_res) != k
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end
    chosen = Vector{ComplexF64}[]
    M = zeros(ComplexF64, 0, n)
    for x in solutions(qq_res)
        LA.norm(x) > 1.0e-10 || continue
        M_cand = vcat(M, transpose(x))
        if LA.rank(M_cand; rtol = 1.0e-8) > size(M, 1)
            push!(chosen, x)
            M = M_cand
        end
    end
    isempty(chosen) && return inconclusive
    a0 = M \ ones(ComplexF64, size(M, 1))
    # If `a0 ⋅ x = 1` already holds across the `q0` fiber too (as on a projective chart
    # `c ⋅ x = 1` or a fixed linear equation of `F`), `(a0 ⋅ x - 1) λ` vanishes on the
    # fiber; drop one point so the nullspace supplies a transverse hyperplane.
    if size(M, 1) == n && n >= 2 && vanishes_on_fiber(a0, pool_sols)
        pop!(chosen)
        M = M[1:(end - 1), :]
        a0 = M \ ones(ComplexF64, size(M, 1))
    end
    if size(M, 1) < n
        K = LA.nullspace(M)
        size(K, 2) > 0 && (a0 = a0 + K * randn(rng, ComplexF64, size(K, 2)))
    end
    (all(isfinite, a0) && LA.norm(M * a0 .- 1.0, Inf) < 1.0e-6) || return inconclusive
    Y = Vector{ComplexF64}[ComplexF64[x; 1.0] for x in chosen]
    base_params = [q0; qq .- q0; a0]

    additional_mres = solve(
        verify_system,
        Monodromy(
            Y, [0.0; base_params];
            parameter_sampler = zero_first_parameter_sampler, tracker_options,
            monodromy_options = opts.monodromy_options,
        ),
        with_seed(run, rand(rng, UInt32)),
    )
    # The run ends on its heuristic stop or its cap; any other stop leaves the
    # witnesses on the second component unknown.
    return_code(additional_mres) in (
        MonodromyCode.SUCCESS, MonodromyCode.HEURISTIC_STOP, MonodromyCode.MAX_LOOPS_NO_PROGRESS,
    ) || begin
        show_progress && @warn "The auxiliary monodromy run failed. Abort."
        return inconclusive
    end
    additional_sols = solutions(additional_mres)
    if show_progress
        @info additional_mres
        @info "Computed $(length(additional_sols)) additional witnesses"
        @info "Compute trace using two parameter homotopies..."
    end

    S = [map(x -> [x; 0], sols); additional_sols]
    γ = randn(rng, ComplexF64)
    res1 = solve(
        verify_system,
        Continuation(S, [0.0; base_params] => [0.5 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    S1 = solutions(res1)
    if length(S1) != length(S)
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end

    res2 = solve(
        verify_system,
        Continuation(S1, [0.5 * γ; base_params] => [1.0 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    S2 = solutions(res2)
    if length(S2) != length(S)
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end

    scale = sum(LA.norm, S) + sum(LA.norm, S1) + sum(LA.norm, S2)
    residual = trace_residual([sum(S) sum(S1) sum(S2)], scale)
    show_progress && @info "Norm of trace: $residual"
    return trace_test_result(residual, opts.trace_tol, Inf, s)
end
