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

The run keywords `executor`, `seed` and `show_progress` apply as in [`solve`](@ref).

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

"""
    trace_test_on_slice(F, L, points, chart, rng, opts, run) -> TraceTestResult

The witness-set trace test of `points` on the slice `L` of `F`, with the sums taken on
`chart` (empty for affine points) and the translates drawn from `rng`. The one
implementation behind `trace_test(R)` of a subspace monodromy and NumericalAlgebraicGeometry's
`trace_test(W)`; it sums the [`slice_traces`](@ref) of the points.
"""
function trace_test_on_slice(
        F::System, L₀::AffineSubspace{ComplexF64},
        points::Vector{Vector{ComplexF64}}, chart::AffineChart,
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
        chart::AffineChart, rng::Random.AbstractRNG, run::RunSettings;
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

function trace_step(
        points::Vector{Vector{ComplexF64}}, chart::AffineChart,
        trace_vars::Int = isempty(points) ? 0 : length(first(points)),
    )::Float64
    charted = on_chart_points(points, chart)
    return trace_step([view(x, 1:trace_vars) for x in charted])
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

function point_error_single(
        ncache::NewtonCache, x::Vector{ComplexF64}, trace_vars::Int,
    )::Float64
    r = newton(ncache, x; max_iters = 1)
    isfinite(accuracy(r)) || return Inf
    sol = solution(r)
    max_d = 0.0
    @inbounds for i in 1:trace_vars
        d = abs(x[i] - sol[i])
        max_d = ifelse(isnan(d) || d > max_d, d, max_d)
    end
    (iszero(max_d) || !isfinite(max_d)) && return max_d
    inv_m = inv(max_d)
    s2 = 0.0
    @inbounds for i in 1:trace_vars
        s2 += abs2((x[i] - sol[i]) * inv_m)
    end
    return max_d * sqrt(s2)
end

function point_errors!(
        ncache::NewtonCache, L::AffineSubspace{ComplexF64},
        C::Vector{Vector{ComplexF64}}, trace_vars::Int,
    )::Vector{Float64}
    set_subspace!(ncache, L)
    errs = Vector{Float64}(undef, length(C))
    @inbounds for idx in eachindex(C)
        errs[idx] = point_error_single(ncache, C[idx], trace_vars)
    end
    return errs
end

mutable struct PencilErrorState
    const ncache::NewtonCache
    current_step::Int
end

struct PencilErrorWork <: PathWork{Float64}
    system::System
    chart::AffineChart
    step_id::Int
    subspace::AffineSubspace{ComplexF64}
    points::Vector{Vector{ComplexF64}}
    trace_vars::Int
end

path_worker(w::PencilErrorWork)::PencilErrorState =
    PencilErrorState(NewtonCache(SlicedSystem(w.system, w.subspace, w.chart)), w.step_id)

function (w::PencilErrorWork)(ws::PencilErrorState, idx::Int)::Float64
    if ws.current_step != w.step_id
        set_subspace!(ws.ncache, w.subspace)
        ws.current_step = w.step_id
    end
    return point_error_single(ws.ncache, w.points[idx], w.trace_vars)
end

"""
    pencil_points(F, L, points, chart, direction, steps, rng, run; tracker_options,
                  endgame_options, trace_vars, step_scale) -> Vector{PencilTranslate}

The `points` of `V(F) ∩ L` moved along a pencil of parallel translates of `L`, one
translate `L + t·s·direction` for each `t` in `steps`, where `s` is `step_scale` when
given (positive and finite) or [`trace_step`](@ref) of the points on `chart` (empty for
affine points), the step of [`slice_traces`](@ref). Entry `k`
holds `steps[k]`, the points on its translate in the order of `points` and on `chart`, and
at each the norm of one Newton step, which bounds its error to first order, or `Inf` where
that step is not finite. Each move starts at `L`, in the order of `steps`, on a seed drawn
from `rng`, and a step of zero moves nothing: with an empty `chart` its entry holds
`points` itself, not a copy. Empty when a move loses a point or arrives with two on one. `L` has
positive codimension, `direction` length `codim(L)`, and the steps are finite.
"""
function pencil_points(
        F::System, L₀::AffineSubspace{ComplexF64}, points::Vector{Vector{ComplexF64}},
        chart::AffineChart, direction::Vector{ComplexF64},
        steps::Vector{Float64},
        rng::Random.AbstractRNG, run::RunSettings;
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
        trace_vars::Int = nvariables(F),
        step_scale::Float64 = NaN,
    )::Vector{PencilTranslate}
    isempty(points) && throw(ArgumentError("a pencil needs at least one point."))
    codim(L₀) > 0 || throw(ArgumentError("a slice of codimension zero has no translates."))
    length(direction) == codim(L₀) || throw(
        ArgumentError("the direction has length $(length(direction)), not codim(L) = $(codim(L₀))."),
    )
    all(isfinite, steps) || throw(ArgumentError("the steps $steps are not all finite."))
    check_option(1 <= trace_vars <= nvariables(F), :trace_vars, trace_vars, "in 1:$(nvariables(F))")
    isnan(step_scale) || check_option(0 < step_scale < Inf, :step_scale, step_scale, "positive and finite")
    charted_points = on_chart_points(points, chart)
    s = isnan(step_scale) ? trace_step([view(x, 1:trace_vars) for x in charted_points]) : step_scale

    nsteps = length(steps)
    m = length(points)
    step_subspaces = Vector{AffineSubspace{ComplexF64}}(undef, nsteps)
    targets = AffineSubspace{ComplexF64}[]
    target_index = zeros(Int, nsteps)
    L₀_charted = homogenize_subspace(L₀, chart)
    for k in 1:nsteps
        t = steps[k]
        if iszero(t)
            step_subspaces[k] = L₀_charted
        else
            L_k = homogenize_subspace(translate(L₀, (t * s) * direction), chart)
            step_subspaces[k] = L_k
            push!(targets, L_k)
            target_index[k] = length(targets)
        end
    end

    prs = PathResult[]
    if !isempty(targets)
        move_seed = rand(rng, UInt32)
        for _ in 2:length(targets)
            rand(rng, UInt32)
        end
        prs = sweep_subspace_paths(
            F, points, L₀_charted => targets, RunSettings(run; seed = move_seed);
            tracker_options, endgame_options, stop = StopOnNonRegular(),
        )
        total_items = length(targets) * m
        (length(prs) == total_items && all(pr -> is_success(pr) && !is_singular(pr), prs)) ||
            return PencilTranslate[]
    end

    exec = executor(run)
    parallel_errors = m >= 32 && exec isa ThreadedExecutor && ntasks(exec) > 1
    ncache = NewtonCache(SlicedSystem(F, L₀_charted, chart))
    err_pool = WorkerPool(PencilErrorState[PencilErrorState(ncache, 0)])
    pencil = Vector{PencilTranslate}(undef, nsteps)
    for k in 1:nsteps
        t = steps[k]
        L = step_subspaces[k]
        if iszero(t)
            C = charted_points
        else
            offset = (target_index[k] - 1) * m
            R = Vector{ComplexF64}[solution(prs[offset + j]) for j in 1:m]
            m > 1 && length(clusters(R)) != m && return PencilTranslate[]
            C = on_chart_points(R, chart)
        end
        errs = if parallel_errors
            err_work = PencilErrorWork(F, chart, k, L, C, trace_vars)
            map_paths(exec, err_pool, err_work, 1:m)
        else
            point_errors!(ncache, L, C, trace_vars)
        end
        pencil[k] = (; step = t, points = C, errors = errs)
    end
    return pencil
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
    progress_flag = show_progress(run)
    tracker_options = opts.tracker_options
    endgame_options = opts.endgame_options
    n = nvariables(F)
    m = nparameters(F)

    verify_system = build_verification_system(
        expressions(F), collect(variables(F)), collect(parameters(F)), n, m,
    )

    # t = 0 and λ ≠ 0 keep the monodromy run on a different irreducible component.
    progress_flag && @info "Compute additional witnesses for completeness check..."

    rng = Random.MersenneTwister(s)
    qq = randn(rng, ComplexF64, m)
    nonzero_sols = Vector{ComplexF64}[x for x in sols if LA.norm(x) > 1.0e-12]
    pool_sols = isempty(nonzero_sols) ? sols : nonzero_sols
    k = min(n, length(pool_sols))
    qq_res = solve(
        F, Continuation(pool_sols[1:k], q0 => qq; tracker_options, endgame_options),
        RunSettings(; executor = run.executor, seed = rand(rng, UInt32), show_progress = progress_flag),
    )
    if nsolutions(qq_res) != k
        progress_flag && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end
    chosen = Vector{ComplexF64}[]
    Q = Matrix{ComplexF64}(undef, n, k)
    nq = 0
    v = Vector{ComplexF64}(undef, n)
    for x in solutions(qq_res)
        nx = LA.norm(x)
        nx > 1.0e-10 || continue
        copyto!(v, x)
        # Reorthogonalized modified Gram-Schmidt keeps basis orthogonality to machine eps.
        for _ in 1:2
            for j in 1:nq
                c = LA.dot(view(Q, :, j), v)
                @inbounds for i in 1:n
                    v[i] -= c * Q[i, j]
                end
            end
        end
        nv = LA.norm(v)
        if nv > 1.0e-8 * nx
            push!(chosen, x)
            nq += 1
            inv_nv = inv(nv)
            @inbounds for i in 1:n
                Q[i, nq] = v[i] * inv_nv
            end
            nq == n && break
        end
    end
    isempty(chosen) && return inconclusive
    M = Matrix{ComplexF64}(undef, length(chosen), n)
    @inbounds for (row, x) in enumerate(chosen), col in 1:n
        M[row, col] = x[col]
    end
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
        RunSettings(run; seed = rand(rng, UInt32)),
    )
    # The run ends on its heuristic stop or its cap; any other stop leaves the
    # witnesses on the second component unknown.
    return_code(additional_mres) in (
        MonodromyCode.SUCCESS, MonodromyCode.HEURISTIC_STOP, MonodromyCode.MAX_LOOPS_NO_PROGRESS,
    ) || begin
        progress_flag && @warn "The auxiliary monodromy run failed. Abort."
        return inconclusive
    end
    additional_sols = solutions(additional_mres)
    if progress_flag
        @info additional_mres
        @info "Computed $(length(additional_sols)) additional witnesses"
        @info "Compute trace using two parameter homotopies..."
    end

    S = [map(x -> [x; 0], sols); additional_sols]
    γ = randn(rng, ComplexF64)
    res1 = solve(
        verify_system,
        Continuation(S, [0.0; base_params] => [0.5 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = run.executor, seed = rand(rng, UInt32), show_progress = progress_flag),
    )
    S1 = solutions(res1)
    if length(S1) != length(S)
        progress_flag && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end

    res2 = solve(
        verify_system,
        Continuation(S1, [0.5 * γ; base_params] => [1.0 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = run.executor, seed = rand(rng, UInt32), show_progress = progress_flag),
    )
    S2 = solutions(res2)
    if length(S2) != length(S)
        progress_flag && @warn "Lost solution during parameter homotopy. Abort."
        return inconclusive
    end

    scale = sum(LA.norm, S) + sum(LA.norm, S1) + sum(LA.norm, S2)
    residual = trace_residual([sum(S) sum(S1) sum(S2)], scale)
    progress_flag && @info "Norm of trace: $residual"
    return trace_test_result(residual, opts.trace_tol, Inf, s)
end
