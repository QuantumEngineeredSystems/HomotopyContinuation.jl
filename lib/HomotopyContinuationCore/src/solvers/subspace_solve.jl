struct SubspaceRoute <: PathRoute
    system::System
    start::AffineSubspace{ComplexF64}
    target::AffineSubspace{ComplexF64}
    chart::AffineChart
    gamma::ComplexF64
    coords::SubspaceCoords.T
end

worker_pool(::SubspaceRoute)::WorkerPool{SubspaceTracker} =
    WorkerPool{SubspaceTracker}()

path_worker(plan::TrackingPlan{SubspaceRoute})::SubspaceTracker =
    subspace_worker(plan.route, plan.tracker_options, plan.endgame_options)

subspace_worker(
    r::SubspaceRoute, tracker_options::TrackerOptions, endgame_options::EndgameOptions,
)::SubspaceTracker = SubspaceTracker(
    r.system, r.start => r.target;
    chart = r.chart, gamma = r.gamma, coords = r.coords, tracker_options, endgame_options,
)

function SubspaceTracker(
        F::SystemLike, ends::Pair{<:AffineSubspace, <:AffineSubspace};
        chart::AffineChart = AffineChart(),
        gamma::Number = DEFAULT_GAMMA,
        coords::SubspaceCoords.T = SubspaceCoords.INTRINSIC,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )::SubspaceTracker
    check_parameter_free(F, "`SubspaceTracker`")
    start, target = first(ends), last(ends)
    check_subspace_pair(F, start, target)
    isempty(chart) || chart.nvars == nvariables(F) || throw(
        ArgumentError("The chart lives in $(chart.nvars) variables, expected $(nvariables(F))."),
    )
    resolved = resolved_coords(coords, start)
    ev = system_evaluator(F)
    charted = isempty(chart) ? ev : SystemEvaluator(AffineChartSystem(ev, chart))
    intrinsic_ev = resolved == SubspaceCoords.INTRINSIC ? charted : ev
    intrinsic = IntrinsicSubspaceHomotopy(intrinsic_ev, start => target; gamma)
    extrinsic = ExtrinsicSubspaceHomotopy(ev, start => target; gamma)
    eg = if resolved == SubspaceCoords.INTRINSIC
        endgame_tracker(intrinsic, tracker_options, endgame_options)
    elseif isempty(chart)
        endgame_tracker(extrinsic, tracker_options, endgame_options)
    else
        endgame_tracker(
            AffineChartHomotopy(extrinsic, chart), tracker_options, endgame_options,
        )
    end
    u = FSVec{ComplexF64}(zeros(ComplexF64, size(intrinsic)[2]))
    ws = SubspaceTracker(resolved, intrinsic, extrinsic, eg, u, chart, projective_groups(F, chart))
    check_subspace_dimensions(ws)
    return ws
end

track(T::SubspaceTracker, x₀::AbstractVector{<:Number})::PathResult =
    track_path!(T, convert(Vector{ComplexF64}, x₀), 0)

"""
    track_segment!(T::SubspaceTracker, x::Vector{ComplexF64}, seed::TrackSeed = TrackSeed()) -> Tuple{TrackerCode.T, TrackSeed}

Track the ambient point `x` from `t = 1` to `t = 0` without running the endgame, using
`T`'s underlying path tracker. Updates `x` in place to the ambient endpoint on
`TrackerCode.SUCCESS` and returns `(code, track_seed)` for chaining subsequent segments.
"""
function track_segment!(
        T::SubspaceTracker, x::Vector{ComplexF64}, seed::TrackSeed = TrackSeed(),
    )::Tuple{TrackerCode.T, TrackSeed}
    tr = T.tracker.tracker
    isempty(T.chart) || on_chart!(x, T.chart)
    if T.coords == SubspaceCoords.INTRINSIC
        intrinsic_coordinates!(T.u, T.intrinsic, x, complex(1.0))
        code = track!(tr, T.u, 1.0 => 0.0, seed)
        code == TrackerCode.SUCCESS &&
            ambient_coordinates!(x, T.intrinsic, current_point(tr), complex(0.0))
        return code, track_seed(tr)
    end
    code = track!(tr, x, 1.0 => 0.0, seed)
    code == TrackerCode.SUCCESS && copyto!(x, current_point(tr))
    return code, track_seed(tr)
end

function track!(
        T::SubspaceTracker, x::Vector{ComplexF64},
        interval::Pair{<:Number, <:Number}, seed::TrackSeed = TrackSeed(),
    )::EndgameCode.T
    eg = T.tracker
    t₁ = ComplexF64(first(interval))
    t₀ = ComplexF64(last(interval))
    isempty(T.chart) || on_chart!(x, T.chart)
    if T.coords == SubspaceCoords.INTRINSIC
        intrinsic_coordinates!(T.u, T.intrinsic, x, t₁)
        code = track!(eg, T.u, t₁ => t₀, seed)
        code == EndgameCode.SUCCESS &&
            ambient_coordinates!(x, T.intrinsic, solution(eg), t₀)
        return code
    end
    code = track!(eg, x, t₁ => t₀, seed)
    if code == EndgameCode.SUCCESS
        copyto!(x, solution(eg))
        if !isempty(T.chart) && !is_singular(eg)
            on_chart!(x, T.chart)
        end
    end
    return code
end

track!(T::SubspaceTracker, x::Vector{ComplexF64}, seed::TrackSeed = TrackSeed())::EndgameCode.T =
    track!(T, x, 1.0 => 0.0, seed)

function PathResult(T::SubspaceTracker)::PathResult
    pr = PathResult(T.tracker; projective_groups = T.projective_groups)
    if T.coords == SubspaceCoords.INTRINSIC
        return to_ambient(pr, T.intrinsic)
    end
    if !isempty(T.chart) && is_success(pr) && !is_singular(pr)
        sol = copy(pr.solution)
        on_chart!(sol, T.chart)
        pr = update_path_result(pr; solution = sol)
    end
    return pr
end

accuracy(T::SubspaceTracker)::Float64 = accuracy(T.tracker)
track_seed(T::SubspaceTracker)::TrackSeed = track_seed(T.tracker)
is_singular(T::SubspaceTracker)::Bool = is_singular(T.tracker)
accepted_steps(T::SubspaceTracker)::Int = accepted_steps(T.tracker)
rejected_steps(T::SubspaceTracker)::Int = rejected_steps(T.tracker)
endgame_steps(T::SubspaceTracker)::Int = endgame_steps(T.tracker)
used_extended_precision(T::SubspaceTracker)::Bool = used_extended_precision(T.tracker)
LA.cond(T::SubspaceTracker)::Float64 = LA.cond(T.tracker)
residual(T::SubspaceTracker)::Float64 = residual(T.tracker)

function set_parameters!(
        T::SubspaceTracker, ends::Pair{<:AffineSubspace, <:AffineSubspace},
    )::Nothing
    if T.coords == SubspaceCoords.INTRINSIC
        set_parameters!(T.intrinsic, ends)
    else
        set_parameters!(T.extrinsic, ends)
    end
    return nothing
end

# Copied: the caller's `starts` outlives the result and a sweep reuses it per target.
function track_path!(
        ws::AmbientWorkerState, x₀::Vector{ComplexF64}, k::Int,
        groups::Vector{Vector{Int}} = Vector{Int}[],
    )::PathResult
    track!(ws.tracker, x₀)
    return PathResult(
        ws.tracker; path_number = k, start_solution = copy(x₀), projective_groups = groups,
    )
end

function track_path!(
        ws::SubspaceTracker, x₀::Vector{ComplexF64}, k::Int,
        groups::Vector{Vector{Int}} = ws.projective_groups,
    )::PathResult
    if ws.coords == SubspaceCoords.EXTRINSIC
        track!(ws.tracker, x₀)
        return PathResult(
            ws.tracker; path_number = k, start_solution = copy(x₀),
            projective_groups = groups,
        )
    end
    intrinsic_coordinates!(ws.u, ws.intrinsic, x₀, complex(1.0))
    track!(ws.tracker, ws.u)
    pr = PathResult(
        ws.tracker; path_number = k, start_solution = copy(x₀),
        projective_groups = groups,
    )
    return to_ambient(pr, ws.intrinsic)
end

function check_subspace_pair(
        F::SystemLike, V::AffineSubspace, W::AffineSubspace,
    )::Nothing
    check_subspace_pair(V, W)
    n = nvariables(F)
    ambient_dim(V) == n || throw(
        ArgumentError(
            "The subspaces live in dimension $(ambient_dim(V)), but the system has " *
                "$n variables.",
        ),
    )
    return nothing
end

# More equations than unknowns is a variety cut out by more equations than its
# codimension, which the least-squares Newton steps track; fewer leaves solution
# curves instead of points.
function check_subspace_dimensions(ws::SubspaceTracker)::Nothing
    m, n = size(ws.tracker.tracker.homotopy)
    regime = ws.coords == SubspaceCoords.INTRINSIC ? "intrinsic" : "extrinsic"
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

# The first worker is built here, because the dimension check reads its homotopy.
function init_subspace(
        G::System, starts::Vector{Vector{ComplexF64}},
        L_start::AffineSubspace{ComplexF64}, L_target::AffineSubspace{ComplexF64},
        chart::AffineChart, gamma::ComplexF64, groups::Vector{Vector{Int}},
        run::RunSettings{E}, alg::Union{Continuation{SubspaceEnds}, ParameterSweep},
    )::SolveCache{E} where {E <: AbstractExecutor}
    coords = resolved_coords(alg.coords, L_start)
    route = SubspaceRoute(G, L_start, L_target, chart, gamma, coords)
    plan = TrackingPlan(route, starts, groups, alg.common, run)
    worker = path_worker(plan)
    check_subspace_dimensions(worker)
    return SolveCache(run, plan, alg, WorkerPool([worker]))
end

# The chart rows are part of the tracked system, so a projective representative
# off the chart is not a solution of it.
function subspace_solve_setup(
        F::System, points::Vector{Vector{ComplexF64}},
        L_start::AffineSubspace, L_target::AffineSubspace, seed::UInt32,
    )::Tuple{AffineChart, ComplexF64}
    check_parameter_free(F, "A `Continuation` between subspaces")
    check_subspace_pair(F, L_start, L_target)
    check_start_length(points, nvariables(F))
    rng = Random.MersenneTwister(seed)
    gamma = random_gamma(rng)
    groups = Vector{Int}[
        g for g in projective_groups(F)
            if group_compatible_with_subspace(L_start, g) &&
            group_compatible_with_subspace(L_target, g)
    ]
    chart = isempty(groups) ? AffineChart() :
        conditioned_chart(rng, groups, nvariables(F), points)
    isempty(chart) || place_on_chart!(points, chart)
    return chart, gamma
end

function solve_cache(
        F::CloneableSystem, alg::Continuation{SubspaceEnds}, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    G = as_system(F)
    L₁, L₀ = alg.ends.start, alg.ends.target
    points = tracked_starts(alg)
    chart, gamma = subspace_solve_setup(G, points, L₁, L₀, run.seed)
    groups = projective_groups(F, chart)
    return init_subspace(G, points, L₁, L₀, chart, gamma, groups, run, alg)
end
