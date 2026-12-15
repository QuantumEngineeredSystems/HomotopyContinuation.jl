# u-regeneration of Duff, Leykin and Rodriguez (https://arxiv.org/abs/2206.02869).

# A singular endpoint of a u-homotopy path, with its relative accuracy: a
# point on a higher-dimensional component or on a non-reduced one, which the stage
# tells apart once its higher-dimensional sets are known.
struct SingularEndpoint
    point::Vector{ComplexF64}
    rtol::Float64
end

mutable struct WitnessPoints
    L::AffineSubspace{ComplexF64}
    Lᵤ::AffineSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    singular::Vector{SingularEndpoint}
    inconclusive_queries::Int
    lost_paths::Int
    monodromy_stopped::Bool
end

WitnessPoints(L::AffineSubspace{ComplexF64}, Lᵤ::AffineSubspace{ComplexF64}, R::Vector{Vector{ComplexF64}}) =
    WitnessPoints(L, Lᵤ, R, SingularEndpoint[], 0, 0, false)

subspace(W::WitnessPoints) = W.L
subspace_u(W::WitnessPoints) = W.Lᵤ
solutions(W::WitnessPoints) = W.R
# The row `u = c` of `L` cuts no dimension off the set, which lies in x-space.
dim(W::WitnessPoints)::Int = codim(W.Lᵤ)
degree(W::WitnessPoints)::Int = length(W.R)
Base.push!(W::WitnessPoints, p::Vector{ComplexF64}) = push!(W.R, p)

# Kept while it reports a possible loss, so the report survives losing every point.
has_points(W::WitnessPoints)::Bool =
    degree(W) > 0 || W.inconclusive_queries > 0 || W.lost_paths > 0 || W.monodromy_stopped
has_points(W::WitnessSet)::Bool =
    degree(W) > 0 || !isempty(W.inconclusive) || return_code(W) != WitnessSetCode.SUCCESS

function x_subspace(W::WitnessPoints)::AffineSubspace{ComplexF64}
    E = extrinsic(W.Lᵤ)
    return AffineSubspace(ExtrinsicDescription(E.A[:, 1:(end - 1)], E.b; orthonormal = false))
end

strip_u(P::Vector{Vector{ComplexF64}}) = Vector{ComplexF64}[p[1:(end - 1)] for p in P]

function u_transform(W::WitnessPoints, F::System, geometry::Geometry.T)::WitnessSet
    return WitnessSet(
        F, x_subspace(W), strip_u(W.R); geometry, inconclusive_queries = W.inconclusive_queries,
        lost_paths = W.lost_paths, monodromy_stopped = W.monodromy_stopped,
    )
end

const FlagPair = Tuple{AffineSubspace{ComplexF64}, AffineSubspace{ComplexF64}}

# `map` cannot infer the `ComplexF64` element type through the constructor.
function get_flag(
        iter, L₀::AffineSubspace, rng::Random.MersenneTwister,
    )::Vector{FlagPair}
    A₀ = extrinsic(L₀).A          # orthonormal rows
    b₀ = extrinsic(L₀).b
    n = size(A₀, 1) + 1
    m = size(A₀, 2)

    Aᵤ = [A₀ zeros(ComplexF64, n - 1)]
    bᵤ = b₀
    # A linear `L₀` takes `c = 0`, so the flag stays linear for a projective run.
    c = is_linear(L₀) ? zero(ComplexF64) : randn(rng, ComplexF64)
    A = [zeros(ComplexF64, 1, m) one(ComplexF64); A₀ zeros(ComplexF64, n - 1)]
    b = [c; b₀]

    return map(iter) do i
        idx = i <= n - 1 ? (i:(n - 1)) : (n:(n - 1))
        Eᵤ = ExtrinsicDescription(Aᵤ[idx, :], bᵤ[idx]; orthonormal = true)
        Lᵤ = AffineSubspace(Eᵤ)
        rows = [1; idx .+ 1]
        E = ExtrinsicDescription(A[rows, :], b[rows]; orthonormal = true)
        L = AffineSubspace(E)
        return (L, Lᵤ)
    end
end

# The first row of a flag's slice is `u = c`.
u_value(L::AffineSubspace)::ComplexF64 = extrinsic(L).b[1]

function initialize_witness_sets(
        codim::Int, n::Int, rng::Random.MersenneTwister, geometry::Geometry.T,
    )::Vector{WitnessPoints}
    affine = geometry == Geometry.AFFINE
    d = affine ? 1 : 2
    L₀ = d == n ? full_subspace(n) :
        rand_subspace(rng, n; dim = d, linear = !affine)
    flag = get_flag(1:codim, L₀, rng)
    out = Vector{WitnessPoints}(undef, length(flag))
    for (i, (L, Lᵤ)) in enumerate(flag)
        out[i] = WitnessPoints(L, Lᵤ, Vector{Vector{ComplexF64}}())
    end
    return out
end

function initialize_hypersurfaces(
        F::System, vars::Vector{Expression}, L::AffineSubspace,
        rng::Random.MersenneTwister, run::RunSettings,
        tracker_options::TrackerOptions, endgame_options::EndgameOptions,
    )::Vector{WitnessSet}
    fs = expressions(F)
    hyper_alg = Witness(; solver = TotalDegree(; tracker_options, endgame_options), codim = 1)
    hyper_run = RunSettings(run; show_progress = false, nested = true)
    out = Vector{WitnessSet}(undef, length(fs))
    for i in eachindex(fs)
        h = System([fs[i]]; parameters = empty(vars), variables = vars)
        out[i] = with_numerator_system(fs[i], h, vars) do G, Q
            R, lost = witness_init(G, L, rng, hyper_alg, hyper_run)
            WitnessSet(h, L, drop_poles(Q, R); lost_paths = lost)
        end
    end
    return out
end

struct RegenerationState{P, V}
    eqs::Vector{P}
    vars::Vector{V}
    u::V
    i::Int
    codim::Int
    Fᵢ::System
    geometry::Geometry.T
    ℓ::P
    ℓ_coeffs::Vector{Float64}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    # Every draw of a regeneration route comes off this stream, so the run's `seed`
    # alone determines the result.
    rng::Random.MersenneTwister
end

# A monodromy run of a stage: the values every stage fixes, the user's tracker and
# monodromy options, and the stage's own `options`. Its points are compared by
# `atol` and `rtol` and never modulo a symmetry. A stage keeps witness points it
# cannot certify, so its duplicate check is heuristic.
stage_monodromy(
    starts, L::AffineSubspace, tracker_options::TrackerOptions,
    monodromy_options::MonodromyOptions, atol::Float64, rtol::Float64;
    parameter_sampler = weighted_normal, options...,
) = Monodromy(
    starts, L; tracker_options, monodromy_options, parameter_sampler,
    atol, rtol,
    duplicate_check = HeuristicDuplicates(), options...,
)

"""
    EquationSorting

How [`Regeneration`](@ref) orders the equations before regenerating:
`EquationSorting.UNSORTED` keeps the given order, `EquationSorting.BY_DEGREE`
sorts by increasing degree, and `EquationSorting.RANDOMIZED` sorts by decreasing
degree before replacing the equations by a random upper-triangular combination.
"""
@enumx EquationSorting::Int8 begin
    UNSORTED
    BY_DEGREE
    RANDOMIZED
end

function regeneration_sortperm(H, equation_sorting::EquationSorting.T)::Vector{Int}
    if equation_sorting === EquationSorting.BY_DEGREE
        return stable_sortperm(Int[degree(h) for h in H], isless)
    elseif equation_sorting === EquationSorting.RANDOMIZED
        return stable_sortperm(Int[degree(h) for h in H], isgreater_than)
    else
        return collect(eachindex(H))
    end
end

"""
    Regeneration(; equation_sorting, max_codim, trace_tol, atol, rtol, options...)

Solve a system equation by equation and return a [`WitnessSet`](@ref) for every
dimension, without decomposing into irreducible components (a witness *superset*).

Every equation must be polynomial or rational in the variables. A rational
equation is handled through its numerator, and numerator zeros that are poles of
the equation are dropped.

## Options

* `equation_sorting = EquationSorting.BY_DEGREE`: the [`EquationSorting`](@ref) choosing how
  the equations are ordered; `EquationSorting.RANDOMIZED` is not available for
  homogeneous input.
* `max_codim = typemax(Int)`: the largest codimension computed; the default sets
  no bound. Non-negative.
* `trace_tol = 1e-6`: a monodromy fill-up of a witness superset stops once its
  trace test passes at this relative tolerance. Positive and finite.
* `monodromy_options = MonodromyOptions()`: the [`MonodromyOptions`](@ref) of
  every fill-up. A fill-up is a [`Monodromy`](@ref) run on the witness slice that
  tracks with `tracker_options`, samples with [`weighted_normal`](@ref), has no
  target count, so it succeeds only when its trace test passes, uses the default
  `max_loops_no_progress` cap and fruitless-loop bound, and identifies points by
  `atol` and `rtol`. It runs without a progress bar or warnings, on a seed drawn
  from the run's `seed`.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
* `options...`: the keywords `tracker_options` and `endgame_options` of the regeneration
  homotopies; the fill-ups track with the same `tracker_options`. The run's `show_progress` draws the codimension bar. The default `endgame_options`
  are `EndgameOptions(; max_endgame_steps = 100, max_endgame_extended_steps = 100)`,
  so that a path that degenerates fails fast.
"""
struct Regeneration <: AbstractAlgorithm
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    monodromy_options::MonodromyOptions
    trace_tol::Float64
    equation_sorting::EquationSorting.T
    max_codim::Int
    atol::Float64
    rtol::Float64
end

function Regeneration(;
        equation_sorting::EquationSorting.T = EquationSorting.BY_DEGREE,
        max_codim::Int = typemax(Int),
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        trace_tol::Real = 1.0e-6,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = WITNESS_ENDGAME,
        monodromy_options::MonodromyOptions = MonodromyOptions(),
    )
    check_option(max_codim >= 0, :max_codim, max_codim, "non-negative")
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    check_point_tolerances(atol, rtol)
    return Regeneration(
        tracker_options, endgame_options, monodromy_options, Float64(trace_tol), equation_sorting,
        max_codim, atol, rtol,
    )
end

algorithm_tracker_options(alg::Regeneration)::TrackerOptions = alg.tracker_options
algorithm_endgame_options(alg::Regeneration)::EndgameOptions = alg.endgame_options

"""
    solve(F, alg::Regeneration; run...)

Solve `F = 0` equation-by-equation and return a [`WitnessSet`](@ref) for every
dimension without decomposing into irreducible components (a witness
*superset*). Based on the u-regeneration algorithm of Duff, Leykin and
Rodriguez (https://arxiv.org/abs/2206.02869).

`F` may be a [`System`](@ref), a [`CompositionSystem`](@ref) or a
[`FixedParameterSystem`](@ref), and must be parameter-free; fix the values first
with [`fix_parameters`](@ref).
Every equation must be polynomial or rational in the variables of `F`. A rational
equation is handled through its numerator, and the zeros of the numerator that
are poles of the equation are dropped.

See [`Regeneration`](@ref) for the options. Every random choice descends from the
run's `seed`, so the same `seed` gives the same witness supersets regardless of the
state of the global random number generator.

A witness superset that may miss points says so in its [`return_code`](@ref), and
the `lost_paths` of its [`statistics`](@ref) counts its failed paths. Such a set is returned even when it
has no points left.
"""
function solve(
        F::System,
        alg::Regeneration,
        run::RunSettings,
    )::Vector{WitnessSet}
    equation_sorting = alg.equation_sorting
    max_codim = alg.max_codim
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    atol = alg.atol
    rtol = alg.rtol
    nparameters(F) == 0 || throw(
        ArgumentError(
            "`regeneration` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    check_regeneration_input(F, "`regeneration`")
    rng = Random.MersenneTwister(seed(run))

    xvars = collect(variables(F))
    vars = copy(xvars)
    n = nvariables(F)
    neqs = size(F)[1]
    geometry = is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE
    check_regeneration_sorted(equation_sorting, geometry)
    expected_max_codim = min(neqs, n - (geometry == Geometry.PROJECTIVE))
    bounded = max_codim < expected_max_codim
    codim = if bounded
        # One extra codimension, so spurious points can be removed.
        max_codim + 1
    else
        expected_max_codim
    end

    u = unique_variable(:u, vars, Expression[])
    push!(vars, u)

    out = initialize_witness_sets(codim, n, rng, geometry)

    H = initialize_hypersurfaces(
        F, vars, subspace(out[1]), rng, run,
        tracker_options, endgame_options,
    )

    eqs = regeneration_equations(F)
    if equation_sorting !== EquationSorting.UNSORTED
        σ = regeneration_sortperm(H, equation_sorting)
        eqs = eqs[σ]
        H = H[σ]
    end
    if equation_sorting === EquationSorting.RANDOMIZED
        eqs = randomize_equations(eqs, rng)
        # The upper triangular combination keeps `V(eqs[i:end])` and the sorted
        # degrees, but not the hypersurface witness sets.
        H = initialize_hypersurfaces(
            System(eqs; parameters = empty(vars), variables = vars),
            vars, subspace(out[1]), rng, run,
            tracker_options, endgame_options,
        )
    end

    # A generic linear form `ℓ` keeps `u^d - ℓ^d` homogeneous.
    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, n) : Float64[]
    ℓ = linear_form(eqs, xvars, ℓ_coeffs)

    progress = show_progress(run) ? make_progress(neqs, "Regenerating witness sets: ") :
        NoProgress()
    for i in 1:neqs
        if i == 1
            for p in solutions(H[1])
                push!(out[1], p)
            end
            out[1].lost_paths += statistics(H[1]).lost_paths
        else
            F_prev = System(
                eqs[1:(i - 1)]; parameters = empty(vars), variables = vars,
            )
            intersect_state = RegenerationState(
                eqs, vars, u, i, codim, F_prev, geometry, ℓ, ℓ_coeffs,
                tracker_options, endgame_options, rng,
            )
            intersect_all!(out, H, intersect_state, run, atol, rtol)
            # A point missing from `H[i]` can send a point of any set this stage
            # touches the wrong way, so each of them may miss one.
            for k in 1:min(i, length(out))
                out[k].lost_paths += statistics(H[i]).lost_paths
            end
            Fᵢ = System(eqs[1:i]; parameters = empty(xvars), variables = xvars)
            fill_up!(out, alg, Fᵢ, rng, run)
            place_singular_endpoints!(out, Fᵢ, geometry, rng, run, atol, rtol)
        end
        next_progress!(progress)
    end
    pop!(vars)

    if bounded
        pop!(out)
    end

    filter!(has_points, out)
    isempty(out) && return WitnessSet[]

    result = WitnessSet[u_transform(W, F, geometry) for W in out]
    # A codim-k superset picks up points where its slice crosses a
    # higher-dimensional component; they lie on that component's witness set.
    remove_contained_points!(result, rng, run, atol, rtol)
    filter!(has_points, result)
    return WitnessSet[as_run_output(W, seed(run)) for W in result]
end

function randomize_equations(
        eqs::Vector{P}, rng::Random.MersenneTwister,
    )::Vector{P} where {P}
    c = length(eqs)
    out = Vector{P}(undef, c)
    for i in 1:c
        form = convert(P, randn(rng) * eqs[i])
        for j in (i + 1):c
            form = form + randn(rng) * eqs[j]
        end
        out[i] = form
    end
    return out
end

function check_regeneration_sorted(
        equation_sorting::EquationSorting.T, geometry::Geometry.T,
    )::Nothing
    (equation_sorting === EquationSorting.RANDOMIZED && geometry == Geometry.PROJECTIVE) && throw(
        ArgumentError(
            "`EquationSorting.RANDOMIZED` is not available for a homogeneous " *
                "system: a random combination of the equations is not homogeneous " *
                "unless they all have the same degree.",
        ),
    )
    return nothing
end

solve(
    F::Union{CompositionSystem, FixedParameterSystem}, alg::Regeneration,
    run::RunSettings,
) = solve(as_system(F), alg, run)

# A trace-tested monodromy run fills up each witness superset. It has no target count,
# so `SUCCESS` means that its trace test passed.
# `opts` is a `Regeneration` or the options of `intersect`, read by their shared names.
# The run is in the variables of `F` alone. `x_subspace(W)` derives from `Lᵤ`, not from
# `subspace(W)`, and cuts the same set only because `get_flag` builds `subspace(W)`
# from the rows of `Lᵤ` and the row `u = c`, which has no other entry. So the
# u-coordinate is pinned and `V(F) ∩ x_subspace(W)` carries the points of `W` one to
# one.
function fill_up_trace_precheck(
        F::System,
        L::AffineSubspace{ComplexF64},
        pts::Vector{Vector{ComplexF64}},
        trace_tol::Float64,
        tracker_options::TrackerOptions,
        rng::Random.MersenneTwister,
        run::RunSettings,
    )::Bool
    precheck_chart = is_homogeneous(F) && is_linear(L) ?
        AffineChart(randn(rng, ComplexF64, nvariables(F))) : AffineChart()
    tt_run = RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true)
    if length(pts) == 1
        direction = LA.normalize!(randn(rng, ComplexF64, codim(L)))
        P = pencil_points(
            F, L, pts, precheck_chart, direction,
            Float64[1.0, -1.0, LONG_STEP, -LONG_STEP, 0.0], rng, tt_run;
            tracker_options,
        )
        isempty(P) && return false
        c0 = P[5].points[1]
        e0 = P[5].errors[1]
        for (i_plus, i_minus) in ((1, 2), (3, 4))
            c_plus, c_minus = P[i_plus].points[1], P[i_minus].points[1]
            tr = hcat(c_minus, c0, c_plus)
            scale = LA.norm(c_minus) + LA.norm(c0) + LA.norm(c_plus)
            err = P[i_minus].errors[1] + 2 * e0 + P[i_plus].errors[1]
            bound = 100 * (err / scale + eps())
            res = trace_residual(tr, scale)
            (isfinite(bound) && isfinite(res) && res < min(trace_tol, bound)) || return false
        end
        return true
    end
    T = slice_traces(F, L, pts, precheck_chart, rng, tt_run; tracker_options)
    isempty(T.traces) && return false
    scale = sum(T.norms)
    residual = trace_residual(sum(T.traces), scale)
    return isfinite(residual) && residual < trace_tol
end

function fill_up!(
        out, opts, F::System, rng::Random.MersenneTwister, run::RunSettings,
    )
    for W in out
        if dim(W) > 0 && degree(W) > 0
            c = u_value(subspace(W))
            pts = strip_u(W.R)
            distinct = length(pts) > 1 ?
                pts[first.(clusters(pts; atol = opts.atol, rtol = opts.rtol))] : pts
            L = x_subspace(W)
            if fill_up_trace_precheck(F, L, distinct, opts.trace_tol, opts.tracker_options, rng, run)
                W.R = Vector{ComplexF64}[[p; c] for p in distinct]
            else
                monodromy = stage_monodromy(
                    distinct, L, opts.tracker_options,
                    opts.monodromy_options, opts.atol, opts.rtol;
                    trace_tol = opts.trace_tol,
                )
                res = solve(F, monodromy, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
                W.monodromy_stopped |= return_code(res) != MonodromyCode.SUCCESS
                S = solutions(res)
                distinct = S[first.(clusters(S; atol = opts.atol, rtol = opts.rtol))]
                W.R = Vector{ComplexF64}[[p; c] for p in distinct]
            end
        end
    end
    return nothing
end
