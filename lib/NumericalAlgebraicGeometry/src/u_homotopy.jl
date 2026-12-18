regeneration_equations(F::System)::Vector{Expression} = collect(expressions(F))

function check_regeneration_input(F::System, route::String)::Nothing
    vars = collect(variables(F))
    for f in expressions(F)
        (p, q) = num_den(f)
        !(is_polynomial(p, vars) && is_polynomial(q, vars)) && throw(
            ArgumentError(
                "$route needs equations that are polynomial or rational in the " *
                    "variables, but `$(f)` is neither. Clear the denominators " *
                    "first, or use a route that only evaluates the system.",
            ),
        )
    end
    return nothing
end

u_degree(h::Expression, vars::AbstractVector{Expression})::Int =
    degree(first(num_den(h)), vars)

# The denominator of `h` gives both endpoint systems the same poles.
u_start_equation(h::Expression, d::Int, u::Expression, one_or_ℓ)::Expression =
    (u^d - one_or_ℓ^d) / last(num_den(h))

# Real coefficients suffice: the locus they must avoid is a proper subvariety, which
# meets `ℝⁿ` in measure zero.
function linear_form(
        ::Vector{Expression}, xvars::Vector{Expression}, coeffs::Vector{Float64},
    )::Expression
    isempty(coeffs) && return Expression(1)
    first_index = firstindex(coeffs)
    form = coeffs[first_index] * xvars[first_index]
    for j in (first_index + 1):lastindex(coeffs)
        form = form + coeffs[j] * xvars[j]
    end
    return form
end

u_scaling(p::Vector{ComplexF64}, ℓ_coeffs::Vector{Float64})::ComplexF64 =
    isempty(ℓ_coeffs) ? one(ComplexF64) :
    sum(ℓ_coeffs[j] * p[j] for j in eachindex(ℓ_coeffs))

struct NoDenominator end

drop_poles(::NoDenominator, R::Vector{Vector{ComplexF64}})::Vector{Vector{ComplexF64}} = R

function with_numerator_system(
        fn::F, f::Expression, h::System, vars::Vector{Expression},
    ) where {F}
    (p, q) = num_den(f)
    degree(q, vars) <= 0 && return fn(h, NoDenominator())
    return fn(
        System([p]; parameters = Expression[], variables = vars),
        System([q]; parameters = Expression[], variables = vars),
    )
end

const POLE_DISTANCE_TOL = 1.0e-10

# The first-order distance `|q(r)| / ‖∇q(r)‖` is invariant under rescaling and, unlike
# `|q(r)|`, keeps a zero that merely sits near a pole.
function drop_poles(
        Q::System, R::Vector{Vector{ComplexF64}},
    )::Vector{Vector{ComplexF64}}
    isempty(R) && return Vector{Vector{ComplexF64}}()
    ev = system_evaluator(Q)
    m, n = size(ev)
    x_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
    u_buf = FSVec{ComplexF64}(zeros(ComplexF64, m))
    J_buf = FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    out = Vector{Vector{ComplexF64}}()
    for r in R
        copyto!(x_buf, r)
        evaluate_and_jacobian!(u_buf, J_buf, ev, x_buf, EMPTY_PARAMS)
        v = InfNorm()(u_buf)
        isfinite(v) || continue
        grad = EuclideanNorm()(view(J_buf, 1, :))
        # Without a gradient only an exactly vanishing denominator counts.
        d = grad > 0.0 ? v / grad : (iszero(v) ? 0.0 : Inf)
        d > POLE_DISTANCE_TOL * max(LA.norm(r, Inf), 1.0) && push!(out, r)
    end
    return out
end

function intersect_all!(
        out, H, state::RegenerationState, run::RunSettings,
        atol::Float64, rtol::Float64,
    )
    i = state.i
    codim = state.codim
    Hᵢ = H[i]

    # Reversed, so points can be added to already-processed sets.
    for k in length(out):-1:1
        Wₖ = out[k]
        if k < codim && k < i
            intersect_with_hypersurface!(Wₖ, Hᵢ, out[k + 1], state, run, atol, rtol)
        elseif k < i
            intersect_with_hypersurface!(Wₖ, Hᵢ, state, run, atol, rtol)
        end
    end
    return nothing
end

# Inconclusive points go up a codimension and `W` counts them. The test moves H's points
# along `system(H)`: they are not on `V(Fᵢ)`, so `state.Fᵢ` gives false positives.
function points_off_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        run::RunSettings, atol::Float64, rtol::Float64,
    )
    codes = is_contained(W, H, state, run, atol, rtol)
    P = solutions(W)
    W.inconclusive_queries += count(==(MembershipCode.INCONCLUSIVE), codes)
    member = codes .== MembershipCode.MEMBER
    P_next = P[.!member]
    keepat!(P, member)
    return P_next
end

# At the largest codimension the points off `H` have nowhere to go and are dropped.
function intersect_with_hypersurface!(
        W::WitnessPoints, H::WitnessSet, state::RegenerationState,
        run::RunSettings, atol::Float64, rtol::Float64,
    )
    points_off_hypersurface!(W, H, state, run, atol, rtol)
    return nothing
end

function intersect_with_hypersurface!(
        W::WitnessPoints, H::WitnessSet, X::WitnessPoints, state::RegenerationState,
        run::RunSettings, atol::Float64, rtol::Float64,
    )
    F = state.Fᵢ
    h = state.eqs[state.i]
    u = state.u
    vars = state.vars
    if W.monodromy_stopped
        X.monodromy_stopped = true
    end
    P_next = points_off_hypersurface!(W, H, state, run, atol, rtol)
    isempty(P_next) && return nothing

    hom_sys, d = u_homotopy_system(W, F, X, h, vars, u, state.ℓ)
    γ = random_gamma(state.rng)
    roots = ComplexF64[cis(2π * k / d) for k in 0:(d - 1)]
    # One chart for both endpoint systems and every task, so representatives compare.
    chart = state.geometry == Geometry.PROJECTIVE ?
        AffineChart(randn(state.rng, ComplexF64, length(vars))) : AffineChart()
    starts = Vector{ComplexF64}[
        u_start_point(p, ζ, chart, state.ℓ_coeffs) for p in P_next for ζ in roots
    ]
    work = UWork(
        system_evaluator(hom_sys), chart, γ, starts, state.tracker_options, state.endgame_options,
    )
    endpoints = map_paths(
        executor(run), WorkerPool{UWorker}(), work, 1:length(starts),
    )
    for q in endpoints
        q.outcome == UOutcome.LOST && (X.lost_paths += 1)
        q.outcome == UOutcome.WITNESS && push!(X, q.point)
        q.outcome == UOutcome.SINGULAR && push!(X.singular, SingularEndpoint(q.point, q.rtol))
    end
    return nothing
end

# A path that fails inside the endgame zone approaches an endpoint the endgame cannot
# resolve, which on a regular witness point does not happen, so only a failure before
# the endgame counts as lost.
@enumx UOutcome::Int8 begin
    WITNESS
    SINGULAR
    LOST
    DROPPED
end

struct UEndpoint
    point::Vector{ComplexF64}
    outcome::UOutcome.T
    rtol::Float64
end

struct UWork <: PathWork{UEndpoint}
    eval::SystemEvaluator
    chart::AffineChart
    gamma::ComplexF64
    starts::Vector{Vector{ComplexF64}}
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

# Both trackers run on one homotopy, one after the other.
struct UWorker
    endgame::EndgameTracker
    tracker::Tracker
end

function path_worker(w::UWork)::UWorker
    H = ParameterHomotopy(
        system_evaluator(w.eval),
        ComplexF64[w.gamma, zero(ComplexF64)] => ComplexF64[zero(ComplexF64), one(ComplexF64)],
    )
    isempty(w.chart) && return u_worker(H, w)
    return u_worker(AffineChartHomotopy(H, w.chart), w)
end

function u_worker(H::AbstractHomotopy, w::UWork)::UWorker
    return UWorker(
        EndgameTracker(H; options = w.endgame_options, w.tracker_options),
        Tracker(H; options = w.tracker_options),
    )
end

(w::UWork)(st::UWorker, i::Int)::UEndpoint =
    track_u_root(st, w.starts[i], w.endgame_options.endgame_start)

function track_u_root(
        st::UWorker, q0::Vector{ComplexF64}, endgame_start::Float64,
    )::UEndpoint
    pr = track(st.endgame, q0)
    if is_success(pr) && !is_singular(pr)
        q = solution(pr)
        # A valid endpoint is trackable slightly back from t = 0.
        code = track!(st.tracker, q, 0.0 => 0.1)
        code == TrackerCode.SUCCESS && return UEndpoint(q, UOutcome.WITNESS, 0.0)
    elseif is_singular(pr)
        # The accuracy is relative. Clamping can leave it unknown, and the query then
        # falls back to its own `rtol`.
        r = accuracy(pr)
        return UEndpoint(solution(pr), UOutcome.SINGULAR, isfinite(r) ? r : 0.0)
    end
    lost = is_failed(pr) && last(last_path_point(pr)) >= endgame_start
    return UEndpoint(ComplexF64[], lost ? UOutcome.LOST : UOutcome.DROPPED, 0.0)
end

# Charting rescales x and u together, which keeps `u^d = ℓ(x)^d` and the linear
# equations (all with `b = 0`) satisfied.
function u_start_point(
        p::Vector{ComplexF64}, ζ::ComplexF64, chart::AffineChart,
        ℓ_coeffs::Vector{Float64},
    )::Vector{ComplexF64}
    q0 = copy(p)
    q0[end] = u_scaling(p, ℓ_coeffs) * ζ
    isempty(chart) || on_chart!(q0, chart)
    return q0
end

# Build one parametric system so the shared equations of `F` and shared flag slice rows
# are lowered, differentiated, and evaluated once per step (with full double-double
# extended-precision endgame support via `ParameterHomotopy`).
function u_homotopy_system(
        W::WitnessPoints, F::System, X::WitnessPoints, h, vars, u, ℓ,
    )::Tuple{System, Int}
    d = u_degree(h, vars)
    h0 = u_start_equation(h, d, u, ℓ)
    eqs = expressions(F)
    v = collect(vars)
    p1 = unique_variable(:p1, v, Expression[])
    p2 = unique_variable(:p2, v, Expression[p1])

    L = subspace_u(W)
    K = subspace(X)
    EL = extrinsic(L)
    EK = extrinsic(K)
    slice_L = linear_equations(L, v)
    slice_K = linear_equations(K, v)
    slice_hom = Vector{Expression}(undef, length(slice_L))
    for i in eachindex(slice_L, slice_K)
        if EL.b[i] == EK.b[i] && (@view EL.A[i, :]) == (@view EK.A[i, :])
            slice_hom[i] = slice_L[i]
        else
            slice_hom[i] = p1 * slice_L[i] + p2 * slice_K[i]
        end
    end

    # Without a chart row, because the homotopy carries the chart.
    hom_sys = System(
        Expression[eqs; p1 * h0 + p2 * h; slice_hom];
        variables = v, parameters = Expression[p1, p2], compile = CompileMode.INTERPRETED,
    )
    return hom_sys, d
end
