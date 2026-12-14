function add_sample!(eg::EndgameTracker, idx::Int)::Nothing
    state = eg.state
    tracker = eg.tracker
    m = state.winding_number
    t = real(tracker.state.segment.t)
    s = nthroot(t, m)
    μ_s = m > 1 ? m * s^(m - 1) : 1.0
    n = length(state.solution)

    if idx >= 3
        state.samples[1], state.samples[2], state.samples[3] =
            state.samples[2], state.samples[3], state.samples[1]
        state.sample_times[1] = state.sample_times[2]
        state.sample_times[2] = state.sample_times[3]
        state.sample_conds[1] = state.sample_conds[2]
        state.sample_conds[2] = state.sample_conds[3]
    end
    slot = min(idx + 1, 3)

    @inbounds for i in 1:n
        state.samples[slot].data[1, i] = tracker.state.x[i]
        state.samples[slot].data[2, i] = μ_s * tracker.predictor.tx3.data[2, i]
    end
    state.sample_times[slot] = s
    state.sample_conds[slot] = scaled_cond(tracker.state.jacobian.workspace, state.col_scaling)
    return nothing
end

function predict_endpoint!(eg::EndgameTracker)::Float64
    state = eg.state
    state.singular_steps >= 2 || return Inf

    # Per coordinate, a root of multiplicity m perturbed into a cluster of radius r shows
    # in the samples as a relative perturbation (r/U)^m of the newest sample's distance U
    # from the limit; one of size e/U is what the error e cannot exclude, so a cluster
    # radius b = U (e/U)^(1/m) is unresolved. A coordinate is zero when its valuation is
    # positive and its limit, with every power k ≤ m of it, lies within `SIGNIFICANCE`
    # times its error; clamped to zero it may be off by its limit plus the unresolved
    # radius, measured against the norm of the prediction. It is resolved when its limit
    # lies beyond b, and its error is measured against that limit. Otherwise the cluster
    # may straddle zero, and the accuracy is Inf.
    m = state.winding_number
    zero_cond = 1.0 / (m + 1)
    acc = 0.0
    zero_err = 0.0
    @inbounds for i in eachindex(state.prediction, state.limit_is_zero)
        c, e = extrapolated_power(state, i, 1)
        state.prediction[i] = c
        U = fast_abs(state.samples[3].data[1, i] - c)
        b = U^(1 - 1 / m) * e^(1 / m)
        state.limit_is_zero[i] = (iszero(c) && iszero(e) && iszero(U)) || (
            eg.val.val_x[i] >= zero_cond && all(1:m) do k
                cᵏ, eᵏ = extrapolated_power(state, i, k)
                fast_abs(cᵏ) <= SIGNIFICANCE * eᵏ
            end
        )
        if state.limit_is_zero[i]
            zero_err = max(zero_err, fast_abs(c) + max(e, b))
        elseif fast_abs(c) > b
            acc = max(acc, e / fast_abs(c))
        else
            acc = Inf
        end
    end
    norm_pred = InfNorm()(state.prediction)
    return max(acc, zero_err / (norm_pred > 1.0e-8 ? norm_pred : 1.0))
end

# The limit of xᵢ^k at s = 0, by cubic Hermite interpolation of the two newest samples,
# and its error, from the extrapolation of the two before (MSW92 eq. 7).
function extrapolated_power(state::EndgameState, i::Int, k::Int)::Tuple{ComplexF64, Float64}
    s = state.sample_times
    y₁, y₂, y₃ = ntuple(j -> taylor_op_pow_int(state.samples[j][i], k), Val(3))
    older = cubic_hermite(y₁[0], y₁[1], s[1], y₂[0], y₂[1], s[2], 0.0)
    newer = cubic_hermite(y₂[0], y₂[1], s[2], y₃[0], y₃[1], s[3], 0.0)
    p = s[3] / s[2]
    return (newer, fast_abs(newer - older) / abs(p^4 - 1.0))
end

function adopt_prediction!(state::EndgameState, acc::Float64)::Nothing
    state.accuracy = acc
    @inbounds for i in eachindex(state.solution, state.prediction, state.limit_is_zero)
        state.solution[i] = state.limit_is_zero[i] ? zero(ComplexF64) : state.prediction[i]
    end
    return nothing
end

# A singular estimate passes its accuracy and residual checks anywhere near a cluster of
# regular roots, so before a singular endpoint is accepted, Newton at t = 0 runs from where
# the tracker stopped. It converges quadratically only to a regular root, and Smale's
# α = βγ separates a converged regular root from rounding at a multiple one: near a root
# of multiplicity m, α ≥ (m - 1) / (2m) ≥ 1/4.
const REGULAR_ROOT_MAX_ITERS = 60
const REGULAR_ROOT_STEP = 1.0e-11
const REGULAR_ROOT_ALPHA = 0.03
# Smale's γ-theorem: Newton from every point within (3 - √7) / (2γ) of a regular root ζ
# converges quadratically to ζ, so that ball holds no other root, and a tracker's point
# inside it was heading to ζ. Outside it, Newton may have jumped to a neighbouring root
# of a cluster that another path reaches.
const GAMMA_THEOREM_RADIUS = (3 - sqrt(7)) / 2

# The start of the inverse iteration for the near-null direction has entries on the unit
# circle with phases advancing by the golden angle, which never repeat or line up with
# any structure of the system. It is fixed, so serial and parallel runs probe alike.
const GOLDEN_ANGLE = π * (3 - sqrt(5))

# What Newton from the tracker's point shows about its endpoint: a regular root whose
# γ-theorem ball holds the point, a regular root outside that ball, so the point sits in
# a cluster of regular roots it has not resolved, or nothing.
@enumx EndpointProbe begin
    REGULAR_ROOT
    CLUSTER
    INCONCLUSIVE
end

# Newton with the residual in double-double, unless extended precision is switched off,
# so that rounding in a residual near a multiple root, where its terms cancel, cannot
# pass for quadratic convergence. It runs from the tracker's point into
# `eg.alpha.root`. Once a step is below `REGULAR_ROOT_STEP` and a sixteenth of the step
# before, it takes one more step and returns that step's size relative to the point, so
# that the accuracy reported for the root is the one Newton reaches there; Inf if Newton
# does not get there.
function newton_to_regular_root!(eg::EndgameTracker)::Float64
    tracker = eg.tracker
    ws = tracker.state.jacobian.workspace
    x = eg.alpha.root
    r = tracker.corrector.r
    Δx = tracker.corrector.Δx
    copyto!(x, tracker.state.x)
    previous = Inf
    converged = false
    for k in 1:REGULAR_ROOT_MAX_ITERS
        linearize!(
            tracker.corrector, tracker.homotopy, x, complex(0.0),
            tracker.state.jacobian, tracker.options.extended_precision,
        )
        LA.ldiv!(Δx, ws, r)
        δ = 0.0
        for i in eachindex(x, Δx)
            x[i] -= Δx[i]
            δ = max(δ, fast_abs(Δx[i]) / max(1.0, fast_abs(x[i])))
        end
        isfinite(δ) || return Inf
        converged && return δ
        converged = k >= 2 && δ <= REGULAR_ROOT_STEP && δ <= previous / 16
        previous = δ
    end
    return Inf
end

# Smale's β and γ at the root, in the 2-norm of the unscaled coordinates. β is the Newton
# step at the root, but no less than the error with which double precision locates the
# root: the step that rounding in a double-precision residual causes there, and
# eps·κ‖x‖ for the 2-norm condition number κ of the Jacobian D J with rows scaled to unit
# norm, since rounding in each equation is relative to the size of its terms, and β and
# γ do not change when an equation is scaled. Within that radius of a multiple root,
# rounding in the Jacobian makes Newton look quadratic. γ is estimated as half the
# Frobenius norm of J⁻¹ D²F(v, ·), from a finite difference of the Jacobian along the
# near-null direction v = J⁻¹D⁻¹w, which one inverse iteration finds. As ‖D J‖_F is at
# most √m and ‖w‖ = √m, ‖v‖ estimates κ.
function smale_beta_gamma!(eg::EndgameTracker)::Tuple{Float64, Float64}
    tracker = eg.tracker
    ws = tracker.state.jacobian.workspace
    H = tracker.homotopy
    B = eg.alpha
    x = B.root
    v = B.direction
    r = tracker.corrector.r
    Δx = tracker.corrector.Δx

    linearize!(
        tracker.corrector, H, x, complex(0.0), tracker.state.jacobian,
        tracker.options.extended_precision,
    )
    LA.ldiv!(Δx, ws, r)
    β = LA.norm(Δx)
    evaluate!(B.rounded_residual, H, x, complex(0.0))
    for i in eachindex(r)
        B.rounded_residual[i] -= r[i]
    end
    LA.ldiv!(Δx, ws, B.rounded_residual)
    β = max(β, LA.norm(Δx))

    for i in eachindex(r)
        row² = 0.0
        for j in axes(ws.A, 2)
            row² += abs2(ws.A[i, j])
        end
        r[i] = sqrt(row²) * cis(GOLDEN_ANGLE * i)
    end
    LA.ldiv!(v, ws, r)
    norm_v = LA.norm(v)
    (isfinite(norm_v) && norm_v > 0) || return (β, Inf)
    β = max(β, eps() * norm_v * LA.norm(x))
    h = 1.0e-7 * max(1.0, LA.norm(x))
    for i in eachindex(v)
        v[i] /= norm_v
        B.shifted[i] = x[i] + h * v[i]
    end
    evaluate_and_jacobian!(r, B.shifted_jacobian, H, B.shifted, complex(0.0))

    γ² = 0.0
    for j in axes(ws.A, 2)
        for i in axes(ws.A, 1)
            r[i] = (B.shifted_jacobian[i, j] - ws.A[i, j]) / h
        end
        LA.ldiv!(Δx, ws, r)
        γ² += sum(abs2, Δx)
    end
    return (β, sqrt(γ²) / 2)
end

# Classifies the regular root Newton reaches from the tracker's point against the path
# through `x₀` at `t₀`, and returns the classification with the accuracy Newton reached.
# The path ends at the root when `x₀` lies in its γ-theorem ball for every t in [0, t₀]:
# the ball about the root of H(·, t) moves by about t‖ẋ(0)‖ with ẋ(0) = -J⁻¹∂ₜH, so `x₀`
# must lie within the radius less that drift. Then each H(·, t) has a unique root in the
# ball, which depends continuously on t, and the tracked path is that root. Also returns
# γ, Inf when the probe is inconclusive.
function locate_root!(
        eg::EndgameTracker, x₀::FSVec{ComplexF64}, t₀::Float64,
    )::Tuple{EndpointProbe.T, Float64, Float64}
    ensure_endgame_scaling!(eg.state, eg.tracker)
    δ = newton_to_regular_root!(eg)
    isfinite(δ) || return (EndpointProbe.INCONCLUSIVE, δ, Inf)
    β, γ = smale_beta_gamma!(eg)
    β * γ < REGULAR_ROOT_ALPHA || return (EndpointProbe.INCONCLUSIVE, δ, Inf)
    tracker = eg.tracker
    root = eg.alpha.root
    distance = EuclideanNorm()(root, x₀)
    drift = 0.0
    if t₀ > 0.0
        u = tracker.corrector.r
        ẋ = tracker.corrector.Δx
        taylor!(u, Val(1), tracker.homotopy, root, complex(0.0))
        LA.ldiv!(ẋ, tracker.state.jacobian.workspace, u)
        drift = t₀ * LA.norm(ẋ)
    end
    if !(isfinite(distance) && isfinite(drift)) ||
            (γ > 0.0 && !((distance + drift) * γ <= GAMMA_THEOREM_RADIUS))
        return (EndpointProbe.CLUSTER, δ, γ)
    end
    return (EndpointProbe.REGULAR_ROOT, δ, γ)
end

# On `REGULAR_ROOT` makes the root the endpoint, classified as any regular endpoint is.
# On `CLUSTER` marks the state, so that the path is tracked on to resolve its own root
# rather than end at a singular estimate. Either way the Jacobian workspace is
# overwritten.
function probe_endpoint!(eg::EndgameTracker)::EndpointProbe.T
    state = eg.state
    probe, δ, _ = locate_root!(eg, eg.tracker.state.x, 0.0)
    if probe == EndpointProbe.CLUSTER
        state.cluster = true
    end
    probe == EndpointProbe.REGULAR_ROOT || return probe
    ws = eg.tracker.state.jacobian.workspace
    copyto!(state.solution, eg.alpha.root)
    state.accuracy = δ
    state.cond = scaled_cond(ws, state.col_scaling)
    state.winding_number = 0
    state.singular = false
    classify_endpoint!(eg, ws)
    return EndpointProbe.REGULAR_ROOT
end

# Whether the tracker's step from `eg.alpha.previous` at `t₀` to t = 0 stayed on its path.
# Newton at t = 0 converges from the predicted point to whichever root attracts it, which
# for a diverging path or a long step can be another path's root. Only a certified
# verdict rejects the landing: a γ-theorem ball that misses the point and is larger than
# the error eps·κ‖x‖ with which double precision locates the root. A smaller ball, and a
# root that admits none, a singular one, certify nothing; the landing is then trusted
# unless a coordinate with a negative valuation is already beyond the root, since a
# path heading to infinity cannot end at a finite root. Inside a cluster a valuation
# swings negative while the coordinate stays short of the root.
function landed_on_path(eg::EndgameTracker, t₀::Float64)::Bool
    was_unscaled = iszero(eg.state.col_scaling[1])
    probe, _, γ = locate_root!(eg, eg.alpha.previous, t₀)
    probe == EndpointProbe.REGULAR_ROOT && return true
    if probe == EndpointProbe.CLUSTER
        κ = scaled_cond(eg.tracker.state.jacobian.workspace, eg.state.col_scaling)
        resolution = eps() * κ * max(1.0, LA.norm(eg.alpha.root))
        if GAMMA_THEOREM_RADIUS / γ > resolution
            was_unscaled && fill!(eg.state.col_scaling, 0.0)
            return false
        end
    end
    eg.val.samples >= 2 || return true
    tol = eg.options.val_finite_tol
    x₀ = eg.alpha.previous
    root = probe == EndpointProbe.CLUSTER ? eg.alpha.root : eg.tracker.state.x
    for i in eachindex(x₀, root)
        if eg.val.val_x[i] < -tol && fast_abs(x₀[i]) > fast_abs(root[i])
            was_unscaled && fill!(eg.state.col_scaling, 0.0)
            return false
        end
    end
    return true
end

# Ends the path at the endpoint `state` describes, the one place a path succeeds. An
# endpoint reported as singular is probed first: it gives way to the regular root the
# probe finds, and a point of a cluster of regular roots ends nothing. Neither does an
# endpoint without a finite accuracy. Returns whether the path succeeded.
function conclude_endpoint!(eg::EndgameTracker)::Bool
    state = eg.state
    if state.singular && iszero(state.target) &&
            probe_endpoint!(eg) != EndpointProbe.REGULAR_ROOT && state.cluster
        state.singular = false
        return false
    end
    if !isfinite(state.accuracy)
        state.singular = false
        return false
    end
    state.code = EndgameCode.SUCCESS
    return true
end

function accept_singular!(eg::EndgameTracker, strict::Bool)::Bool
    state = eg.state
    opts = eg.options
    ws = eg.tracker.state.jacobian.workspace
    m = state.winding_number
    n = length(state.solution)

    state.accuracy < opts.singular_max_accuracy || return false
    verify_endpoint!(eg) == EndgameCode.SUCCESS || return false

    κ_0 = state.cond
    J0_norm = inf_norm_matrix(ws.A, unit_weight)
    κ_end = max(κ_0, inv(J0_norm))

    if strict
        κ_sample = state.sample_conds[min(state.singular_steps + 1, 3)]
        ok = (m > 1 && κ_sample > opts.min_cond && κ_end > κ_sample) ||
            (m == 1 && κ_0 > 1.0e12) ||
            (n == 1 && inv(J0_norm) < opts.min_cond)
        ok || return false
    end

    # A prediction accepted when the endgame gave up is unverified.
    if m > 1 || !strict
        state.cond = κ_end
        state.singular = true
    else
        refine_prediction!(eg)
        verify_endpoint!(eg) == EndgameCode.SUCCESS || return false
        state.cond = max(state.cond, inv(inf_norm_matrix(ws.A, unit_weight)))
        classify_endpoint!(eg, ws)
        # Newton from a winding-number-one prediction may reach a neighbouring root, so
        # a regular endpoint is left to the tracker, which finds the path's own root.
        state.singular || return false
    end
    return conclude_endpoint!(eg)
end

function predict_and_finalize!(eg::EndgameTracker)::Nothing
    state = eg.state
    opts = eg.options

    if state.accuracy < opts.singular_max_accuracy
        res = verify_endpoint_residual!(eg)
        if isfinite(res) && res <= opts.max_residual
            # Latched before acceptance, which may refine `state.solution` away.
            latch_best_singular!(state, opts)
            accept_singular!(eg, true) && return nothing
        end
    end
    switch_to_regular!(eg)
    return nothing
end

function give_up!(eg::EndgameTracker, failure_code::EndgameCode.T)::Nothing
    state = eg.state
    opts = eg.options
    ts = eg.tracker.state
    ws_clobbered = false

    if !state.cluster && state.in_singular_endgame && state.singular_steps >= 2
        if state.accuracy < opts.singular_max_accuracy
            accept_singular!(eg, false) && return nothing
            ws_clobbered = true
        end
    end

    if !state.cluster && state.best_singular_accuracy < opts.singular_max_accuracy
        prev_winding = state.winding_number
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        accept_singular!(eg, false) && return nothing
        state.winding_number = prev_winding
        ws_clobbered = true
    end

    # A standing at-infinity candidate is what stopped a path out of steps; without this the
    # same divergent path is at-infinity on one seed and out-of-steps on another.
    if opts.at_infinity_check && eg.val.samples >= 2
        if ws_clobbered
            ws = ts.jacobian.workspace
            evaluate_and_jacobian!(
                eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
                ts.x, ts.segment.t,
            )
            updated!(ws)
        end
        check_at_infinity!(eg, true) && return nothing
    end

    copyto!(state.solution, ts.x)
    state.accuracy = ts.accuracy
    state.cond = ts.cond_J_ẋ
    state.singular = false
    state.code = failure_code
    return nothing
end

function singular_endgame_step!(eg::EndgameTracker)::Nothing
    state = eg.state
    tracker = eg.tracker
    opts = eg.options
    λ = opts.λ
    t_current = real(tracker.state.segment.t)
    t_new = λ * t_current

    resume_from!(tracker, complex(t_current), complex(t_new))

    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker)
        state.steps_eg += 1
        budget_code = endgame_budget_failure(eg)
        if budget_code != EndgameCode.TRACKING
            give_up!(eg, budget_code)
            return nothing
        end
    end

    if tracker.state.code != TrackerCode.SUCCESS
        give_up!(eg, tracker_code_to_endgame_code(tracker.state.code))
        return nothing
    end

    update!(eg.val, tracker.predictor, t_new)

    n = length(state.solution)
    m̂, m̂_err = estimate_winding_number(eg.val, n, opts.max_winding_number)
    if m̂_err > 0.1 || m̂ != state.winding_number
        if state.singular_steps >= 2 &&
                state.accuracy < min(opts.singular_max_accuracy, state.best_singular_accuracy)
            res = verify_endpoint_residual!(eg)
            if isfinite(res) && res <= opts.max_residual
                latch_best_singular!(state, opts)
            end
        end
        switch_to_regular!(eg)
        return nothing
    end

    # Offset by 1: slot 1 holds the initial sample from switch_to_singular!
    add_sample!(eg, state.singular_steps + 1)
    state.singular_steps += 1

    if state.singular_steps < 2
        return nothing
    end

    acc = predict_endpoint!(eg)

    # A limit that may still split from zero voids the estimate held so far.
    if acc == Inf
        state.accuracy = Inf
        return nothing
    end

    if state.singular_steps == 2
        # Convergence acceptance happens in predict_and_finalize!, not here.
        adopt_prediction!(state, acc)
        return nothing
    end

    if isfinite(acc) && !(state.accuracy <= acc)
        adopt_prediction!(state, acc)
        if state.accuracy <= 1.0e-12
            predict_and_finalize!(eg)
        end
    else
        predict_and_finalize!(eg)
    end

    return nothing
end
