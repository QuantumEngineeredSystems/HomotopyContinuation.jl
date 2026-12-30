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
# that the accuracy reported for the root is the one Newton reaches there; at `4 * eps()`,
# `x` is already at double-precision rounding where a step on non-dyadic coordinates cannot
# shrink by a sixteenth, so `x` and the already-factorized workspace at `x` are kept intact.
# Returns `(Inf, false, false)` if Newton does not get there; the third flag marks whether
# `ws` was linearized at the unmutated `tracker.state.x`.
function newton_to_regular_root!(eg::EndgameTracker)::Tuple{Float64, Bool, Bool}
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
            xi_new = x[i] - Δx[i]
            δ = max(δ, fast_abs(Δx[i]) / max(1.0, fast_abs(xi_new)))
        end
        isfinite(δ) || return (Inf, false, false)
        δ <= 4 * eps() && return (δ, true, k == 1)
        for i in eachindex(x, Δx)
            x[i] -= Δx[i]
        end
        converged && return (δ <= REGULAR_ROOT_STEP ? δ : Inf, false, false)
        converged = k >= 2 && δ <= REGULAR_ROOT_STEP && δ <= previous / 16
        previous = δ
    end
    return (Inf, false, false)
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
function smale_beta_gamma!(
        eg::EndgameTracker, already_linearized::Bool = false,
    )::Tuple{Float64, Float64}
    tracker = eg.tracker
    ws = tracker.state.jacobian.workspace
    H = tracker.homotopy
    B = eg.alpha
    x = B.root
    v = B.direction
    r = tracker.corrector.r
    Δx = tracker.corrector.Δx

    if !already_linearized
        linearize!(
            tracker.corrector, H, x, complex(0.0), tracker.state.jacobian,
            tracker.options.extended_precision,
        )
        LA.ldiv!(Δx, ws, r)
    end
    β = LA.norm(Δx)
    if tracker.options.extended_precision
        r̄ = tracker.corrector.r̄
        m_r = length(r)
        (length(B.rounded_residual) == m_r && length(r̄) == m_r) || throw_linalg_dim_mismatch()
        rmem = r.mem
        r̄mem = r̄.mem
        brmem = B.rounded_residual.mem
        @inbounds @simd for i in 1:m_r
            brmem[i] = r̄mem[i]
            rmem[i] = r̄mem[i] - rmem[i]
        end
        LA.ldiv!(Δx, ws, r)
        β = max(β, LA.norm(Δx))
    elseif already_linearized
        copyto!(B.rounded_residual, r)
    end

    m_A, n_A = size(ws.A)
    (length(r) == m_A && length(B.row_norms2) == m_A && length(B.golden_phases) == m_A) ||
        throw_linalg_dim_mismatch()
    rmem = r.mem
    Amem = ws.A.mem
    rnmem = B.row_norms2.mem
    gmem = B.golden_phases.mem
    if n_A == 0
        @inbounds @simd for i in 1:m_A
            rmem[i] = zero(ComplexF64)
        end
    else
        @inbounds begin
            @simd ivdep for i in 1:m_A
                rnmem[i] = abs2(Amem[i])
            end
            for j in 2:n_A
                col = (j - 1) * m_A
                @simd ivdep for i in 1:m_A
                    rnmem[i] += abs2(Amem[col + i])
                end
            end
            @simd ivdep for i in 1:m_A
                rmem[i] = sqrt(rnmem[i]) * gmem[i]
            end
        end
    end
    LA.ldiv!(v, ws, r)
    norm_v = LA.norm(v)
    (isfinite(norm_v) && norm_v > 0) || return (β, Inf)
    norm_x = LA.norm(x)
    β = max(β, eps() * norm_v * norm_x)
    h = 1.0e-7 * max(1.0, norm_x)
    inv_norm_v = inv(norm_v)
    for i in eachindex(v)
        vi = v[i] * inv_norm_v
        v[i] = vi
        B.shifted[i] = x[i] + h * vi
    end
    evaluate_and_jacobian!(r, B.shifted_jacobian, H, B.shifted, complex(0.0))

    inv_h = inv(h)
    γ² = frobenius_ldiv_diff_norm2!(ws, B.shifted_jacobian, inv_h, r, Δx)
    return (β, 0.5 * sqrt(γ²))
end

# Classifies the regular root Newton reaches from the tracker's point against the path
# through `x₀` at `t₀`, and returns the classification with the accuracy Newton reached.
# Whether `x₀` lies in the root's γ-theorem ball is checked after shifting by a bound
# `t₀‖ẋ(0)‖` on how far the path can have moved since `t₀`, where `ẋ(0) = -J⁻¹ ∂ₜH` is
# the root's velocity at t = 0. Also returns γ, Inf when the probe is inconclusive, and
# whether `ws` and `rounded_residual` remain linearized at `tracker.state.x`.
function locate_root!(
        eg::EndgameTracker, x₀::FSVec{ComplexF64}, t₀::Float64,
    )::Tuple{EndpointProbe.T, Float64, Float64, Float64, Bool}
    ensure_endgame_scaling!(eg.state, eg.tracker)
    δ, already_linearized, at_tracker_x = newton_to_regular_root!(eg)
    isfinite(δ) || return (EndpointProbe.INCONCLUSIVE, δ, Inf, Inf, false)
    β, γ = smale_beta_gamma!(eg, already_linearized)
    (β * γ < REGULAR_ROOT_ALPHA && β < REGULAR_ROOT_ALPHA * max(1.0, LA.norm(eg.alpha.root))) ||
        return (EndpointProbe.INCONCLUSIVE, δ, Inf, Inf, at_tracker_x)
    tracker = eg.tracker
    root = eg.alpha.root
    distance = EuclideanNorm()(root, x₀)
    drift = 0.0
    if t₀ > 0.0
        u = tracker.corrector.r
        ẋ = tracker.corrector.Δx
        taylor!(u, Val(1), tracker.homotopy, root, complex(0.0))
        LA.ldiv!(ẋ, tracker.state.jacobian.workspace, u)
        drift = t₀ * EuclideanNorm()(ẋ)
    end
    total = distance + drift
    if !isfinite(total) || (γ > 0.0 && !(total * γ <= GAMMA_THEOREM_RADIUS))
        return (EndpointProbe.CLUSTER, δ, γ, total, at_tracker_x)
    end
    return (EndpointProbe.REGULAR_ROOT, δ, γ, total, at_tracker_x)
end

# On `REGULAR_ROOT` makes the root the endpoint, classified as any regular endpoint is.
# On `CLUSTER` marks the state, so that the path is tracked on to resolve its own root
# rather than end at a singular estimate. Either way the Jacobian workspace is
# overwritten.
function probe_endpoint!(eg::EndgameTracker)::EndpointProbe.T
    state = eg.state
    probe, δ, _, _, _ = locate_root!(eg, eg.tracker.state.x, 0.0)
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
function landed_on_path(eg::EndgameTracker, t₀::Float64)::Tuple{Bool, Bool}
    eg.state.endpoint_linearized = false
    was_unscaled = iszero(eg.state.col_scaling[1])
    probe, _, γ, total, at_tracker_x = locate_root!(eg, eg.alpha.previous, t₀)
    if probe == EndpointProbe.REGULAR_ROOT
        eg.state.endpoint_linearized = at_tracker_x && iszero(eg.state.target)
        return (true, false)
    end
    if probe == EndpointProbe.CLUSTER
        κ = scaled_cond(eg.tracker.state.jacobian.workspace, eg.state.col_scaling)
        resolution = eps() * κ * max(1.0, LA.norm(eg.alpha.root))
        if GAMMA_THEOREM_RADIUS / γ > resolution
            was_unscaled && fill!(eg.state.col_scaling, 0.0)
            if isfinite(total) && isfinite(γ) && total * γ > GAMMA_THEOREM_RADIUS
                t_safe = 0.8 * t₀ * (GAMMA_THEOREM_RADIUS / (total * γ))
                if isfinite(t_safe) && t_safe >= 0.0
                    eg.state.max_jump_to_zero_t = min(eg.state.max_jump_to_zero_t, t_safe)
                end
            end
            return (false, true)
        end
    end
    if eg.val.samples < 2
        eg.state.endpoint_linearized = at_tracker_x && iszero(eg.state.target)
        return (true, false)
    end
    tol = eg.options.val_finite_tol
    x₀ = eg.alpha.previous
    root = probe == EndpointProbe.CLUSTER ? eg.alpha.root : eg.tracker.state.x
    for i in eachindex(x₀, root)
        if eg.val.val_x[i] < -tol && fast_abs(x₀[i]) > fast_abs(root[i])
            was_unscaled && fill!(eg.state.col_scaling, 0.0)
            return (false, false)
        end
    end
    eg.state.endpoint_linearized = at_tracker_x && iszero(eg.state.target)
    return (true, false)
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
    J0_norm = inf_norm_matrix(ws.A)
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
        state.cond = max(state.cond, inv(inf_norm_matrix(ws.A)))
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

    if !state.cluster && state.in_singular_endgame && state.singular_steps >= 2
        if state.accuracy < opts.singular_max_accuracy
            accept_singular!(eg, false) && return nothing
        end
    end

    if !state.cluster && state.best_singular_accuracy < opts.singular_max_accuracy
        prev_winding = state.winding_number
        copyto!(state.solution, state.best_singular)
        state.accuracy = state.best_singular_accuracy
        state.winding_number = state.best_singular_winding
        accept_singular!(eg, false) && return nothing
        state.winding_number = prev_winding
    end

    # A standing at-infinity candidate is what stopped a path out of steps; without this the
    # same divergent path is at-infinity on one seed and out-of-steps on another.
    # Re-evaluate the Jacobian at `(ts.x, ts.segment.t)` because singular endpoint checks,
    # rejected steps, or a rewound jump-to-zero probe may have overwritten `ws`.
    if opts.at_infinity_check && eg.val.samples >= 2
        ws = ts.jacobian.workspace
        evaluate_and_jacobian!(
            eg.tracker.corrector.r, ws.A, eg.tracker.homotopy,
            ts.x, ts.segment.t,
        )
        updated!(ws)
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
    if !(t_new > 0.0 && t_new < t_current)
        predict_and_finalize!(eg)
        return nothing
    end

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
