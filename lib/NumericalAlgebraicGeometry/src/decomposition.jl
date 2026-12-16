"""
    IrreducibleDecomposition(; options...)

Compute the numerical irreducible decomposition of a variety: run a
[`Regeneration`](@ref) to obtain witness supersets, then split each into
irreducible components. The [`inconclusive_points`](@ref) of a witness
superset are not split: they are not witness points, count towards no degree or
component, and `inconclusive_points(N)` returns them. The superset's counts are carried
by the [`statistics`](@ref) of the result, and the outcome of its trace test by
[`return_code`](@ref).

Applied to a [`WitnessSet`](@ref) or a vector of them it runs only the splitting
stage, so a regeneration with other options is a separate `solve` whose witness
sets are passed here.

A path that jumps during the splitting can join components into one orbit. A piece of
an orbit is filed as a component when the traces of its points along a pencil of
parallel slices prove it irreducible and, for at most 16 points, no proper subset of it
passes the trace test; an orbit of at most 16 points that no pencil proves is split by
its smallest passing subsets. Above 16 points no subsets are searched, so paths that
swap points between components on two translates of the pencil can file their union as
one component.

## Options

* `tracker_options = TrackerOptions()`, `monodromy_options = MonodromyOptions()`:
  the [`TrackerOptions`](@ref) and [`MonodromyOptions`](@ref) of the regeneration
  and of the splitting alike. The regeneration is `Regeneration(; tracker_options,
  monodromy_options, atol, rtol)` with its default `endgame_options` and
  `trace_tol`. The splitting runs [`Monodromy`](@ref) single loops that record
  permutations and sample with [`weighted_normal`](@ref), without a progress bar
  or warnings, each on a seed drawn from the run's `seed`.
* `trace_tol = 1e-10`: the trace test of a witness superset or of a candidate
  component passes below this relative residual. Positive and finite.
* `incomplete_tol = max(1e-6, trace_tol)`: the trace test of a witness superset
  proves it incomplete above this relative residual, or above the error bound of its
  points where that is larger, see [`trace_test`](@ref). At least `trace_tol`.
* `max_iters = 50`: iterations of the splitting stage per witness superset.
  Non-negative.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
"""
struct IrreducibleDecomposition <: AbstractAlgorithm
    tracker_options::TrackerOptions
    monodromy_options::MonodromyOptions
    trace_tol::Float64
    incomplete_tol::Float64
    max_iters::Int
    atol::Float64
    rtol::Float64
end

function IrreducibleDecomposition(;
        tracker_options::TrackerOptions = TrackerOptions(),
        monodromy_options::MonodromyOptions = MonodromyOptions(),
        trace_tol::Real = 1.0e-10,
        incomplete_tol::Real = max(1.0e-6, trace_tol),
        max_iters::Int = 50,
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
    )
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    incomplete_tol >= trace_tol || throw(
        ArgumentError(
            "`incomplete_tol` ($incomplete_tol) must be at least `trace_tol` ($trace_tol).",
        ),
    )
    check_option(max_iters >= 0, :max_iters, max_iters, "non-negative")
    check_point_tolerances(atol, rtol)
    return IrreducibleDecomposition(
        tracker_options, monodromy_options, Float64(trace_tol), Float64(incomplete_tol),
        max_iters, atol, rtol,
    )
end

algorithm_tracker_options(alg::IrreducibleDecomposition)::TrackerOptions = alg.tracker_options

function decompose(
        Ws::Vector{WitnessSet},
        alg::IrreducibleDecomposition,
        run::RunSettings,
        reported_seed::UInt32,
    )::NumericalIrreducibleDecomposition
    rng = Random.MersenneTwister(seed(run))
    Ws = stable_sort!(copy(Ws), dim_greater)
    out = WitnessSet[]
    codes = Dict{Int, DecompositionCode.T}()
    bound = alg.incomplete_tol

    rejected = zeros(Int, length(Ws))
    for (i, witness) in enumerate(Ws)
        dec, code, witness_bound, rejected[i] = decompose_with_monodromy(witness, alg, rng, run)
        append!(out, dec)
        codes[dim(witness)] = max(code, get(codes, dim(witness), code))
        bound = max(bound, witness_bound)
    end
    # A set that lost paths, stopped its fill-up, left points undecided or had input
    # points rejected as starts can miss whole components, which no trace test sees,
    # and the lower dimensions a regeneration derives from it can miss points.
    for (W, r) in zip(Ws, rejected)
        (may_miss_points(W) || r > 0) || continue
        for d in keys(codes)
            d <= dim(W) && (codes[d] = max(codes[d], DecompositionCode.INCONCLUSIVE))
        end
    end
    return NumericalIrreducibleDecomposition(
        Ws, WitnessSet[as_run_output(W, reported_seed) for W in out], codes, alg.trace_tol, bound,
        sum(W -> W.inconclusive_queries, Ws; init = 0), sum(W -> W.lost_paths, Ws; init = 0) + sum(rejected),
        count(W -> W.monodromy_stopped, Ws), reported_seed,
    )
end

solve(
    F::Union{CompositionSystem, FixedParameterSystem}, alg::IrreducibleDecomposition,
    run::RunSettings,
) = solve(as_system(F), alg, run)

# Every run and the union-find share one notion of point identity: the distance of
# the stage runs, on one chart, never a symmetry quotient.
struct DecompositionPointIdentity{UP <: UniquePoints}
    unique_points::UP
    chart::AffineChart
    master::Vector{Vector{ComplexF64}}
    parent::Vector{Int}
    done::BitVector
    looped::BitVector
end

DecompositionPointIdentity(n::Int, chart::AffineChart) =
    DecompositionPointIdentity(
    UniquePoints(n), chart, Vector{Vector{ComplexF64}}(), Int[], BitVector(), BitVector(),
)

function identity_root!(identity::DecompositionPointIdentity, i::Int)::Int
    parent = identity.parent
    root = i
    while parent[root] != root
        root = parent[root]
    end
    while parent[i] != root
        parent[i], i = root, parent[i]
    end
    return root
end

function union_identities!(
        identity::DecompositionPointIdentity, a::Int, b::Int,
    )::Nothing
    root_a = identity_root!(identity, a)
    root_b = identity_root!(identity, b)
    root_a != root_b && (identity.parent[root_a] = root_b)
    return nothing
end

function point_identity!(
        identity::DecompositionPointIdentity,
        point::Vector{ComplexF64},
        atol::Float64,
        rtol::Float64,
    )::Int
    candidate = length(identity.master) + 1
    id, is_new = add_point!(
        identity.unique_points, point, candidate;
        atol = atol, rtol = rtol,
    )
    if is_new
        push!(identity.master, point)
        push!(identity.parent, candidate)
        push!(identity.done, false)
        push!(identity.looped, false)
    end
    return id
end

# A run lists its points on its own chart.
function point_identity!(
        identity::DecompositionPointIdentity,
        path_result::PathResult,
        atol::Float64,
        rtol::Float64,
    )::Int
    x = copy(solution(path_result))
    isempty(identity.chart) || on_chart!(x, identity.chart)
    return point_identity!(identity, x, atol, rtol)
end

function absorb_monodromy_result!(
        identity::DecompositionPointIdentity,
        result::MonodromyResult,
        atol::Float64,
        rtol::Float64,
    )::Nothing
    # Every distinct endpoint, so the indices are those of the permutations.
    path_results = results(result; singularity = Singularity.ANY)
    indices = Int[point_identity!(identity, r, atol, rtol) for r in path_results]
    Π = monodromy_permutations(result)
    for column in eachcol(Π), (i, j) in enumerate(column)
        (j == 0 || i > length(indices) || j > length(indices)) && continue
        a, b = indices[i], indices[j]
        identity.looped[a] = true
        identity.looped[b] = true
        union_identities!(identity, a, b)
    end
    return nothing
end

# `Inf` unless the test ran over every path of the loop, so missing evidence fails a
# gate that accepts on a small value.
function trace_gate(res::MonodromyResult)::Float64
    statistics(res).trace_collected || return Inf
    return trace_residual(res)
end

# With `single_loop_per_start_solution = true`, newly found points are never queued
# onto the trace loop, so no trace is collected even with zero dropped paths;
# finding a point outside the input set already proves it incomplete.
discovered_new_points(res::MonodromyResult)::Bool =
    nsolutions(res; singularity = Singularity.ANY) > statistics(res).valid_starts

# One run of the splitting: trace-tested single loops that record permutations.
# Each run needs a fresh seed off `rng`; reusing one rebuilds the identical loops
# and the iteration never converges.
function breakup_run(
        G::System, starts::Vector{Vector{ComplexF64}}, L::AffineSubspace,
        alg::IrreducibleDecomposition, rng::Random.MersenneTwister, run::RunSettings,
        ambient_vars::Int,
    )::MonodromyResult{System, AffineSubspace{ComplexF64}}
    N = nvariables(G)
    monodromy = if ambient_vars < N
        stage_monodromy(
            starts, L, alg.tracker_options, alg.monodromy_options, alg.atol, alg.rtol;
            parameter_sampler = LiftedSubspaceSampler(ambient_vars, N),
            stop_on_trace_test = false, record_permutations = true,
            single_loop_per_start_solution = true,
        )
    else
        stage_monodromy(
            starts, L, alg.tracker_options, alg.monodromy_options, alg.atol, alg.rtol;
            trace_tol = alg.trace_tol, record_permutations = true,
            single_loop_per_start_solution = true,
        )
    end
    return solve(G, monodromy, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
end

# The subsets of an orbit with more points than this are not searched.
const MAX_SPLIT_POINTS = 16

# The combinatorial trace test tests up to 2^MAX_COMBINATORIAL_ORBITS unions of orbits.
const MAX_COMBINATORIAL_ORBITS = 10

# Per-point traces along one fixed pencil of parallel translates for all witness
# points of a decomposition, so traces of orbits and unions of orbits are sums of
# cached values without further path tracking.
struct PointTraces
    direction::Vector{ComplexF64}
    step_unit::Float64
    traces::Vector{Matrix{ComplexF64}}
    norms::Vector{Float64}
    errors::Vector{Float64}
    valid::BitVector
end

function PointTraces(
        L::AffineSubspace{ComplexF64},
        points::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        rng::Random.MersenneTwister,
        trace_vars::Int,
    )::PointTraces
    direction = LA.normalize!(randn(rng, ComplexF64, codim(L)))
    step_unit = trace_step(points, chart, trace_vars)
    return PointTraces(
        direction, step_unit, Matrix{ComplexF64}[], Float64[], Float64[], BitVector(),
    )
end

function update_point_traces_range!(
        pt::PointTraces,
        G::System,
        L::AffineSubspace{ComplexF64},
        pts::Vector{Vector{ComplexF64}},
        lo::Int,
        hi::Int,
        chart::AffineChart,
        rng::Random.MersenneTwister,
        run::RunSettings,
        tracker_options::TrackerOptions,
        trace_vars::Int,
    )::Nothing
    batch = pts[lo:hi]
    m = length(batch)
    P = pencil_points(
        G, L, batch, chart, pt.direction, Float64[1.0, -1.0, 0.0], rng, run;
        tracker_options, trace_vars, step_scale = pt.step_unit,
    )
    if !isempty(P)
        C₁, C₋₁, C₀ = (T.points for T in P)
        for i in 1:m
            tr = hcat(
                view(C₋₁[i], 1:trace_vars),
                view(C₀[i], 1:trace_vars),
                view(C₁[i], 1:trace_vars),
            )
            ν = LA.norm(view(C₋₁[i], 1:trace_vars)) +
                LA.norm(view(C₀[i], 1:trace_vars)) +
                LA.norm(view(C₁[i], 1:trace_vars))
            err = P[2].errors[i] + 2 * P[3].errors[i] + P[1].errors[i]
            push!(pt.traces, tr)
            push!(pt.norms, ν)
            push!(pt.errors, err)
            push!(pt.valid, true)
        end
        return nothing
    end
    if m == 1
        push!(pt.traces, zeros(ComplexF64, trace_vars, 3))
        push!(pt.norms, 0.0)
        push!(pt.errors, Inf)
        push!(pt.valid, false)
        return nothing
    end
    mid = (lo + hi) >>> 1
    update_point_traces_range!(
        pt, G, L, pts, lo, mid, chart, rng, run, tracker_options, trace_vars,
    )
    update_point_traces_range!(
        pt, G, L, pts, mid + 1, hi, chart, rng, run, tracker_options, trace_vars,
    )
    return nothing
end

function update_point_traces!(
        pt::PointTraces,
        G::System,
        L::AffineSubspace{ComplexF64},
        master::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        rng::Random.MersenneTwister,
        run::RunSettings,
        tracker_options::TrackerOptions,
        trace_vars::Int,
    )::Nothing
    n_old = length(pt.valid)
    n_new = length(master)
    n_new <= n_old && return nothing
    new_pts = master[(n_old + 1):n_new]
    update_point_traces_range!(
        pt, G, L, new_pts, 1, length(new_pts), chart, rng, run, tracker_options, trace_vars,
    )
    return nothing
end

function cached_trace_residual(pt::PointTraces, idx::Vector{Int})::Float64
    isempty(idx) && return NaN
    for k in idx
        (k <= length(pt.valid) && pt.valid[k]) || return NaN
    end
    sums = zeros(ComplexF64, size(pt.traces[first(idx)]))
    scale = 0.0
    for k in idx
        sums .+= pt.traces[k]
        scale += pt.norms[k]
    end
    return trace_residual(sums, scale)
end

function cached_trace_passes(pt::PointTraces, idx::Vector{Int}, trace_tol::Float64)::Bool
    isempty(idx) && return false
    for k in idx
        (k <= length(pt.valid) && pt.valid[k]) || return false
    end
    sums = zeros(ComplexF64, size(pt.traces[first(idx)]))
    scale = 0.0
    err = 0.0
    for k in idx
        sums .+= pt.traces[k]
        scale += pt.norms[k]
        err += pt.errors[k]
    end
    bound = 100 * (err / scale + eps())
    res = trace_residual(sums, scale)
    return isfinite(bound) && isfinite(res) && res < min(trace_tol, bound)
end

function slice_traces_view(pt::PointTraces, idx::Vector{Int})
    return (;
        traces = pt.traces[idx],
        norms = pt.norms[idx],
        errors = pt.errors[idx],
    )
end

function certify_with_long_step(
        T,
        T_long,
        pencil,
        G::System,
        L::AffineSubspace{ComplexF64},
        P_grown::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        alg::IrreducibleDecomposition,
        rng::Random.MersenneTwister,
        filing_run::RunSettings,
        amb::Int,
    )::Vector{Vector{Int}}
    tests = [T]
    isempty(T_long.traces) || push!(tests, T_long)
    pieces = irreducible_pieces(tests, pencil, alg.trace_tol)
    if !isempty(pieces) || isempty(T_long.traces)
        return pieces
    end
    # Only retry `T_long` on fresh random directions when `T` and `pencil` already
    # agree, to distinguish a single-direction path jump from an incomplete shadow
    # (which fails on every generic direction).
    isempty(irreducible_pieces([T], pencil, alg.trace_tol)) && return pieces
    for _ in 1:4
        T_long_try = slice_traces(
            G, L, P_grown, chart, rng, filing_run;
            alg.tracker_options, step_scale = LONG_STEP, trace_vars = amb,
        )
        isempty(T_long_try.traces) && continue
        pieces = irreducible_pieces([T, T_long_try], pencil, alg.trace_tol)
        isempty(pieces) || return pieces
    end
    return Vector{Int}[]
end

function certify_orbit_pieces!(
        decomposition::Vector{WitnessSet},
        done::BitVector,
        orbit_indices::Vector{Int},
        G::System,
        L::AffineSubspace{ComplexF64},
        master::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        T,
        alg::IrreducibleDecomposition,
        rng::Random.MersenneTwister,
        filing_run::RunSettings,
        amb::Int;
        cached::Bool = false,
    )::Int
    P_grown = master[orbit_indices]
    T_long = slice_traces(
        G, L, P_grown, chart, rng, filing_run;
        alg.tracker_options, step_scale = LONG_STEP, trace_vars = amb,
    )
    pencil = trace_pencil(G, L, P_grown, chart, rng, filing_run, alg.tracker_options, amb)
    isempty(pencil.translates) && return -1
    pieces = certify_with_long_step(
        T, T_long, pencil, G, L, P_grown, chart, alg, rng, filing_run, amb,
    )
    if isempty(pieces) && cached
        # A path swap on the cached pencil can contradict `pencil`; retry with a fresh slice.
        T_fresh = slice_traces(
            G, L, P_grown, chart, rng, filing_run;
            alg.tracker_options, trace_vars = amb,
        )
        if !isempty(T_fresh.traces)
            pieces = certify_with_long_step(
                T_fresh, T_long, pencil, G, L, P_grown, chart, alg, rng, filing_run, amb,
            )
        end
    end
    isempty(pieces) && return 0
    for piece in pieces
        push!(
            decomposition,
            WitnessSet(
                G, L, master[orbit_indices[piece]];
                ambient_vars = amb,
                irreducibility = Irreducibility.IRREDUCIBLE,
            ),
        )
    end
    for k in orbit_indices
        done[k] = true
    end
    return 1
end

function certify_degree1_orbits!(
        decomposition::Vector{WitnessSet},
        done::BitVector,
        candidates::Vector{Int},
        G::System,
        L::AffineSubspace{ComplexF64},
        master::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        alg::IrreducibleDecomposition,
        rng::Random.MersenneTwister,
        filing_run::RunSettings,
        amb::Int,
    )::Nothing
    isempty(candidates) && return nothing
    # Batch only candidates whose scale is comparable to the batch median so a
    # large-norm point on a higher-degree component is never tested with a tiny
    # relative step.
    batch_scale = trace_step(master[candidates], chart, amb)
    batched = Int[]
    singles = Int[]
    for k in candidates
        s_k = trace_step([master[k]], chart, amb)
        ratio = s_k / batch_scale
        if isfinite(ratio) && 0.1 <= ratio <= 10.0
            push!(batched, k)
        else
            push!(singles, k)
        end
    end
    if !isempty(batched)
        T_long = slice_traces(
            G, L, master[batched], chart, rng, filing_run;
            alg.tracker_options, step_scale = LONG_STEP, trace_vars = amb,
        )
        if !isempty(T_long.traces)
            for (j, k) in enumerate(batched)
                scale = T_long.norms[j]
                bound = 100 * (T_long.errors[j] / scale + eps())
                res = trace_residual(T_long.traces[j], scale)
                if isfinite(bound) && isfinite(res) && res < min(alg.trace_tol, bound)
                    push!(
                        decomposition,
                        WitnessSet(
                            G, L, [master[k]];
                            ambient_vars = amb,
                            irreducibility = Irreducibility.IRREDUCIBLE,
                        ),
                    )
                    done[k] = true
                end
            end
        else
            append!(singles, batched)
        end
    end
    for k in singles
        T_unit = slice_traces(
            G, L, [master[k]], chart, rng, filing_run;
            alg.tracker_options, step_scale = 1.0, trace_vars = amb,
        )
        isempty(T_unit.traces) && continue
        u_scale = T_unit.norms[1]
        u_bound = 100 * (T_unit.errors[1] / u_scale + eps())
        u_res = trace_residual(T_unit.traces[1], u_scale)
        (isfinite(u_bound) && isfinite(u_res) && u_res < min(alg.trace_tol, u_bound)) || continue
        T_k = slice_traces(
            G, L, [master[k]], chart, rng, filing_run;
            alg.tracker_options, step_scale = LONG_STEP, trace_vars = amb,
        )
        isempty(T_k.traces) && continue
        scale = T_k.norms[1]
        bound = 100 * (T_k.errors[1] / scale + eps())
        res = trace_residual(T_k.traces[1], scale)
        if isfinite(bound) && isfinite(res) && res < min(alg.trace_tol, bound)
            push!(
                decomposition,
                WitnessSet(
                    G, L, [master[k]];
                    ambient_vars = amb,
                    irreducibility = Irreducibility.IRREDUCIBLE,
                ),
            )
            done[k] = true
        end
    end
    return nothing
end

function certify_orbit_unions!(
        decomposition::Vector{WitnessSet},
        done::BitVector,
        orbit_of::Dict{Int, Vector{Int}},
        G::System,
        L::AffineSubspace{ComplexF64},
        master::Vector{Vector{ComplexF64}},
        chart::AffineChart,
        pt::PointTraces,
        alg::IrreducibleDecomposition,
        rng::Random.MersenneTwister,
        filing_run::RunSettings,
        amb::Int,
    )::Nothing
    remaining = Vector{Vector{Int}}()
    for orbit in values(orbit_of)
        o = [k for k in orbit if !done[k]]
        isempty(o) && continue
        t = cached_trace_residual(pt, o)
        (isfinite(t) && t >= alg.trace_tol) || continue
        push!(remaining, o)
    end
    m = length(remaining)
    (2 <= m <= MAX_COMBINATORIAL_ORBITS) || return nothing
    masks = Int[mask for mask in 1:((1 << m) - 1) if count_ones(mask) >= 2]
    sort!(masks; by = count_ones)
    used = 0
    union_idx = Int[]
    for mask in masks
        (mask & used) == 0 || continue
        empty!(union_idx)
        for j in 1:m
            ((mask >> (j - 1)) & 1) == 1 && append!(union_idx, remaining[j])
        end
        cached_trace_passes(pt, union_idx, alg.trace_tol) || continue
        idx_copy = copy(union_idx)
        status = certify_orbit_pieces!(
            decomposition, done, idx_copy, G, L, master, chart,
            slice_traces_view(pt, idx_copy), alg, rng, filing_run, amb;
            cached = true,
        )
        status == 1 && (used |= mask)
    end
    return nothing
end

# An orbit's points on parallel translates of its slice, with the random linear forms
# whose power sums are taken along them.
struct TracePencil
    translates::Vector{PencilTranslate}
    forms::Vector{Vector{ComplexF64}}
    trace_vars::Int
end

# The pieces of an orbit to file as components, from the traces of its points on fresh
# slices and along a pencil of translates of its own: the trace test passes on each piece
# and on no proper subset of one, and the power-sum differences of a piece leave only its
# indicator null. A path that jumps onto another component joins two orbits into a
# union whose trace passes, and its parts pass too, which splits it. A path that swaps
# two points on one translate of the pencil leaves only the union of their components
# null, and the pencil without that translate splits it, so of the pencil and the
# pencils short of one translate the one that proves the most pieces decides. Swaps on
# two translates escape that, so a piece small enough is searched for passing subsets.
# None when a part fails, when the search contradicts the pencil, or when no pencil
# proves the pieces of an orbit too large to search.
function irreducible_pieces(
        tests::Vector{T}, pencil::TracePencil, trace_tol::Float64,
    )::Vector{Vector{Int}} where {T}
    # The residual of a complete set comes from its points' errors and the rounding of
    # the sums, the residual of a set that misses points from curvature as well, which
    # on a nearly flat component stays below `trace_tol`. A point of unknown error
    # leaves the residual unexplained.
    # Precompute trace defect vectors `d_i = T_i[:, 1] - 2*T_i[:, 2] + T_i[:, 3]` for
    # each test so `passes(S)` and meet-in-the-middle avoid summing 3-column matrices.
    first_test = first(tests)
    n_pts = length(first_test.traces)
    n_vars = size(first_test.traces[1], 1)
    defects_per_test = Vector{Matrix{ComplexF64}}(undef, length(tests))
    @inbounds for (ti, test) in enumerate(tests)
        M = Matrix{ComplexF64}(undef, n_vars, n_pts)
        for i in 1:n_pts
            tr = test.traces[i]
            for r in 1:n_vars
                M[r, i] = tr[r, 1] - 2.0 * tr[r, 2] + tr[r, 3]
            end
        end
        defects_per_test[ti] = M
    end
    defect_sum = Vector{ComplexF64}(undef, n_vars)
    function passes(S::AbstractVector{Int})::Bool
        isempty(S) && return false
        @inbounds for ti in eachindex(tests)
            test = tests[ti]
            M = defects_per_test[ti]
            scale = 0.0
            err = 0.0
            fill!(defect_sum, zero(ComplexF64))
            for i in S
                scale += test.norms[i]
                err += test.errors[i]
                for r in 1:n_vars
                    defect_sum[r] += M[r, i]
                end
            end
            (isfinite(scale) && scale > 0.0) || return false
            bound = 100.0 * (err / scale + eps())
            isfinite(bound) || return false
            res = LA.norm(defect_sum) / scale
            (isfinite(res) && res < min(trace_tol, bound)) || return false
        end
        return true
    end
    points = collect(1:n_pts)
    passes(points) || return Vector{Int}[]
    proven = Vector{Int}[]
    translates = eachindex(pencil.translates)
    for dropped in 0:length(translates)
        D = power_sum_differences(
            pencil.translates[setdiff(translates, dropped)], pencil.forms, length(points),
            pencil.trace_vars,
        )
        pieces, full_rank = trace_null_space_groups(D)
        if length(pieces) > length(proven) &&
                all(
                S -> passes(S) &&
                    (length(pieces) == 1 ? full_rank : trace_rank(D[:, S])) == length(S) - 1,
                pieces,
            )
            proven = pieces
        end
    end
    first_defects = defects_per_test[1]
    if isempty(proven)
        length(points) > MAX_SPLIT_POINTS && return Vector{Int}[]
        return passing_parts(passes, points, first_defects, first_test.norms, first_test.errors, trace_tol)
    end
    # A passing proper subset of a piece the pencil proves irreducible contradicts it,
    # and then neither proof is trusted.
    for piece in proven
        length(piece) <= MAX_SPLIT_POINTS &&
            !isempty(smallest_passing_subset(passes, piece, first_defects, first_test.norms, first_test.errors, trace_tol)) &&
            return Vector{Int}[]
    end
    return proven
end

# The parts of `rest` into which the smallest passing subsets split it, none when what is
# left of it fails.
function passing_parts(
        passes::F, rest::Vector{Int},
        defects::Matrix{ComplexF64}, norms::Vector{Float64},
        errors::Vector{Float64}, trace_tol::Float64,
    )::Vector{Vector{Int}} where {F}
    parts = Vector{Int}[]
    S = smallest_passing_subset(passes, rest, defects, norms, errors, trace_tol)
    while !isempty(S)
        push!(parts, S)
        rest = setdiff(rest, S)
        passes(rest) || return Vector{Int}[]
        S = smallest_passing_subset(passes, rest, defects, norms, errors, trace_tol)
    end
    push!(parts, rest)
    return parts
end

# Deterministic unit-L2 complex vector for Cauchy-Schwarz 1D projection of trace defects.
function mitm_projection_vector(n_vars::Int)::Vector{ComplexF64}
    w = Vector{ComplexF64}(undef, n_vars)
    s2 = 0.0
    @inbounds for r in 1:n_vars
        wr = complex(cos(1.618033988749895 * r), sin(2.718281828459045 * r))
        w[r] = wr
        s2 += abs2(wr)
    end
    inv_norm = inv((1.0 + 4.0 * n_vars * eps()) * sqrt(s2))
    @inbounds for r in 1:n_vars
        w[r] *= inv_norm
    end
    return w
end

# Lexicographic comparison between two subsets of equal cardinality encoded as bitmasks
# over `1:n` (bit `b - 1` corresponds to element `b`), returning `true` when `a` precedes `b`.
@inline function mask_lex_less(a::UInt32, b::UInt32)::Bool
    diff = a ⊻ b
    iszero(diff) && return false
    lowest = diff & (~diff + UInt32(1))
    return !iszero(a & lowest)
end

# The first proper subset of `idx`, by increasing size, on which `passes` holds. Where
# a set passes, the rest of a passing superset passes too, so half the sizes suffice.
# Uses a Cauchy-Schwarz 1D projection and meet-in-the-middle over the two halves so
# `|Re(w' * ∑ d_i)| <= ||∑ d_i||_2` prunes non-matching subsets without missing any match.
function smallest_passing_subset(
        passes::F, idx::Vector{Int},
        defects::Matrix{ComplexF64}, norms::Vector{Float64},
        errors::Vector{Float64}, trace_tol::Float64,
    )::Vector{Int} where {F}
    n = length(idx)
    max_k = n ÷ 2
    max_k == 0 && return Int[]
    n_vars = size(defects, 1)
    w = mitm_projection_vector(n_vars)
    proj = Vector{Float64}(undef, n)
    total_norm = 0.0
    total_err = 0.0
    sum_d_norm = 0.0
    @inbounds for pos in 1:n
        pt_i = idx[pos]
        total_norm += norms[pt_i]
        total_err += errors[pt_i]
        acc = 0.0
        d2 = 0.0
        for r in 1:n_vars
            d = defects[r, pt_i]
            wr = w[r]
            acc += real(wr) * real(d) + imag(wr) * imag(d)
            d2 += abs2(d)
        end
        proj[pos] = acc
        sum_d_norm += sqrt(d2)
    end
    eps_bound = min(trace_tol * total_norm, 100.0 * (total_err + eps() * total_norm)) +
        (16.0 * n + 2.0 * n_vars + 8.0) * eps() * max(sum_d_norm, total_norm)
    if !isfinite(eps_bound) || !all(isfinite, proj)
        # Fallback to direct subset scan if any projection or bound is non-finite.
        S_buf = Vector{Int}(undef, max_k)
        for k in 1:max_k
            c = collect(1:k)
            Sk = view(S_buf, 1:k)
            while true
                @inbounds for j in 1:k
                    Sk[j] = idx[c[j]]
                end
                passes(Sk) && return collect(Sk)
                i = k
                while i > 0 && c[i] == n - k + i
                    i -= 1
                end
                i == 0 && break
                c[i] += 1
                for j in (i + 1):k
                    c[j] = c[j - 1] + 1
                end
            end
        end
        return Int[]
    end

    nL = n ÷ 2
    nR = n - nL
    # Build left-half states grouped by cardinality `0:min(nL, max_k)`.
    left_vals = [Float64[] for _ in 0:nL]
    left_masks = [UInt32[] for _ in 0:nL]
    n_left = 1 << nL
    l_sums = Vector{Float64}(undef, n_left)
    l_sums[1] = 0.0
    push!(left_vals[1], 0.0)
    push!(left_masks[1], UInt32(0))
    @inbounds for mask in 1:(n_left - 1)
        bit = trailing_zeros(mask)
        prev = mask & (mask - 1)
        s = l_sums[prev + 1] + proj[bit + 1]
        l_sums[mask + 1] = s
        pc = count_ones(mask)
        if pc <= max_k
            push!(left_vals[pc + 1], s)
            push!(left_masks[pc + 1], UInt32(mask))
        end
    end

    # Build right-half states grouped by cardinality `0:min(nR, max_k)` and sort by value.
    right_vals = [Float64[] for _ in 0:min(nR, max_k)]
    right_masks = [UInt32[] for _ in 0:min(nR, max_k)]
    n_right = 1 << nR
    r_sums = Vector{Float64}(undef, n_right)
    r_sums[1] = 0.0
    push!(right_vals[1], 0.0)
    push!(right_masks[1], UInt32(0))
    @inbounds for mask in 1:(n_right - 1)
        bit = trailing_zeros(mask)
        prev = mask & (mask - 1)
        s = r_sums[prev + 1] + proj[nL + bit + 1]
        r_sums[mask + 1] = s
        pc = count_ones(mask)
        if pc <= max_k
            push!(right_vals[pc + 1], s)
            push!(right_masks[pc + 1], UInt32(mask))
        end
    end
    for b in eachindex(right_vals)
        vals = right_vals[b]
        masks = right_masks[b]
        length(vals) <= 1 && continue
        perm = stable_sortperm(vals, isless)
        right_vals[b] = vals[perm]
        right_masks[b] = masks[perm]
    end

    S_buf = Vector{Int}(undef, max_k)
    @inbounds for k in 1:max_k
        best_mask = UInt32(0)
        found = false
        Sk = view(S_buf, 1:k)
        kL_lo = max(0, k - min(nR, max_k))
        kL_hi = min(k, nL)
        for kL in kL_lo:kL_hi
            kR = k - kL
            lvals = left_vals[kL + 1]
            lmasks = left_masks[kL + 1]
            rvals = right_vals[kR + 1]
            rmasks = right_masks[kR + 1]
            nr = length(rvals)
            nr == 0 && continue
            for li in eachindex(lvals)
                pL = lvals[li]
                mL = lmasks[li]
                lo_val = -pL - eps_bound
                hi_val = -pL + eps_bound
                ri = searchsortedfirst(rvals, lo_val)
                while ri <= nr && rvals[ri] <= hi_val
                    full_mask = mL | (rmasks[ri] << nL)
                    if !found || mask_lex_less(full_mask, best_mask)
                        pos = 0
                        m = full_mask
                        while !iszero(m)
                            bit = trailing_zeros(m)
                            pos += 1
                            Sk[pos] = idx[bit + 1]
                            m &= m - UInt32(1)
                        end
                        if passes(Sk)
                            best_mask = full_mask
                            found = true
                        end
                    end
                    ri += 1
                end
            end
        end
        if found
            out = Vector{Int}(undef, k)
            pos = 0
            m = best_mask
            while !iszero(m)
                bit = trailing_zeros(m)
                pos += 1
                out[pos] = idx[bit + 1]
                m &= m - UInt32(1)
            end
            return out
        end
    end
    return Int[]
end

# Along a pencil of parallel slices, the power sum `Σ (a·x)ʲ` over a set of points that
# holds every point of its components is a polynomial of degree at most `j` in the step
# (Sommese, Verschelde and Wampler), so its divided differences of order `j + 1` vanish.
# One row per form, power and window of `j + 2` consecutive translates, the points as
# columns. To first order the noise of a row's product with a vector of entries at most
# one in modulus is at most the sum of its entries' noise from the points' errors and
# the rounding; each row is divided by a hundred times that sum and by the root of the
# number of rows, so the indicators of components and every unit vector they span stay
# below one, however many points and rows there are.
function power_sum_differences(
        translates::Vector{PencilTranslate},
        forms::Vector{Vector{ComplexF64}}, n::Int,
        trace_vars::Int = isempty(forms) ? 0 : length(first(forms)),
    )::Matrix{ComplexF64}
    T = length(translates)
    (T < 3 || n == 0 || isempty(forms)) && return zeros(ComplexF64, 0, n)
    steps = Float64[tr.step for tr in translates]
    perm = stable_sortperm(steps, isless)
    sorted = translates[perm]
    t = steps[perm]

    # Precompute point norms once across all forms, degrees, and windows.
    pt_norms = Matrix{Float64}(undef, T, n)
    @inbounds for m in 1:T
        pts_m = sorted[m].points
        for i in 1:n
            pt_norms[m, i] = LA.norm(view(pts_m[i], 1:trace_vars))
        end
    end
    first_pos = findfirst(==(1), perm)::Int
    scale = sum(view(pt_norms, first_pos, :)) / n
    inv_scale = inv(scale)

    max_rows = length(forms) * (((T - 2) * (T - 1)) ÷ 2)
    out_cols = Matrix{ComplexF64}(undef, n, max_rows)
    row_count = 0

    U = Matrix{ComplexF64}(undef, T, n)
    absU = Matrix{Float64}(undef, T, n)
    Upow = Matrix{ComplexF64}(undef, T, n)
    absUpow = Matrix{Float64}(undef, T, n)
    absUprev = Matrix{Float64}(undef, T, n)
    dU = Matrix{Float64}(undef, T, n)
    w = Vector{Float64}(undef, T)

    @inbounds for a in forms
        norm_a = LA.norm(a)
        len_a = length(a)
        for m in 1:T
            pts_m = sorted[m].points
            errs_m = sorted[m].errors
            for i in 1:n
                p = pts_m[i]
                s = zero(ComplexF64)
                for c in 1:len_a
                    s += a[c] * p[c]
                end
                umi = s * inv_scale
                U[m, i] = umi
                absU[m, i] = abs(umi)
                dU[m, i] = norm_a * (errs_m[i] + eps() * pt_norms[m, i]) * inv_scale
            end
        end
        copyto!(Upow, U)
        copyto!(absUpow, absU)
        fill!(absUprev, 1.0)

        for j in 1:(T - 2)
            len_w = j + 2
            for k in 1:(T - j - 1)
                w_end = k + j + 1
                for q in 1:len_w
                    m = k + q - 1
                    tm = t[m]
                    prod_val = 1.0
                    for l in k:w_end
                        l == m && continue
                        prod_val *= tm - t[l]
                    end
                    w[q] = inv(prod_val)
                end
                noise = 0.0
                for i in 1:n
                    s_i = 0.0
                    for q in 1:len_w
                        m = k + q - 1
                        s_i += abs(w[q]) * (
                            j * absUprev[m, i] * dU[m, i] +
                                (j + 2) * eps() * absUpow[m, i]
                        )
                    end
                    noise += s_i
                end
                (isfinite(noise) && noise > 0.0) || continue
                inv_denom = inv(100.0 * noise)
                row_count += 1
                for i in 1:n
                    acc = zero(ComplexF64)
                    for q in 1:len_w
                        acc += w[q] * Upow[k + q - 1, i]
                    end
                    out_cols[i, row_count] = acc * inv_denom
                end
            end
            if j < T - 2
                for idx in eachindex(Upow)
                    absUprev[idx] = absUpow[idx]
                    Upow[idx] *= U[idx]
                    absUpow[idx] *= absU[idx]
                end
            end
        end
    end
    row_count == 0 && return zeros(ComplexF64, 0, n)
    D = Matrix{ComplexF64}(undef, row_count, n)
    inv_sqrt = inv(sqrt(Float64(row_count)))
    @inbounds for j in 1:n, i in 1:row_count
        D[i, j] = out_cols[j, i] * inv_sqrt
    end
    return D
end

function trace_rank(D::AbstractMatrix{ComplexF64})::Int
    m, n = size(D)
    (m == 0 || n == 0) && return 0
    if m > n
        # Tall matrix: QR reduction avoids computing an `m × m` left-singular space.
        return count(>(1.0), LA.svdvals(LA.qr(D).R))
    end
    return count(>(1.0), LA.svdvals(D))
end

# The indicator of every union of components lies in the null space of the power-sum
# differences. Once they have rows enough, that null space holds nothing else, so the
# points of one component share their row of an orthonormal basis of it, and the rows
# of two components lie at least `√(2/n)` apart.
function trace_null_space_groups(D::Matrix{ComplexF64})::Tuple{Vector{Vector{Int}}, Int}
    m, n = size(D)
    F = if m >= n && n > 0
        # Thin QR + square `n × n` SVD gives exact `S` and `V` without O(m^3) / 16*m^2 `F.U`.
        LA.svd(LA.qr(D).R; full = false)
    else
        LA.svd(D; full = true)
    end
    rank = count(>(1.0), F.S)
    N = view(F.V, :, (rank + 1):n)
    grouped = falses(n)
    groups = Vector{Int}[]
    thresh = inv(sqrt(2n))
    for i in 1:n
        grouped[i] && continue
        group = [j for j in i:n if !grouped[j] && LA.norm(view(N, i, :) - view(N, j, :)) < thresh]
        grouped[group] .= true
        push!(groups, group)
    end
    return groups, rank
end

function random_trace_form(
        rng::Random.MersenneTwister, trace_vars::Int, N::Int,
    )::Vector{ComplexF64}
    form = zeros(ComplexF64, N)
    inv_sqrt = inv(sqrt(Float64(trace_vars)))
    @inbounds for i in 1:trace_vars
        form[i] = randn(rng, ComplexF64) * inv_sqrt
    end
    return form
end

# The pencil of an orbit's points at the steps `0, 1/2, -1/2, 1, -1, …` of a random
# direction, in the unit of `pencil_points`, extended until the rank of its power-sum
# differences reaches `n - 1`, where the points form one component, or two steps add
# none; then by one spare step, which a swap of two points on one translate needs. A
# translate that loses a point is moved again nearer to the slice, off those steps;
# where that loses one too, a path passes near a branch point of this pencil, and
# another direction starts over. Without translates when three directions fail.
function trace_pencil(
        G::System, L::AffineSubspace{ComplexF64}, points::Vector{Vector{ComplexF64}},
        chart::AffineChart, rng::Random.MersenneTwister, run::RunSettings,
        tracker_options::TrackerOptions, trace_vars::Int = nvariables(G),
    )::TracePencil
    n = length(points)
    N = length(first(points))
    base_forms = [random_trace_form(rng, trace_vars, N) for _ in 1:2]
    max_forms = min(n, max(2, 2 * trace_vars + 4))
    step(m) = (isodd(m) ? (m + 1) / 2 : -m / 2) / 2
    for _ in 1:3
        direction = LA.normalize!(randn(rng, ComplexF64, codim(L)))
        forms = copy(base_forms)
        pencil = TracePencil(PencilTranslate[], forms, trace_vars)
        function extend!(t)
            for shift in (0.0, 1 / 6, 1 / 3)
                u = t - sign(t) * shift
                P = pencil_points(
                    G, L, points, chart, direction, [u], rng, run;
                    tracker_options, trace_vars,
                )
                isempty(P) && continue
                push!(pencil.translates, only(P))
                return true
            end
            return false
        end
        rank = 0
        stalls = 0
        m = 0
        if n >= 2
            P_init = pencil_points(
                G, L, points, chart, direction, [0.0, step(1), step(2), step(3)], rng, run;
                tracker_options, trace_vars,
            )
            if !isempty(P_init)
                r2 = trace_rank(power_sum_differences(P_init[1:3], forms, n, trace_vars))
                if r2 >= n - 1
                    append!(pencil.translates, P_init)
                    return pencil
                end
                stalls = r2 == 0 ? 1 : 0
                rank = r2
                r3 = trace_rank(power_sum_differences(P_init, forms, n, trace_vars))
                stalls = r3 == rank ? stalls + 1 : 0
                rank = r3
                m = 3
                append!(pencil.translates, P_init)
                # Before tracking extra translates, adaptively add random linear forms on
                # the already-tracked translates while rank grows.
                while rank < n - 1 && length(forms) < max_forms
                    prev_len = length(forms)
                    add_n = min(max_forms - prev_len, max(2, min(4, cld(n - 1 - rank, 3))))
                    for _ in 1:add_n
                        push!(forms, random_trace_form(rng, trace_vars, N))
                    end
                    grown = trace_rank(power_sum_differences(pencil.translates, forms, n, trace_vars))
                    if grown > rank
                        rank = grown
                        stalls = 0
                    else
                        resize!(forms, prev_len)
                        break
                    end
                end
            end
        end
        if isempty(pencil.translates)
            extend!(0.0) || continue
        end
        while rank < n - 1 && stalls < 2 && m <= n + 2
            m += 1
            extend!(step(m)) || break
            length(pencil.translates) < 3 && continue
            grown = trace_rank(power_sum_differences(pencil.translates, forms, n, trace_vars))
            stalls = grown == rank ? stalls + 1 : 0
            rank = grown
        end
        (rank >= n - 1 || stalls == 2) || continue
        n > 1 && extend!(step(m + 1))
        return pencil
    end
    return TracePencil(PencilTranslate[], base_forms, trace_vars)
end

function decompose_with_monodromy(
        W::WitnessSet, alg::IrreducibleDecomposition, rng::Random.MersenneTwister,
        run::RunSettings,
    )::Tuple{Vector{WitnessSet}, DecompositionCode.T, Float64, Int}
    P = solutions(W)
    L = subspace(W)
    G = system(W)
    n = ambient_dim(L)
    max_iters = alg.max_iters
    warning = !is_nested(run)
    atol = alg.atol
    rtol = alg.rtol
    decomposition = WitnessSet[]

    amb = W.ambient_vars

    if isempty(P) || dim(L) >= n
        for p in P
            push!(
                decomposition,
                WitnessSet(G, L, [p]; ambient_vars = amb, irreducibility = Irreducibility.IRREDUCIBLE),
            )
        end
        return decomposition, DecompositionCode.COMPLETE, alg.incomplete_tol, 0
    end

    res = breakup_run(G, P, L, alg, rng, run, amb)
    rejected = length(P) - statistics(res).valid_starts

    # One loop fragments a component into partial orbits and every run lists its
    # points anew, so orbits are merged by point identity across iterations, on the
    # chart of the first run.
    identity = DecompositionPointIdentity(n, chart(res))
    # The run's starts are the input points refined, so they come first and only the
    # points beyond them count as found.
    for r in view(results(res; singularity = Singularity.ANY), 1:statistics(res).valid_starts)
        point_identity!(identity, r, atol, rtol)
    end
    ninput = length(identity.master)
    absorb_monodromy_result!(identity, res, atol, rtol)
    master = identity.master
    done = identity.done
    looped = identity.looped
    running_degree = length(master)
    filing_run = RunSettings(run; show_progress = false, nested = true)
    pt = isempty(master) ?
        PointTraces(ComplexF64[], 1.0, Matrix{ComplexF64}[], Float64[], Float64[], BitVector()) :
        PointTraces(L, master, identity.chart, rng, amb)

    iter = 0
    inconclusive = 0
    unproven = 0
    prev_orbits = length(master) + 1
    while any(!, done)
        iter += 1
        iter > max_iters && break
        certified_before = length(decomposition)

        if iter > 1
            active = [master[k] for k in eachindex(master) if !done[k]]
            n_before = length(master)
            res = breakup_run(G, active, L, alg, rng, run, amb)
            absorb_monodromy_result!(identity, res, atol, rtol)
            running_degree += length(master) - n_before
        end

        update_point_traces!(
            pt, G, L, master, identity.chart, rng, filing_run, alg.tracker_options, amb,
        )

        orbit_of = Dict{Int, Vector{Int}}()
        for k in eachindex(master)
            done[k] && continue
            push!(get!(orbit_of, identity_root!(identity, k), Int[]), k)
        end

        # Fast-path degree-1 identification: batch all single-point orbits whose
        # monodromy loop succeeded and whose cached trace passes.
        deg1_candidates = Int[]
        for orbit in values(orbit_of)
            length(orbit) == 1 || continue
            k = orbit[1]
            looped[k] || continue
            cached_trace_passes(pt, orbit, alg.trace_tol) && push!(deg1_candidates, k)
        end
        certify_degree1_orbits!(
            decomposition, done, deg1_candidates, G, L, master, identity.chart,
            alg, rng, filing_run, amb,
        )

        for orbit in values(orbit_of)
            # An earlier orbit or the degree-1 pass may already have certified these points.
            live_orbit = [k for k in orbit if !done[k]]
            isempty(live_orbit) && continue

            t_cached = cached_trace_residual(pt, live_orbit)
            if isfinite(t_cached)
                if t_cached < alg.trace_tol
                    # Single-point orbits with valid cached traces were already checked above.
                    length(live_orbit) == 1 && continue
                    status = certify_orbit_pieces!(
                        decomposition, done, live_orbit, G, L, master, identity.chart,
                        slice_traces_view(pt, live_orbit), alg, rng, filing_run, amb;
                        cached = true,
                    )
                    status == -1 && (inconclusive += 1)
                    status == 0 && (unproven += 1)
                    continue
                end
                # If other unresolved points remain, another monodromy step can still merge
                # them into this orbit; if this orbit already holds every unresolved point,
                # fall through to `breakup_run` to discover missing points.
                length(live_orbit) < count(!, done) && continue
            end

            # Fallback when a point in the orbit has no cached trace.
            P_orbit = master[live_orbit]
            n_before = length(master)
            res_orbit = breakup_run(G, P_orbit, L, alg, rng, run, amb)
            absorb_monodromy_result!(identity, res_orbit, atol, rtol)
            running_degree += length(master) - n_before
            root = identity_root!(identity, first(live_orbit))
            grown_orbit = [
                k for k in eachindex(master)
                    if !done[k] && identity_root!(identity, k) == root
            ]

            if amb == n && !(trace_gate(res_orbit) < alg.trace_tol)
                (statistics(res_orbit).trace_collected || discovered_new_points(res_orbit)) ||
                    (inconclusive += 1)
                continue
            elseif amb < n && discovered_new_points(res_orbit)
                continue
            end

            P_grown = master[grown_orbit]
            T = slice_traces(
                G, L, P_grown, identity.chart, rng, filing_run;
                alg.tracker_options, trace_vars = amb,
            )
            if isempty(T.traces)
                inconclusive += 1
                continue
            end
            status = certify_orbit_pieces!(
                decomposition, done, grown_orbit, G, L, master, identity.chart,
                T, alg, rng, filing_run, amb,
            )
            status == -1 && (inconclusive += 1)
            status == 0 && (unproven += 1)
        end

        if any(!, done)
            certify_orbit_unions!(
                decomposition, done, orbit_of, G, L, master, identity.chart,
                pt, alg, rng, filing_run, amb,
            )
        end

        if sum(degree, decomposition; init = 0) == running_degree
            break
        end
        # Refresh the cached pencil only when an iteration neither certifies any component
        # nor merges any orbits, so a path swap on one pencil direction cannot stall
        # subsequent iterations while normal orbit merging keeps its cached traces.
        cur_orbits = length(orbit_of)
        if length(decomposition) == certified_before && cur_orbits >= prev_orbits && !isempty(master)
            pt = PointTraces(L, master, identity.chart, rng, amb)
        end
        prev_orbits = cur_orbits
    end

    unresolved = Dict{Int, Vector{Int}}()
    for k in eachindex(master)
        done[k] && continue
        push!(get!(unresolved, identity_root!(identity, k), Int[]), k)
    end
    unresolved_degree = sum(length, values(unresolved); init = 0)
    for orbit in values(unresolved)
        push!(
            decomposition,
            WitnessSet(
                G, L, copy(master[orbit]);
                ambient_vars = amb, irreducibility = Irreducibility.UNKNOWN,
            ),
        )
    end

    if warning && unresolved_degree > 0
        detail = inconclusive > 0 ?
            "; $inconclusive orbit trace test(s) were inconclusive because paths failed to track" :
            ""
        unproven > 0 && (
            detail *= "; $unproven orbit(s) passed their trace test but did not split into " *
                "components their traces prove"
        )
        @warn "IrreducibleDecomposition stopped after $max_iters iteration(s) with " *
            "$unresolved_degree of $running_degree witness point(s) still unresolved$detail. " *
            "They are returned with irreducibility UNKNOWN."
    end

    # Every point filed lies on a component that passed its own test, so the input's
    # test is needed only for points left unresolved.
    found = length(master) - ninput
    code, bound = if found > 0
        warning && @warn "The witness set of codimension $(dim(L)) lacked $found " *
            "witness point(s), which the splitting found: components may be missing."
        DecompositionCode.INCOMPLETE, alg.incomplete_tol
    elseif unresolved_degree == 0
        DecompositionCode.COMPLETE, alg.incomplete_tol
    else
        opts, test_run = trace_test_settings(;
            alg.trace_tol, alg.incomplete_tol, alg.tracker_options,
            executor = executor(run), seed = rand(rng, UInt32), show_progress = false,
        )
        t = trace_test_on_slice(G, L, master[1:ninput], identity.chart, rng, opts, test_run; trace_vars = amb)
        incomplete = return_code(t) == TraceTestCode.INCOMPLETE
        warning && incomplete && @warn "The witness set of codimension $(dim(L)) " *
            "fails its trace test (residual $(trace_residual(t))): components may be missing."
        (incomplete ? DecompositionCode.INCOMPLETE : DecompositionCode.INCONCLUSIVE),
            incomplete_tol(t)
    end
    return decomposition, code, bound, rejected
end

"""
    DecompositionCode.COMPLETE
    DecompositionCode.INCONCLUSIVE
    DecompositionCode.INCOMPLETE

The verdict of [`IrreducibleDecomposition`](@ref) on the witness sets of one dimension,
read with [`return_code`](@ref) and taken from the end of the splitting:
* `COMPLETE`: every witness point lies on a component found, and this witness set and
  those of higher dimension are `WitnessSetCode.SUCCESS` without
  [`inconclusive_points`](@ref), so no component is missing points. A witness set
  without points is complete when it is `SUCCESS`, and points of dimension 0 are their
  own components.
* `INCOMPLETE`: the splitting found witness points the set lacked, or the set fails its
  trace test above `incomplete_tol(N)`, so components miss points.
* `INCONCLUSIVE` otherwise: the set or one of higher dimension lost paths, stopped its
  fill-up, left points undecided or had input points rejected as starts, or points
  stayed unresolved and the set's trace test did not decide.
The components found are returned in every case.
"""
@enumx DecompositionCode::Int8 begin
    COMPLETE
    INCONCLUSIVE
    INCOMPLETE
end

"""
    NumericalIrreducibleDecomposition

Stores the irreducible components of `V(F)` as witness sets, with the witness
supersets they were split from. Construct with [`IrreducibleDecomposition`](@ref).
Every reader returns a flat vector ordered by decreasing dimension and selects
dimensions with `dims`, by default [`decomposed_dims`](@ref)`(N)`.
"""
struct NumericalIrreducibleDecomposition
    # Ordered by decreasing dimension, both of them.
    supersets::Vector{WitnessSet}
    parts::Vector{WitnessSet}
    codes::Dict{Int, DecompositionCode.T}
    trace_tol::Float64
    incomplete_tol::Float64
    inconclusive_queries::Int
    lost_paths::Int
    stopped_fillups::Int
    seed::UInt32
end

"""
    decomposed_dims(N::NumericalIrreducibleDecomposition) -> Vector{Int}

The dimensions of the witness supersets `N` was split from, decreasing: those
[`witness_set`](@ref)`(N, d)` accepts, including a dimension without points.
"""
decomposed_dims(N::NumericalIrreducibleDecomposition)::Vector{Int} =
    stable_sort!(collect(Int, keys(N.codes)), isgreater_than)

"""
    irreducible_components(N::NumericalIrreducibleDecomposition; dims) -> Vector{<:WitnessSet}

One witness set per component of `N` in the dimensions `dims` that the trace tests
proved irreducible ([`Irreducibility`](@ref)`.IRREDUCIBLE`), by decreasing dimension.
"""
irreducible_components(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = decomposed_dims(N),
) = filter(W -> dim(W) in dims && W.irreducibility == Irreducibility.IRREDUCIBLE, N.parts)

"""
    unresolved_witness_sets(N::NumericalIrreducibleDecomposition; dims) -> Vector{<:WitnessSet}

The sets of witness points in the dimensions `dims` that the splitting could not
group into components within `max_iters` ([`Irreducibility`](@ref)`.UNKNOWN`), by
decreasing dimension.
"""
unresolved_witness_sets(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = decomposed_dims(N),
) = filter(W -> dim(W) in dims && W.irreducibility == Irreducibility.UNKNOWN, N.parts)

"""
    inconclusive_points(N::NumericalIrreducibleDecomposition; dims) -> Vector{Vector{ComplexF64}}

The points of the witness supersets in the dimensions `dims` whose membership
stayed `INCONCLUSIVE`, by decreasing dimension. They are not witness points and
count towards no degree or component.
"""
inconclusive_points(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = decomposed_dims(N),
)::Vector{Vector{ComplexF64}} =
    Vector{ComplexF64}[copy(p) for W in N.supersets if dim(W) in dims for p in W.inconclusive]

"""
    witness_set(N::NumericalIrreducibleDecomposition, d::Integer) -> WitnessSet

The witness set of dimension `d` of `N`: the union of its components and unresolved
sets, with the [`inconclusive_points`](@ref) of dimension `d`.
Its [`irreducibility`](@ref) is `IRREDUCIBLE` when it is one component and
`UNKNOWN` otherwise, its [`return_code`](@ref) the worst of the supersets of
dimension `d`, and its [`statistics`](@ref) their counts. A `d` not in
[`decomposed_dims`](@ref)`(N)` is an `ArgumentError`.
"""
function witness_set(N::NumericalIrreducibleDecomposition, d::Integer)::WitnessSet
    haskey(N.codes, d) || throw(
        ArgumentError(
            "dimension $d was not decomposed; the decomposed dimensions are " *
                "$(decomposed_dims(N)).",
        ),
    )
    S = filter(W -> dim(W) == d, N.supersets)
    L = subspace(first(S))
    all(W -> subspace(W) == L, S) || throw(
        ArgumentError(
            "dimension $d was decomposed from witness sets on different subspaces, " *
                "whose points do not form one witness set.",
        ),
    )
    parts = filter(W -> dim(W) == d, N.parts)
    one_component = length(parts) == 1 &&
        parts[1].irreducibility == Irreducibility.IRREDUCIBLE
    inc_queries = sum(W -> W.inconclusive_queries, S)
    lost = sum(W -> W.lost_paths, S)
    stopped = any(W -> W.monodromy_stopped, S) ||
        (lost == 0 && inc_queries == 0 && N.codes[d] != DecompositionCode.COMPLETE)
    pts = Vector{ComplexF64}[]
    for V in parts, p in V.R
        push!(pts, copy(p))
    end
    W = WitnessSet(
        system(first(S)), L, pts;
        ambient_vars = first(S).ambient_vars,
        geometry = first(S).geometry,
        irreducibility = one_component ? Irreducibility.IRREDUCIBLE : Irreducibility.UNKNOWN,
        inconclusive = inconclusive_points(N; dims = [Int(d)]),
        inconclusive_queries = inc_queries,
        lost_paths = lost,
        monodromy_stopped = stopped,
    )
    return as_run_output(W, N.seed)
end

"""
    statistics(N::NumericalIrreducibleDecomposition) -> NamedTuple

The counts of the witness supersets `N` was split from, and the seed of the run:
* `lost_paths`, `inconclusive_queries`: their sums over the supersets, see
  `statistics(W)` of a [`WitnessSet`](@ref), where `lost_paths` also counts the
  rejected or duplicate input points: those the splitting did not take as starts,
  because Newton's method did not converge there or the point repeats another; a
  positive count means a component may be missing points, or missing altogether;
* `stopped_fillups`: the supersets whose [`Monodromy`](@ref) fill-up stopped short
  of `MonodromyCode.SUCCESS`, so that a component may be missing points;
* `seed`: the seed of the run, which every witness set of `N` reports too.
"""
statistics(
    N::NumericalIrreducibleDecomposition,
)::@NamedTuple{lost_paths::Int, inconclusive_queries::Int, stopped_fillups::Int, seed::UInt32} = (;
    lost_paths = N.lost_paths, inconclusive_queries = N.inconclusive_queries,
    stopped_fillups = N.stopped_fillups, seed = N.seed,
)

"""
    return_code(N::NumericalIrreducibleDecomposition; dims) -> DecompositionCode.T

The worst [`DecompositionCode`](@ref) of the dimensions `dims`, by default every
dimension of a witness set the decomposition was given, also one without points:
`INCOMPLETE` over `INCONCLUSIVE` over `COMPLETE`. A dimension it was not given does
not count.
"""
function return_code(
        N::NumericalIrreducibleDecomposition;
        dims::Vector{Int} = decomposed_dims(N),
    )::DecompositionCode.T
    code = DecompositionCode.COMPLETE
    for k in dims
        haskey(N.codes, k) && (code = max(code, N.codes[k]))
    end
    return code
end

"""
    trace_tol(N::NumericalIrreducibleDecomposition) -> Float64

The `trace_tol` of the [`IrreducibleDecomposition`](@ref) that computed `N`.
"""
trace_tol(N::NumericalIrreducibleDecomposition)::Float64 = N.trace_tol

"""
    incomplete_tol(N::NumericalIrreducibleDecomposition) -> Float64

The largest threshold above which a trace test of `N` proved a witness set incomplete:
the `incomplete_tol` of the [`IrreducibleDecomposition`](@ref), or the error bound of a
witness set's points where that was larger, `Inf` where that bound was not finite.
"""
incomplete_tol(N::NumericalIrreducibleDecomposition)::Float64 = N.incomplete_tol

function Base.show(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)
    U = unresolved_witness_sets(N)
    s = length(D) == 1 ? "component" : "components"
    header = "Numerical irreducible decomposition with $(length(D)) proven $s"
    println(io, header)
    println(io, "="^length(header))
    isempty(U) || println(
        io, "• $(length(U)) unresolved witness set(s), total degree $(sum(degree, U)).",
    )
    I = inconclusive_points(N)
    isempty(I) || println(io, "• $(length(I)) inconclusive point(s), not witness points.")
    s = statistics(N)
    q = s.inconclusive_queries
    q > 0 && println(io, "• $q inconclusive hypersurface membership quer$(q == 1 ? "y" : "ies"): components may be missing points.")
    l = s.lost_paths
    l > 0 && println(io, "• $l lost path(s): components may be missing points.")
    for d in decomposed_dims(N)
        N.codes[d] == DecompositionCode.COMPLETE ||
            println(io, "• dimension $d: $(N.codes[d]), components may be missing points.")
    end
    isempty(D) && return
    for d in unique(dim.(D))
        println(io, "• $(count(W -> dim(W) == d, D)) proven component(s) of dimension $d.")
    end
    println(io, "\n degree table of proven components:")
    degree_table(io, N)
    return
end

function degree_table(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)

    rows = Vector{Tuple{String, String}}()
    for k in unique(dim.(D))
        comps = stable_sort!(Int[degree(W) for W in D if dim(W) == k], isgreater_than)
        deg_str = if length(comps) == 1
            string(first(comps))
        elseif length(comps) <= 10
            string("(", join(comps, ", "), ")")
        else
            string("(", join(comps[1:10], ", "), ", ...)")
        end
        push!(rows, (string(k), deg_str))
    end

    h1, h2 = "dimension", "degrees of components"
    w1 = maximum(length, [h1; [r[1] for r in rows]])
    w2 = maximum(length, [h2; [r[2] for r in rows]])

    center(s, w) = begin
        pad = w - length(s)
        l = pad ÷ 2
        string(" "^l, s, " "^(pad - l))
    end
    top = string("╭─", "─"^w1, "─┬─", "─"^w2, "─╮")
    mid = string("├─", "─"^w1, "─┼─", "─"^w2, "─┤")
    bot = string("╰─", "─"^w1, "─┴─", "─"^w2, "─╯")

    println(io, top)
    println(io, "│ ", center(h1, w1), " │ ", center(h2, w2), " │")
    println(io, mid)
    for (a, b) in rows
        println(io, "│ ", center(a, w1), " │ ", center(b, w2), " │")
    end
    print(io, bot)
    return
end

"""
    solve(W::WitnessSet, alg::IrreducibleDecomposition = IrreducibleDecomposition(); run...)
    solve(Ws::Vector{<:WitnessSet}, alg::IrreducibleDecomposition; run...)

Decompose a witness set, or the witness supersets [`Regeneration`](@ref) returns,
into irreducible components, returned as a
[`NumericalIrreducibleDecomposition`](@ref) as `solve(F, IrreducibleDecomposition())` does.
See [`IrreducibleDecomposition`](@ref) for the options.
"""
function solve(
        Ws::AbstractVector{<:WitnessSet}, alg::IrreducibleDecomposition, run::RunSettings,
    )::NumericalIrreducibleDecomposition
    return decompose(collect(WitnessSet, Ws), alg, run, seed(run))
end

solve(Ws::AbstractVector{<:WitnessSet}, run::RunSettings) =
    solve(Ws, IrreducibleDecomposition(), run)

solve(
    W::WitnessSet, alg::IrreducibleDecomposition,
    run::RunSettings,
) = solve([W], alg, run)

solve(W::WitnessSet, run::RunSettings) = solve([W], IrreducibleDecomposition(), run)

"""
    solve(F, alg::IrreducibleDecomposition; run...)

Compute the numerical irreducible decomposition of `V(F)`, returned as a
[`NumericalIrreducibleDecomposition`](@ref): run the [`Regeneration`](@ref) stage
to obtain witness supersets, then split each into irreducible components.

`F` may be a [`System`](@ref), a [`CompositionSystem`](@ref) or a
[`FixedParameterSystem`](@ref). See
[`IrreducibleDecomposition`](@ref) for the options. Both stages draw from the run's `seed`, so
the same `seed` gives the same decomposition regardless of the state of the global
random number generator.
"""
function solve(
        F::System,
        alg::IrreducibleDecomposition,
        run::RunSettings,
    )::NumericalIrreducibleDecomposition
    rng = Random.MersenneTwister(seed(run))
    regeneration = Regeneration(;
        alg.tracker_options, alg.monodromy_options, alg.atol, alg.rtol,
    )
    Ws = solve(F, regeneration, RunSettings(run; seed = rand(rng, UInt32)))
    return decompose(Ws, alg, RunSettings(run; seed = rand(rng, UInt32)), seed(run))
end
