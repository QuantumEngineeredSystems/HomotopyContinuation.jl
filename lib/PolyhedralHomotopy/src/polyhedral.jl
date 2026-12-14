"""
    Polyhedral(; only_torus, early_stop_callback, excess_residual_tol, options...)

Algorithm that constructs a polyhedral (BKK-optimal) start system using mixed subdivisions.
The number of paths tracked equals the mixed volume, which is at most the Bezout bound.

## Options

* `only_torus = false`: compute only the solutions with all coordinates non-zero.
  That start system tracks [`mixed_volume`](@ref) paths, fewer than the default,
  which pads every support with the zero exponent vector so that the solutions on
  the coordinate hyperplanes are found as well.
* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `excess_residual_tol = 0.0`: see [`excess_residual_tol`](@ref). Non-negative.
* `options...`: the keywords `tracker_options` and `endgame_options`.

# Examples
```julia
@polyvar x y
F = System([x^2 + y - 1, x*y - 2])
result = solve(F, Polyhedral())

# Only the solutions in the torus
result = solve(F, Polyhedral(; only_torus = true))

# Tune tracker options
result = solve(F, Polyhedral(; tracker_options = TrackerOptions(; max_steps = 500)))
```
"""
struct Polyhedral <: AbstractPathsAlgorithm
    common::CommonOptions
    early_stop::EarlyStop
    only_torus::Bool
    excess_residual_tol::Float64
end

Polyhedral(;
    only_torus::Bool = false,
    early_stop_callback::F = never_stop,
    excess_residual_tol::Real = 0.0,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
) where {F} = Polyhedral(
    CommonOptions(tracker_options, endgame_options),
    to_early_stop(early_stop_callback),
    only_torus,
    checked_excess_residual_tol(excess_residual_tol),
)

early_stop_callback(alg::Polyhedral)::EarlyStop = alg.early_stop

excess_residual_tol(alg::Polyhedral)::Float64 = alg.excess_residual_tol

# `update_weights!` mutates the `ToricHomotopy` the tracker captured.
struct PolyhedralWorkerState
    toric_homotopy::ToricHomotopy
    toric_tracker::Tracker
    coeff_tracker::EndgameTracker
    x_buffer::Vector{ComplexF64}
end

struct PolyhedralRoute <: PathRoute
    support_system::EvaluatorKernels
    support::Vector{Matrix{Int32}}
    lifting::Vector{Vector{Int32}}
    start_coeffs::Vector{Vector{ComplexF64}}
    target_coeffs::Vector{Vector{ComplexF64}}
end

worker_pool(::PolyhedralRoute)::WorkerPool{PolyhedralWorkerState} =
    WorkerPool{PolyhedralWorkerState}()

# The constructors copy the shared coefficient vectors.
function path_worker(plan::TrackingPlan{PolyhedralRoute})::PolyhedralWorkerState
    r = plan.route
    toric_eval = SystemEvaluator(r.support_system)
    toric_H = ToricHomotopy(toric_eval, r.start_coeffs)
    toric_tracker = Tracker(
        HomotopyEvaluator(toric_H); options = plan.tracker_options,
    )
    coeff_H = CoefficientHomotopy(
        SystemEvaluator(r.support_system),
        reduce(vcat, r.start_coeffs) => reduce(vcat, r.target_coeffs),
    )
    coeff_tracker = endgame_tracker(coeff_H, plan.tracker_options, plan.endgame_options)
    n = size(toric_eval)[2]
    return PolyhedralWorkerState(
        toric_H, toric_tracker, coeff_tracker, Vector{ComplexF64}(undef, n),
    )
end

struct PolyhedralStart
    cell::MixedSubdivisions.MixedCell
    x::Vector{ComplexF64}
end

function (plan::TrackingPlan{PolyhedralRoute, PolyhedralStart})(
        ws::PolyhedralWorkerState, i::Int,
    )::PathResult
    s = plan.starts[i]
    r = plan.route
    return with_projective_groups(
        track_polyhedral_path!(ws, r.support, r.lifting, s.cell, s.x, i),
        plan.projective_groups,
    )
end

start_points(starts::Vector{PolyhedralStart})::Vector{Vector{ComplexF64}} =
    [copy(s.x) for s in starts]

# Exponent columns are sorted so the squared-up support is deterministic.
function randomize_support(
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        A::FSMat{ComplexF64},
        perm::Vector{Int},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
    n, k = size(A)
    new_support = Vector{Matrix{Int32}}(undef, n)
    new_coeffs = Vector{Vector{ComplexF64}}(undef, n)
    for i in 1:n
        acc = Dict{Vector{Int32}, ComplexF64}()
        S_i = support[perm[i]]
        c_i = coeffs[perm[i]]
        for t in axes(S_i, 2)
            col = S_i[:, t]
            acc[col] = get(acc, col, zero(ComplexF64)) + c_i[t]
        end
        for j in 1:k
            S_j = support[perm[n + j]]
            c_j = coeffs[perm[n + j]]
            a = A[i, j]
            for t in axes(S_j, 2)
                col = S_j[:, t]
                acc[col] = get(acc, col, zero(ComplexF64)) + a * c_j[t]
            end
        end
        exponents = stable_sort!(collect(keys(acc)), isless)
        new_support[i] = reduce(hcat, exponents)
        new_coeffs[i] = ComplexF64[acc[e] for e in exponents]
    end
    return new_support, new_coeffs
end

const PolyhedralSourceData =
    Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}, ExcessCheckers}

function polyhedral_source_data(
        rng::Random.MersenneTwister, F::System, excess_residual_tol::Float64,
    )::PolyhedralSourceData
    source_support, source_coeffs = support_coefficients(F)
    is_overdetermined(F) || return source_support, source_coeffs, ExcessCheckers()
    A, perm, checker = square_up(rng, F, excess_residual_tol)
    randomized_support, randomized_coeffs =
        randomize_support(source_support, source_coeffs, A, perm)
    return randomized_support, randomized_coeffs, ExcessCheckers([checker])
end

# Mirrors `MixedSubdivisions.MixedCellIterator` (1.3) minus `normalize_supports`, which
# costs ~1.5 s of cold compilation; keep in sync until a public entry point exists.
function canonical_mixed_cell_iterator(
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
    )
    n = length(support)
    start_traverser = MixedSubdivisions.RegenerationTraverser(support)

    indices = fill((1, 2), n)
    indexing = MixedSubdivisions.CayleyIndexing(Int[size(A, 2) for A in support])
    cayley = MixedSubdivisions.cayley(support)
    target_cell = MixedSubdivisions.MixedCellTable(
        indices, cayley, indexing; fill_circuit_table = false,
    )

    n_lifts = sum(length, lifting)
    target_lifting = Vector{Int32}(undef, n_lifts)
    offset = 0
    for lift in lifting
        copyto!(target_lifting, offset + 1, lift, 1, length(lift))
        offset += length(lift)
    end
    target_traverser = MixedSubdivisions.MixedCellTableTraverser(
        target_cell,
        cayley,
        -target_lifting,
        MixedSubdivisions.LexicographicOrdering(),
    )

    return MixedSubdivisions.MixedCellIterator(
        start_traverser,
        target_traverser,
        # The traversers are fresh, so nothing is rebuilt from keywords.
        false,
        (;),
        support,
        lifting,
        MixedSubdivisions.MixedCell(n),
        zeros(n, n),
        zeros(n),
    )
end

function emit_mixed_cells!(
        local_cells::Vector{MixedSubdivisions.MixedCell},
        iter::MixedSubdivisions.MixedCellIterator{MixedSubdivisions.RegenerationTraverser},
        T::MixedSubdivisions.RegenerationTraverser,
        not_fine::Threads.Atomic{Bool},
    )::Nothing
    target = iter.target_traverser
    MixedSubdivisions.carry_over!(target, T)
    while !not_fine[] && !MixedSubdivisions.next_cell!(target)
        cell = MixedSubdivisions.fill_cell!(iter, MixedSubdivisions.mixed_cell(target))
        if !MixedSubdivisions.is_fine(cell)
            not_fine[] = true
            return nothing
        end
        push!(local_cells, copy(cell))
    end
    return nothing
end

function process_mixed_subtree!(
        local_cells::Vector{MixedSubdivisions.MixedCell},
        iter::MixedSubdivisions.MixedCellIterator{MixedSubdivisions.RegenerationTraverser},
        @nospecialize(cell::MixedSubdivisions.MixedCellTable),
        stage::Int,
        work::MixedSubdivisions.SharedWork,
        not_fine::Threads.Atomic{Bool},
    )::Nothing
    T = iter.start_traverser
    if cell isa MixedSubdivisions.MixedCellTable{Int32, Int64}
        MixedSubdivisions.start_subtree!(T, cell, stage)
    elseif cell isa MixedSubdivisions.MixedCellTable{Int64, Int128}
        MixedSubdivisions.start_subtree!(T, cell, stage)
    else
        error("unexpected MixedCellTable element type")
    end
    while !work.failed[] && !not_fine[] && !MixedSubdivisions.next_cell!(T, stage + 1, work)
        emit_mixed_cells!(local_cells, iter, T, not_fine)
    end
    Threads.atomic_sub!(work.active, 1)
    return nothing
end

function steal_mixed_cells!(
        local_cells::Vector{MixedSubdivisions.MixedCell},
        iter::MixedSubdivisions.MixedCellIterator{MixedSubdivisions.RegenerationTraverser},
        work::MixedSubdivisions.SharedWork,
        not_fine::Threads.Atomic{Bool},
    )::Nothing
    try
        Threads.atomic_add!(work.idle, 1)
        spins = 0
        while !work.failed[] && !not_fine[]
            item = MixedSubdivisions.take_work!(work)
            if item === nothing
                work.active[] == 0 && break
                spins += 1
                spins < 100 ? yield() : Libc.systemsleep(2.0e-5)
                continue
            end
            spins = 0
            Threads.atomic_sub!(work.idle, 1)
            cell, stage = item
            process_mixed_subtree!(local_cells, iter, cell, stage, work, not_fine)
            Threads.atomic_add!(work.idle, 1)
        end
    catch
        work.failed[] = true
        rethrow()
    end
    return nothing
end

function helper_mixed_cells!(
        local_cells::Vector{MixedSubdivisions.MixedCell},
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        work::MixedSubdivisions.SharedWork,
        not_fine::Threads.Atomic{Bool},
    )::Nothing
    # Small problems finish before helpers pay the traverser setup cost.
    deadline = time() + 5.0e-4
    while time() < deadline
        (work.active[] == 0 || work.failed[] || not_fine[]) && return nothing
        Libc.systemsleep(2.0e-5)
    end
    try
        Threads.atomic_add!(work.idle, 1)
        spins = 0
        while !work.failed[] && !not_fine[]
            item = MixedSubdivisions.take_work!(work)
            if item === nothing
                work.active[] == 0 && return nothing
                spins += 1
                spins < 100 ? yield() : Libc.systemsleep(2.0e-5)
                continue
            end
            Threads.atomic_sub!(work.idle, 1)
            iter = canonical_mixed_cell_iterator(support, lifting)
            cell, stage = item
            process_mixed_subtree!(local_cells, iter, cell, stage, work, not_fine)
            steal_mixed_cells!(local_cells, iter, work, not_fine)
            return nothing
        end
    catch
        work.failed[] = true
        rethrow()
    end
    return nothing
end

function parallel_mixed_cells_canonical(
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        ntasks::Int,
    )::Tuple{Vector{MixedSubdivisions.MixedCell}, Bool}
    work = MixedSubdivisions.SharedWork()
    work.active[] = 1
    not_fine = Threads.Atomic{Bool}(false)
    task_cells = Vector{Vector{MixedSubdivisions.MixedCell}}(undef, ntasks)
    for i in 1:ntasks
        task_cells[i] = MixedSubdivisions.MixedCell[]
    end
    helpers = Task[
        Threads.@spawn(helper_mixed_cells!(task_cells[t], support, lifting, work, not_fine))
            for t in 2:ntasks
    ]
    try
        iter = canonical_mixed_cell_iterator(support, lifting)
        T = iter.start_traverser
        local_cells = task_cells[1]
        while !work.failed[] && !not_fine[] && !MixedSubdivisions.next_cell!(T, 1, work)
            emit_mixed_cells!(local_cells, iter, T, not_fine)
        end
        Threads.atomic_sub!(work.active, 1)
        steal_mixed_cells!(local_cells, iter, work, not_fine)
    catch
        work.failed[] = true
        wait_all(Returns(nothing), helpers)
        rethrow()
    end
    wait_all(() -> (work.failed[] = true), helpers)
    for t in helpers
        istaskfailed(t) && throw(TaskFailedException(t))
    end
    not_fine[] && return MixedSubdivisions.MixedCell[], false
    total = sum(length, task_cells; init = 0)
    cells = Vector{MixedSubdivisions.MixedCell}(undef, total)
    offset = 0
    for bucket in task_cells
        n_bucket = length(bucket)
        copyto!(cells, offset + 1, bucket, 1, n_bucket)
        offset += n_bucket
    end
    return cells, true
end

function fine_mixed_cells_canonical(
        support::Vector{Matrix{Int32}},
        lifting_sampler,
        max_tries::Int,
        ntasks::Int = 1,
    )::Tuple{Vector{MixedSubdivisions.MixedCell}, Vector{Vector{Int32}}}
    lifting = Vector{Int32}[Int32[] for _ in support]
    for attempt in 1:max_tries
        for i in eachindex(support)
            lifting[i] = lifting_sampler(size(support[i], 2), attempt)::Vector{Int32}
        end

        cells = MixedSubdivisions.MixedCell[]
        all_valid = true
        try
            if ntasks > 1
                cells, all_valid = parallel_mixed_cells_canonical(support, lifting, ntasks)
            else
                # `true` starts on the fresh start traverser instead of rebuilding it.
                iter = canonical_mixed_cell_iterator(support, lifting)
                next = iterate(iter, true)
                while next !== nothing
                    cell, state = next
                    if !MixedSubdivisions.is_fine(cell)
                        all_valid = false
                        break
                    end
                    # `iterate` returns a fresh cell in the 1.3 series, which the compat bound pins.
                    push!(cells, cell)
                    next = iterate(iter, state)
                end
            end
        catch err
            is_lifting_failure(err) || rethrow()
            all_valid = false
        end
        if all_valid
            # Canonical order makes serial and threaded runs produce identical starts.
            sort!(cells; by = MixedSubdivisions.indices)
            return cells, lifting
        end
    end
    has_zero_mixed_volume(support, ntasks > 1) && return MixedSubdivisions.MixedCell[], lifting
    return fine_mixed_cells_failure()
end

# MixedSubdivisions throws on an unlucky lifting and on `Int64` overflow.
function is_lifting_failure(@nospecialize(err))::Bool
    while err isa TaskFailedException
        err = err.task.exception
    end
    return err isa InexactError || err isa OverflowError ||
        err isa LinearAlgebra.SingularException
end

# A one-column support has mixed volume 0, but MixedSubdivisions cannot process it.
function support_mixed_volume(support::Vector{Matrix{Int32}}, threads::Bool = false)::Int
    any(A -> size(A, 2) < 2, support) && return 0
    return Int(MixedSubdivisions.mixed_volume(support; threads))
end

# A numeric failure is not zero volume.
function has_zero_mixed_volume(support::Vector{Matrix{Int32}}, threads::Bool = false)::Bool
    try
        return iszero(support_mixed_volume(support, threads))
    catch err
        if is_lifting_failure(err)
            return false
        end
        rethrow()
    end
end

@noinline fine_mixed_cells_failure() =
    error("MixedSubdivisions could not compute fine mixed cells")

# Every preparation happens here, so `npaths` reads the support of the system a
# solve tracks. `f` receives the system and the chart it was put on, empty if none.
function with_polyhedral_system(
        f::F, S::System, alg::Polyhedral, seed::UInt32,
        chart::AffineChart = AffineChart(),
    ) where {F}
    check_parameter_free(S, "`Polyhedral`")
    check_polynomial(S, "`Polyhedral`")
    proj = projective_groups(S)
    if !isempty(proj)
        check_projective_determined(S, length(proj), "`Polyhedral`")
        L = full_subspace(nvariables(S))
        drawn = seeded_chart(S, L, seed)
        return with_polyhedral_system(f, rebuild_sliced(S, L, drawn), alg, seed, drawn)
    end
    check_square_or_overdetermined(S)
    return f(S, chart)
end

function polyhedral_support_kernels(
        F::System, only_torus::Bool, source_support::Vector{Matrix{Int32}},
    )::Tuple{Vector{Matrix{Int32}}, EvaluatorKernels}
    return cached_polyhedral_support(F, only_torus) do
        support = Matrix{Int32}[padded_support(A, only_torus) for A in source_support]
        (support, lower(SystemSpec(support), compile_mode(F)))
    end
end

function polyhedral_support(F::System, alg::Polyhedral, seed::UInt32)::Vector{Matrix{Int32}}
    if !is_overdetermined(F)
        cached = cached_polyhedral_support(F, alg.only_torus)
        isempty(cached) || return cached
        source_support, _ = support_coefficients(F)
        return Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
    end
    rng = Random.MersenneTwister(seed)
    source_support, _, _ = polyhedral_source_data(rng, F, alg.excess_residual_tol)
    return Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
end

padded_support(A::Matrix{Int32}, only_torus::Bool)::Matrix{Int32} =
    only_torus ? A .- minimum(A; dims = 2) :
    has_zero_column(A) ? A : hcat(A, zeros(Int32, size(A, 1)))

function solve_cache(
        F::CloneableSystem, alg::Polyhedral,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    return with_polyhedral_system(as_system(F), alg, seed(run)) do G, chart
        init_polyhedral(G, alg, run, projective_groups(F, chart))
    end
end

function init_polyhedral(
        F::System, alg::Polyhedral, run::RunSettings{E}, groups::Vector{Vector{Int}},
    )::SolveCache{E} where {E <: AbstractExecutor}
    run_seed = seed(run)
    n = nvariables(F)

    rng = Random.MersenneTwister(run_seed)

    source_support, source_coeffs, excess_checkers =
        polyhedral_source_data(rng, F, alg.excess_residual_tol)

    # Drawn before the padding so the RNG stream is deterministic.
    start_coeffs_orig = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    for i in eachindex(source_coeffs)
        c = source_coeffs[i]
        nrm = LinearAlgebra.norm(c, Inf)
        start_coeffs_orig[i] = ComplexF64[
            let r = rand(rng), φ = rand(rng)
                (0.9 + 0.2 * r) * complex(cospi(2φ), sinpi(2φ)) * nrm
            end
                for _ in 1:length(c)
        ]
    end

    overdet = is_overdetermined(F)
    support, support_kernels = if overdet
        s = Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
        (s, lower(SystemSpec(s), compile_mode(F)))
    else
        polyhedral_support_kernels(F, alg.only_torus, source_support)
    end

    target_coeffs = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    start_coeffs = Vector{Vector{ComplexF64}}(undef, length(source_coeffs))
    for (i, A) in enumerate(source_support)
        pad = size(support[i], 2) > size(A, 2)
        target_coeffs[i] = pad ?
            push!(copy(source_coeffs[i]), zero(ComplexF64)) : source_coeffs[i]
        start_coeffs[i] = pad ?
            vcat(start_coeffs_orig[i], randn(rng, ComplexF64)) : start_coeffs_orig[i]
    end

    default_lifting_sampler(nterms::Int, attempt::Int = 1) =
        rand(rng, Int32(-2^(10 + attempt)):Int32(2^(10 + attempt)), nterms)
    nt = min(local_ntasks(executor(run)), Threads.nthreads())
    mixed_cells, lifting = fine_mixed_cells_canonical(support, default_lifting_sampler, 10, nt)

    max_d_hat = isempty(mixed_cells) ? 1 : maximum(c.volume for c in mixed_cells)
    total_starts = sum(MixedSubdivisions.volume, mixed_cells; init = 0)
    BSS = BinomialSystemSolver(n; max_d_hat = max_d_hat)
    X = Matrix{ComplexF64}(undef, n, max_d_hat)

    all_starts = sizehint!(PolyhedralStart[], total_starts)
    for cell in mixed_cells
        d_hat = solve_binomial!(X, BSS, support, start_coeffs, cell)
        for j in 1:d_hat
            x = ComplexF64[X[i, j] for i in 1:n]
            push!(all_starts, PolyhedralStart(cell, x))
        end
    end

    route = PolyhedralRoute(
        support_kernels, support, lifting, start_coeffs, target_coeffs,
    )
    return SolveCache(run, TrackingPlan(route, all_starts, groups, alg.common, run, excess_checkers), alg)
end

function init_toric!(
        tracker::Tracker,
        x₀::AbstractVector{<:Number},
        t_start::ComplexF64,
        t_end::ComplexF64,
    )::TrackerCode.T
    # The start solutions are exact, so empirically tuned ω and μ replace `init_newton`.
    return init!(
        tracker, x₀, t_start, t_end, 20.0, 1.0e-12, false,
        min(tracker.options.max_initial_step_size, 0.2),
    )
end

# `t^w` is numerically poor for large `w` and `t` near 1, so `max_weight >= 10`
# splits the path in two stages.
function track_toric_phase!(
        tracker::Tracker,
        H::ToricHomotopy,
        x₀::AbstractVector{ComplexF64},
        min_weight::Float64,
        max_weight::Float64,
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        cell::MixedSubdivisions.MixedCell,
    )::TrackerCode.T

    if max_weight < 10.0
        code = init_toric!(tracker, x₀, complex(0.0), complex(1.0))
        if code != TrackerCode.TRACKING
            return code
        end
        while tracker.state.code == TrackerCode.TRACKING
            step!(tracker, true)
        end
        return tracker.state.code
    end

    t₀ = clamp(0.1^(10.0 / max_weight), 0.9, 1.0 - 1.0e-6)
    code = init_toric!(tracker, x₀, complex(0.0), complex(t₀))
    if code != TrackerCode.TRACKING
        return code
    end
    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker, true)
    end
    if tracker.state.code != TrackerCode.SUCCESS
        return tracker.state.code
    end

    saved_ω = tracker.state.ω
    saved_μ = tracker.state.μ

    new_min_w, _ = update_weights!(
        H, support, lifting, cell.normal, cell.β, cell.indices, NaN, 10.0,
    )
    t_restart = t₀^(1.0 / new_min_w)

    # The trailing `true` keeps the step counters of the first stage.
    code = init!(
        tracker, tracker.state.x, complex(t_restart), complex(1.0), saved_ω, saved_μ,
        false, Inf, true,
    )

    if code != TrackerCode.TRACKING
        return code
    end
    while tracker.state.code == TrackerCode.TRACKING
        step!(tracker, true)
    end
    return tracker.state.code
end

function track_polyhedral_path!(
        toric_tracker::Tracker, coeff_tracker::EndgameTracker,
        toric_H::ToricHomotopy, support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}}, x_buffer::Vector{ComplexF64},
        cell::MixedSubdivisions.MixedCell, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    min_w, max_w = update_weights!(
        toric_H, support, lifting, cell.normal, cell.β, cell.indices, 1.0, NaN,
    )

    code = track_toric_phase!(
        toric_tracker, toric_H, x₀, min_w, max_w, support, lifting, cell,
    )

    if code != TrackerCode.SUCCESS
        return PathResult(
            toric_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
        )
    end

    toric_accepted = toric_tracker.state.accepted_steps
    toric_rejected = toric_tracker.state.rejected_steps

    copyto!(x_buffer, toric_tracker.state.x)

    init!(coeff_tracker, x_buffer, complex(1.0), complex(0.0), NaN, toric_tracker.state.μ)
    while coeff_tracker.state.code == EndgameCode.TRACKING
        step!(coeff_tracker)
    end

    return add_steps(
        PathResult(
            coeff_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
        ),
        toric_accepted, toric_rejected,
    )
end

track_polyhedral_path!(
    ws::PolyhedralWorkerState, support::Vector{Matrix{Int32}},
    lifting::Vector{Vector{Int32}}, cell::MixedSubdivisions.MixedCell,
    x₀::Vector{ComplexF64}, k::Int,
)::PathResult = track_polyhedral_path!(
    ws.toric_tracker, ws.coeff_tracker, ws.toric_homotopy, support, lifting,
    ws.x_buffer, cell, x₀, k,
)

# The mixed volume rather than a solve, whose start solutions would be discarded.
function npaths(
        F::CloneableSystem, alg::Polyhedral;
        seed::Integer = random_seed(),
    )::Int
    s = checked_seed(seed)
    return with_polyhedral_system(as_system(F), alg, s) do G, _
        support_mixed_volume(polyhedral_support(G, alg, s), Threads.nthreads() > 1)
    end
end

"""
    mixed_volume(F::System) -> Int

Mixed volume (BKK bound) of the Newton polytopes of `F`: the number of solutions
with all coordinates non-zero, counted with multiplicity, for a generic system
with `F`'s support. This is the number of paths
`solve(F, Polyhedral(; only_torus = true))` tracks.

An overdetermined `F` is squared up and a homogeneous one is put on an affine
chart first, as [`Polyhedral`](@ref) does.
"""
mixed_volume(F::System)::Int = npaths(F, Polyhedral(; only_torus = true))
