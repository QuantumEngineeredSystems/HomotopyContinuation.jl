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
* `excess_residual_tol = 0.0`: bound on `‖F(x)‖∞` (measured on the equations
  `evaluate` gives; divide by `equation_scales` to express it in normalized
  units) at which an endpoint of an overdetermined system solving only the
  squared-up system is still reported as a solution rather than an excess
  solution. Non-negative; `0.0` performs a strict check.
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
struct Polyhedral <: AbstractStartSystemAlgorithm
    common::CommonOptions
    early_stop::EarlyStop
    only_torus::Bool
    excess_residual_tol::Float64
end

Polyhedral(;
    only_torus::Bool = false,
    early_stop_callback::F = EarlyStop(),
    excess_residual_tol::Real = 0.0,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
) where {F} = Polyhedral(
    CommonOptions(tracker_options, endgame_options),
    EarlyStop(early_stop_callback),
    only_torus,
    checked_excess_residual_tol(excess_residual_tol),
)

algorithm_tracker_options(alg::Polyhedral)::TrackerOptions = alg.common.tracker_options
algorithm_endgame_options(alg::Polyhedral)::EndgameOptions = alg.common.endgame_options
early_stop_callback(alg::Polyhedral)::EarlyStop = alg.early_stop

# `update_weights!` mutates the `ToricHomotopy` the tracker captured.
mutable struct PolyhedralWorkerState
    const toric_homotopy::ToricHomotopy
    const toric_tracker::Tracker
    const coeff_tracker::EndgameTracker
    const x_buffer::Vector{ComplexF64}
    const x_start::Vector{ComplexF64}
    const stage1_nz_weights::Vector{Float64}
    last_cell_id::Int
    last_min_w::Float64
    last_max_w::Float64
    stage2_applied::Bool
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
    r = plan_route(plan)
    topts = tracker_options(plan)
    eopts = endgame_options(plan)
    toric_H = ToricHomotopy(Evaluator(r.support_system), r.start_coeffs)
    toric_tracker = Tracker(toric_H; options = topts)
    coeff_H = ParameterHomotopy(
        SystemEvaluator(r.support_system),
        reduce(vcat, r.start_coeffs) => reduce(vcat, r.target_coeffs);
        homogeneous_in_parameters = true,
    )
    coeff_tracker = EndgameTracker(
        coeff_H; options = eopts, tracker_options = topts,
    )
    n = size(toric_H)[2]
    nparams = length(toric_H.weights)
    return PolyhedralWorkerState(
        toric_H, toric_tracker, coeff_tracker,
        Vector{ComplexF64}(undef, n), Vector{ComplexF64}(undef, n),
        Vector{Float64}(undef, nparams),
        0, NaN, NaN, false,
    )
end

struct PolyhedralStart
    cell::MixedSubdivisions.MixedCell
    cell_id::Int
    points::Matrix{ComplexF64}
    col::Int
end

struct PolyhedralStarts <: AbstractVector{PolyhedralStart}
    cells::Vector{MixedSubdivisions.MixedCell}
    cell_index::Vector{Int32}
    points::Matrix{ComplexF64}
end

Base.size(s::PolyhedralStarts)::Tuple{Int} = (length(s.cell_index),)
Base.length(s::PolyhedralStarts)::Int = length(s.cell_index)
Base.IndexStyle(::Type{PolyhedralStarts}) = IndexLinear()

@inline function Base.getindex(s::PolyhedralStarts, i::Int)::PolyhedralStart
    @boundscheck checkbounds(s.cell_index, i)
    cell_id = Int(@inbounds s.cell_index[i])
    cell = @inbounds s.cells[cell_id]
    return PolyhedralStart(cell, cell_id, s.points, i)
end

function track_route!(
        r::PolyhedralRoute, ws::PolyhedralWorkerState, s::PolyhedralStart, i::Int,
    )::PathResult
    x₀ = ws.x_start
    pts = s.points
    col = s.col
    @inbounds for row in eachindex(x₀)
        x₀[row] = pts[row, col]
    end
    return track_polyhedral_path!(ws, r.support, r.lifting, s.cell, s.cell_id, x₀, i)
end

function start_points(starts::PolyhedralStarts)::Vector{Vector{ComplexF64}}
    n, m = size(starts.points)
    out = Vector{Vector{ComplexF64}}(undef, m)
    @inbounds for j in 1:m
        x = Vector{ComplexF64}(undef, n)
        for i in 1:n
            x[i] = starts.points[i, j]
        end
        out[j] = x
    end
    return out
end

function compare_cols(A::Matrix{Int32}, a::Int, B::Matrix{Int32}, b::Int)::Int
    @inbounds for r in axes(A, 1)
        va = A[r, a]
        vb = B[r, b]
        va < vb && return -1
        va > vb && return 1
    end
    return 0
end

function sorted_unique_support(
        S::Matrix{Int32}, c::Vector{ComplexF64},
    )::Tuple{Matrix{Int32}, Vector{ComplexF64}}
    nvars, m = size(S)
    m == 0 && return zeros(Int32, nvars, 0), ComplexF64[]
    already_strict = true
    @inbounds for t in 2:m
        if compare_cols(S, t - 1, S, t) >= 0
            already_strict = false
            break
        end
    end
    already_strict && return S, c
    cols = Vector{Int32}[S[:, t] for t in 1:m]
    order = sortperm(cols)
    out_S = Matrix{Int32}(undef, nvars, m)
    out_c = Vector{ComplexF64}(undef, m)
    cnt = 0
    @inbounds for idx in order
        if cnt > 0 && compare_cols(out_S, cnt, S, idx) == 0
            out_c[cnt] += c[idx]
        else
            cnt += 1
            for r in 1:nvars
                out_S[r, cnt] = S[r, idx]
            end
            out_c[cnt] = c[idx]
        end
    end
    return cnt == m ? (out_S, out_c) : (out_S[:, 1:cnt], resize!(out_c, cnt))
end

# Exponent columns are sorted so the squared-up support is deterministic.
function randomize_support(
        support::Vector{Matrix{Int32}},
        coeffs::Vector{Vector{ComplexF64}},
        A::FSMat{ComplexF64},
        perm::Vector{Int},
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
    n, k = size(A)
    nvars = size(support[1], 1)
    new_support = Vector{Matrix{Int32}}(undef, n)
    new_coeffs = Vector{Vector{ComplexF64}}(undef, n)

    # Merge excess supports once, then combine their coefficients via one BLAS-3 multiply.
    ex_dict = Dict{Vector{Int32}, Int}()
    for j in 1:k
        S_j = support[perm[n + j]]
        for t in axes(S_j, 2)
            col = S_j[:, t]
            if !haskey(ex_dict, col)
                ex_dict[col] = 0
            end
        end
    end
    n_ex = length(ex_dict)
    if n_ex == 0
        for i in 1:n
            S_i, c_i = sorted_unique_support(support[perm[i]], coeffs[perm[i]])
            new_support[i] = copy(S_i)
            new_coeffs[i] = copy(c_i)
        end
        return new_support, new_coeffs
    end

    ex_cols = stable_sort!(collect(keys(ex_dict)), isless)
    ex_mat = Matrix{Int32}(undef, nvars, n_ex)
    @inbounds for q in 1:n_ex
        col = ex_cols[q]
        ex_dict[col] = q
        for r in 1:nvars
            ex_mat[r, q] = col[r]
        end
    end

    C_ex = zeros(ComplexF64, k, n_ex)
    @inbounds for j in 1:k
        S_j = support[perm[n + j]]
        c_j = coeffs[perm[n + j]]
        for t in axes(S_j, 2)
            q = ex_dict[S_j[:, t]]
            C_ex[j, q] += c_j[t]
        end
    end
    AC = Matrix{ComplexF64}(A) * C_ex

    for i in 1:n
        S_i, c_i = sorted_unique_support(support[perm[i]], coeffs[perm[i]])
        n_i = size(S_i, 2)
        out_S = Matrix{Int32}(undef, nvars, n_i + n_ex)
        out_c = Vector{ComplexF64}(undef, n_i + n_ex)
        p = 1
        q = 1
        cnt = 0
        @inbounds while p <= n_ex && q <= n_i
            cmp = compare_cols(ex_mat, p, S_i, q)
            cnt += 1
            if cmp < 0
                for r in 1:nvars
                    out_S[r, cnt] = ex_mat[r, p]
                end
                out_c[cnt] = AC[i, p]
                p += 1
            elseif cmp > 0
                for r in 1:nvars
                    out_S[r, cnt] = S_i[r, q]
                end
                out_c[cnt] = c_i[q]
                q += 1
            else
                for r in 1:nvars
                    out_S[r, cnt] = ex_mat[r, p]
                end
                out_c[cnt] = c_i[q] + AC[i, p]
                p += 1
                q += 1
            end
        end
        @inbounds while p <= n_ex
            cnt += 1
            for r in 1:nvars
                out_S[r, cnt] = ex_mat[r, p]
            end
            out_c[cnt] = AC[i, p]
            p += 1
        end
        @inbounds while q <= n_i
            cnt += 1
            for r in 1:nvars
                out_S[r, cnt] = S_i[r, q]
            end
            out_c[cnt] = c_i[q]
            q += 1
        end
        new_support[i] = cnt == size(out_S, 2) ? out_S : out_S[:, 1:cnt]
        new_coeffs[i] = resize!(out_c, cnt)
    end
    return new_support, new_coeffs
end

const PolyhedralSourceData =
    Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}, ExcessCheckers}

function polyhedral_source_data(
        rng::Random.MersenneTwister, F::System, excess_residual_tol::Float64,
    )::PolyhedralSourceData
    source_support, source_coeffs = support_coefficients(F)
    size(F)[1] > size(F)[2] || return source_support, source_coeffs, ExcessCheckers()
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

function wait_all(cancel::F, tasks::Vector{Task})::Nothing where {F}
    interrupted = false
    for t in tasks
        while !istaskdone(t)
            try
                wait(t)
            catch e
                e isa InterruptException || break
                interrupted = true
                cancel()
            end
        end
    end
    interrupted && throw(InterruptException())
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

function has_zero_column(A::Matrix{Int32})::Bool
    @inbounds for j in 1:size(A, 2)
        all_zero = true
        for i in 1:size(A, 1)
            if !iszero(A[i, j])
                all_zero = false
                break
            end
        end
        all_zero && return true
    end
    return false
end

function polyhedral_support(F::System, alg::Polyhedral, seed::UInt32)::Vector{Matrix{Int32}}
    source_support = if size(F)[1] > size(F)[2]
        rng = Random.MersenneTwister(seed)
        first(polyhedral_source_data(rng, F, alg.excess_residual_tol))
    else
        first(support_coefficients(F))
    end
    return Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
end

padded_support(A::Matrix{Int32}, only_torus::Bool)::Matrix{Int32} =
    only_torus ? A .- minimum(A; dims = 2) :
    has_zero_column(A) ? A : hcat(A, zeros(Int32, size(A, 1)))

function solve_cache(
        F::CloneableSystem, alg::Polyhedral,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    G, groups = chart_polynomial_system(F, seed(run), "`Polyhedral`")
    return init_polyhedral(G, alg, run, groups)
end

function solve_binomial_range!(
        points::Matrix{ComplexF64},
        cell_index::Vector{Int32},
        mixed_cells::Vector{MixedSubdivisions.MixedCell},
        offsets::Vector{Int},
        support::Vector{Matrix{Int32}},
        start_coeffs::Vector{Vector{ComplexF64}},
        n::Int, lo::Int, hi::Int,
    )::Nothing
    BSS = BinomialSystemSolver(n)
    @inbounds for idx in lo:hi
        cell = mixed_cells[idx]
        base = offsets[idx]
        vol = Int(MixedSubdivisions.volume(cell))
        d_hat = solve_binomial!(
            view(points, :, (base + 1):(base + vol)), BSS, support, start_coeffs, cell,
        )
        cid = Int32(idx)
        for j in 1:d_hat
            cell_index[base + j] = cid
        end
    end
    return nothing
end

function solve_mixed_cells(
        mixed_cells::Vector{MixedSubdivisions.MixedCell},
        support::Vector{Matrix{Int32}},
        start_coeffs::Vector{Vector{ComplexF64}},
        n::Int, nt::Int,
    )::PolyhedralStarts
    ncells = length(mixed_cells)
    ncells == 0 && return PolyhedralStarts(mixed_cells, Int32[], Matrix{ComplexF64}(undef, n, 0))
    offsets = Vector{Int}(undef, ncells + 1)
    offsets[1] = 0
    @inbounds for idx in 1:ncells
        offsets[idx + 1] = offsets[idx] + Int(MixedSubdivisions.volume(mixed_cells[idx]))
    end
    total_starts = offsets[ncells + 1]
    points = Matrix{ComplexF64}(undef, n, total_starts)
    cell_index = Vector{Int32}(undef, total_starts)
    nworkers = min(nt, ncells)
    if nworkers <= 1
        solve_binomial_range!(
            points, cell_index, mixed_cells, offsets, support, start_coeffs, n, 1, ncells,
        )
        return PolyhedralStarts(mixed_cells, cell_index, points)
    end
    # Partition cells into roughly equal-volume contiguous ranges so heavy cells stay balanced.
    ranges = Tuple{Int, Int}[]
    lo = 1
    for t in 1:nworkers
        lo > ncells && break
        if t == nworkers
            push!(ranges, (lo, ncells))
            break
        end
        target = fld(t * total_starts, nworkers)
        hi = lo
        while hi < ncells && offsets[hi + 1] < target
            hi += 1
        end
        push!(ranges, (lo, hi))
        lo = hi + 1
    end
    tasks = Task[
        Threads.@spawn(
            solve_binomial_range!(
                points, cell_index, mixed_cells, offsets, support, start_coeffs, n, r[1], r[2],
            )
        ) for r in view(ranges, 2:length(ranges))
    ]
    try
        solve_binomial_range!(
            points, cell_index, mixed_cells, offsets, support, start_coeffs, n,
            ranges[1][1], ranges[1][2],
        )
    catch
        wait_all(Returns(nothing), tasks)
        rethrow()
    end
    wait_all(Returns(nothing), tasks)
    for t in tasks
        istaskfailed(t) && throw(TaskFailedException(t))
    end
    return PolyhedralStarts(mixed_cells, cell_index, points)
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

    support = Matrix{Int32}[padded_support(A, alg.only_torus) for A in source_support]
    support_kernels = lower(SystemSpec(support), compile_mode(F))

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
    nt = min(ntasks(executor(run)), Threads.nthreads())
    mixed_cells, lifting = fine_mixed_cells_canonical(support, default_lifting_sampler, 10, nt)

    all_starts = solve_mixed_cells(mixed_cells, support, start_coeffs, n, nt)

    route = PolyhedralRoute(
        support_kernels, support, lifting, start_coeffs, target_coeffs,
    )
    return SolveCache(run, TrackingPlan(route, all_starts, groups, alg.common, run, excess_checkers), alg)
end

# The start solutions are exact, so empirically tuned ω and μ replace `init_newton`.
const TORIC_INITIAL_SEED = TrackSeed(;
    ω = 20.0, μ = 1.0e-12, max_initial_step_size = 0.2,
)

# `t^w` is numerically poor for large `w` and `t` near 1, so `max_weight >= 10`
# splits the path in two stages.
function track_toric_phase!(
        ws::PolyhedralWorkerState,
        x₀::AbstractVector{ComplexF64},
        min_weight::Float64,
        max_weight::Float64,
    )::TrackerCode.T
    tracker = ws.toric_tracker
    H = ws.toric_homotopy

    if max_weight < 10.0
        return track!(tracker, x₀, 0.0 => 1.0, TORIC_INITIAL_SEED)
    end

    t₀ = clamp(0.1^(10.0 / max_weight), 0.9, 1.0 - 1.0e-6)
    code = track!(tracker, x₀, 0.0 => t₀, TORIC_INITIAL_SEED)
    code == TrackerCode.SUCCESS || return code

    stage_seed = track_seed(tracker; extended_precision = false, keep_steps = true)

    # Stage 2 rescales all nonzero weights by `10 / max_weight` in place (O(nnz)),
    # preserving sorted order without recomputing support dot products. Mark
    # `stage2_applied` before mutating `H` so an interrupt leaves cache state valid.
    scale2 = 10.0 / max_weight
    ws.stage2_applied = true
    rescale_weights!(H, scale2)
    new_min_w = min_weight * scale2
    t_restart = t₀^(1.0 / new_min_w)

    return track!(tracker, current_point(tracker), t_restart => 1.0, stage_seed)
end

function prepare_cell_weights!(
        ws::PolyhedralWorkerState,
        support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}},
        cell::MixedSubdivisions.MixedCell,
        cell_id::Int,
    )::Tuple{Float64, Float64}
    H = ws.toric_homotopy
    if cell_id > 0 && ws.last_cell_id == cell_id
        if ws.stage2_applied
            restore_weights!(H, ws.stage1_nz_weights)
            ws.stage2_applied = false
        end
        return ws.last_min_w, ws.last_max_w
    end
    ws.last_cell_id = 0
    ws.stage2_applied = false
    min_w, max_w = update_weights!(
        H, support, lifting, cell.normal, cell.β, cell.indices, 1.0, NaN,
    )
    if cell_id > 0 && max_w >= 10.0
        nnz = H.n_nonzero
        nzw = H.nz_weights
        snap = ws.stage1_nz_weights
        @inbounds for k in 1:nnz
            snap[k] = nzw[k]
        end
    end
    ws.last_cell_id = cell_id
    ws.last_min_w = min_w
    ws.last_max_w = max_w
    return min_w, max_w
end

function track_polyhedral_path!(
        ws::PolyhedralWorkerState, support::Vector{Matrix{Int32}},
        lifting::Vector{Vector{Int32}}, cell::MixedSubdivisions.MixedCell,
        cell_id::Int, x₀::Vector{ComplexF64}, k::Int,
    )::PathResult
    toric_tracker = ws.toric_tracker
    coeff_tracker = ws.coeff_tracker
    x_buffer = ws.x_buffer

    min_w, max_w = prepare_cell_weights!(ws, support, lifting, cell, cell_id)

    code = track_toric_phase!(ws, x₀, min_w, max_w)

    if code != TrackerCode.SUCCESS
        return PathResult(
            toric_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
        )
    end

    toric_accepted = accepted_steps(toric_tracker)
    toric_rejected = rejected_steps(toric_tracker)

    copyto!(x_buffer, current_point(toric_tracker))

    handoff = track_seed(toric_tracker; ω = NaN, extended_precision = false)
    track!(coeff_tracker, x_buffer, 1.0 => 0.0, handoff)

    pr = PathResult(
        coeff_tracker; path_number = k, start_solution = Vector{ComplexF64}(x₀),
    )
    return update_path_result(
        pr;
        accepted_steps = accepted_steps(pr) + toric_accepted,
        rejected_steps = rejected_steps(pr) + toric_rejected,
    )
end

# The mixed volume rather than a solve, whose start solutions would be discarded.
function npaths(F::CloneableSystem, alg::Polyhedral, seed::UInt32)::Int
    G, _ = chart_polynomial_system(F, seed, "`Polyhedral`")
    return support_mixed_volume(polyhedral_support(G, alg, seed), Threads.nthreads() > 1)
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
