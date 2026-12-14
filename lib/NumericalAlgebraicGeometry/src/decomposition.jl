"""
    IrreducibleDecomposition(; options...)

Compute the numerical irreducible decomposition of a variety: run a
[`Regeneration`](@ref) to obtain witness supersets, then split each into
irreducible components. The [`inconclusive_points`](@ref) of a witness
superset are not split: each set of them is returned as one unresolved witness
set, counted by [`unresolved_degree`](@ref). The superset's counts are carried
by the [`statistics`](@ref) of the result, and the outcome of its trace test by
[`return_code`](@ref).

Applied to a [`WitnessSet`](@ref) or a vector of them it runs only the splitting
stage, so a regeneration with other options is a separate `solve` whose witness
sets are passed here.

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
* `max_iters = 50`: iterations of the splitting stage per witness superset.
  Non-negative.
* `warning = true`: warn when a trace test fails or does not run, and when the
  splitting stops at `max_iters` with witness points unresolved.
* `atol = 1e-14`, `rtol = sqrt(eps())`: two points closer than
  `max(atol, rtol * ‖x‖∞)` in the infinity norm are the same point. Non-negative.
"""
struct IrreducibleDecomposition <: AbstractAlgorithm
    tracker_options::TrackerOptions
    monodromy_options::MonodromyOptions
    trace_tol::Float64
    max_iters::Int
    warning::Bool
    atol::Float64
    rtol::Float64
end

function IrreducibleDecomposition(;
        tracker_options::TrackerOptions = TrackerOptions(),
        monodromy_options::MonodromyOptions = MonodromyOptions(),
        trace_tol::Real = 1.0e-10,
        max_iters::Int = 50,
        warning::Bool = true,
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
    )
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    check_option(max_iters >= 0, :max_iters, max_iters, "non-negative")
    check_point_tolerances(atol, rtol)
    return IrreducibleDecomposition(
        tracker_options, monodromy_options, Float64(trace_tol), max_iters, warning,
        atol, rtol,
    )
end

algorithm_tracker_options(alg::IrreducibleDecomposition)::TrackerOptions = alg.tracker_options

function decompose(
        Ws::Vector{WT},
        alg::IrreducibleDecomposition,
        run::RunSettings,
        reported_seed::UInt32,
    )::NumericalIrreducibleDecomposition{WT} where {WT <: WitnessSet}
    rng = Random.MersenneTwister(seed(run))
    Ws = stable_sort!(copy(Ws), dim_greater)
    out = WT[]
    codes = Dict{Int, DecompositionCode.T}()

    for witness in Ws
        if degree(witness) > 0
            dec, code = decompose_with_monodromy(witness, alg, rng, run)
            append!(out, dec)
            codes[dim(witness)] = max(code, get(codes, dim(witness), code))
        end
        isempty(witness.inconclusive) || push!(
            out,
            WitnessSet(
                witness.F, witness.L, copy(witness.inconclusive);
                geometry = witness.geometry, irreducibility = Irreducibility.UNKNOWN,
            ),
        )
    end
    return NumericalIrreducibleDecomposition(
        WT[as_run_output(W, reported_seed) for W in out], codes,
        sum(W -> W.inconclusive_queries, Ws; init = 0), sum(W -> W.lost_paths, Ws; init = 0),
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
    chart::Vector{ComplexF64}
    master::Vector{Vector{ComplexF64}}
    parent::Vector{Int}
    done::BitVector
end

DecompositionPointIdentity(n::Int, chart::Vector{ComplexF64}) =
    DecompositionPointIdentity(
    UniquePoints(n), chart, Vector{Vector{ComplexF64}}(), Int[], BitVector(),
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
    path_results = results(result)
    indices = Int[point_identity!(identity, r, atol, rtol) for r in path_results]
    Π = monodromy_permutations(result)
    for column in eachcol(Π), (i, j) in enumerate(column)
        (j == 0 || i > length(indices) || j > length(indices)) && continue
        union_identities!(identity, indices[i], indices[j])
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
    nresults(res) > statistics(res).valid_starts

# One run of the splitting: trace-tested single loops that record permutations.
# Each run needs a fresh seed off `rng`; reusing one rebuilds the identical loops
# and the iteration never converges.
breakup_run(
    G::System, starts::Vector{Vector{ComplexF64}}, L::AffineSubspace, alg::IrreducibleDecomposition,
    rng::Random.MersenneTwister, run::RunSettings,
)::MonodromyResult{System, AffineSubspace{ComplexF64}} = solve(
    G,
    stage_monodromy(
        starts, L, alg.tracker_options, alg.monodromy_options, alg.atol, alg.rtol;
        trace_tol = alg.trace_tol, record_permutations = true,
        single_loop_per_start_solution = true,
    ),
    nested_run(run, rand(rng, UInt32)),
)

function decompose_with_monodromy(
        W::WT, alg::IrreducibleDecomposition, rng::Random.MersenneTwister, run::RunSettings,
    )::Tuple{Vector{WT}, DecompositionCode.T} where {WT <: WitnessSet}
    P = solutions(W)
    L = subspace(W)
    G = system(W)
    n = ambient_dim(L)
    max_iters = alg.max_iters
    warning = alg.warning
    atol = alg.atol
    rtol = alg.rtol
    decomposition = WT[]

    if dim(L) >= n
        for p in P
            push!(decomposition, WitnessSet(G, L, [p]; irreducibility = Irreducibility.IRREDUCIBLE))
        end
        return decomposition, DecompositionCode.COMPLETE
    end

    res = breakup_run(G, P, L, alg, rng, run)
    discovered = discovered_new_points(res)
    code = if trace_gate(res) <= alg.trace_tol
        DecompositionCode.COMPLETE
    elseif statistics(res).trace_collected || discovered
        DecompositionCode.INCOMPLETE
    else
        DecompositionCode.INCONCLUSIVE
    end

    if warning && code != DecompositionCode.COMPLETE
        if statistics(res).trace_collected
            @warn "Trying to decompose a non-complete set of witness points for " *
                "codimension $(dim(L)) (trace test failed). Output contains all " *
                "components for which the trace test succeeded."
        elseif discovered
            found = nresults(res) - statistics(res).valid_starts
            @warn "Trying to decompose a non-complete set of witness points for " *
                "codimension $(dim(L)) (monodromy found $found missing witness " *
                "point(s)). Output contains all components for which the trace " *
                "test succeeded."
        elseif statistics(res).trace_paths == 0
            @warn "The trace test for codimension $(dim(L)) did not run: no path " *
                "reached the halfway subspace, so there is no trace to compare " *
                "against. Output contains all components for which the trace test " *
                "succeeded."
        else
            @warn "The trace test for codimension $(dim(L)) is inconclusive: " *
                "the trace sums $(statistics(res).trace_paths) of $(nresults(res)) " *
                "points ($(statistics(res).trace_dropped) paths failed around the " *
                "trace loop), fewer " *
                "than the witness set holds. Output contains all " *
                "components for which the trace test succeeded."
        end
    end

    # One loop fragments a component into partial orbits and every run lists its
    # points anew, so orbits are merged by point identity across iterations, on the
    # chart of the first run.
    identity = DecompositionPointIdentity(n, chart(res))
    absorb_monodromy_result!(identity, res, atol, rtol)
    master = identity.master
    done = identity.done
    running_degree = length(master)

    iter = 0
    inconclusive = 0
    while any(!, done)
        iter += 1
        iter > max_iters && break

        if iter > 1
            active = [master[k] for k in eachindex(master) if !done[k]]
            n_before = length(master)
            res = breakup_run(G, active, L, alg, rng, run)
            absorb_monodromy_result!(identity, res, atol, rtol)
            running_degree += length(master) - n_before
        end

        orbit_of = Dict{Int, Vector{Int}}()
        for k in eachindex(master)
            done[k] && continue
            push!(get!(orbit_of, identity_root!(identity, k), Int[]), k)
        end

        for orbit in values(orbit_of)
            # An earlier orbit in this pass may already have certified these points.
            live_orbit = [k for k in orbit if !done[k]]
            isempty(live_orbit) && continue

            P_orbit = master[live_orbit]
            n_before = length(master)
            res_orbit = breakup_run(G, P_orbit, L, alg, rng, run)

            # The trace-test run may discover points and connections; fold them in first.
            absorb_monodromy_result!(identity, res_orbit, atol, rtol)
            running_degree += length(master) - n_before
            root = identity_root!(identity, first(live_orbit))
            grown_orbit = [
                k for k in eachindex(master)
                    if !done[k] && identity_root!(identity, k) == root
            ]

            if !(trace_gate(res_orbit) < alg.trace_tol)
                (statistics(res_orbit).trace_collected || discovered_new_points(res_orbit)) ||
                    (inconclusive += 1)
                continue
            end

            # Singleton gate: a point of a degree > 1 component often passes the
            # trace test alone before accumulation connects it to its siblings.
            (length(grown_orbit) > 1 || iter >= 5) || continue

            push!(
                decomposition,
                WitnessSet(
                    G, L, copy(master[grown_orbit]);
                    irreducibility = Irreducibility.IRREDUCIBLE,
                ),
            )
            for k in grown_orbit
                done[k] = true
            end
        end
        if sum(degree, decomposition; init = 0) == running_degree
            break
        end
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
                G, L, copy(master[orbit]); irreducibility = Irreducibility.UNKNOWN,
            ),
        )
    end

    if warning && unresolved_degree > 0
        detail = inconclusive > 0 ?
            "; $inconclusive orbit trace test(s) were inconclusive because paths failed to track" :
            ""
        @warn "IrreducibleDecomposition stopped after $max_iters iteration(s) with " *
            "$unresolved_degree of $running_degree witness point(s) still unresolved$detail. " *
            "They are returned with irreducibility UNKNOWN."
    end

    return decomposition, code
end

"""
    DecompositionCode.COMPLETE
    DecompositionCode.INCONCLUSIVE
    DecompositionCode.INCOMPLETE

The outcome of the trace test [`IrreducibleDecomposition`](@ref) runs on a witness superset
before splitting it, read with [`return_code`](@ref). `COMPLETE` when it
passed, so no component found is missing witness points; `INCOMPLETE`
when it ran and failed, or the trace loop discovered missing witness points, so
components miss witness points; `INCONCLUSIVE` when paths failed
around the trace loop, so it could not decide. The components found are returned
in every case.
"""
@enumx DecompositionCode::Int8 begin
    COMPLETE
    INCONCLUSIVE
    INCOMPLETE
end

"""
    NumericalIrreducibleDecomposition

Stores the irreducible components of `V(F)` as witness sets grouped by
dimension. Construct with [`IrreducibleDecomposition`](@ref).
"""
struct NumericalIrreducibleDecomposition{W <: WitnessSet} <: AbstractResult
    Witness_Sets::Dict{Int, Vector{W}}
    codes::Dict{Int, DecompositionCode.T}
    inconclusive_queries::Int
    lost_paths::Int
    stopped_fillups::Int
    seed::UInt32
end

function NumericalIrreducibleDecomposition(
        Ws::Vector{WT}, codes::Dict{Int, DecompositionCode.T}, inconclusive_queries::Int,
        lost_paths::Int, stopped_fillups::Int, seed::UInt32,
    ) where {WT <: WitnessSet}
    D = Dict{Int, Vector{WT}}()
    for witness in Ws
        push!(get!(D, dim(witness), WT[]), witness)
    end
    return NumericalIrreducibleDecomposition(
        D, codes, inconclusive_queries, lost_paths, stopped_fillups, seed,
    )
end

witness_dims(N::NumericalIrreducibleDecomposition) = collect(Int, keys(N.Witness_Sets))

function select_witness_sets(
        keep::K, N::NumericalIrreducibleDecomposition, dims::Vector{Int},
    ) where {K}
    D = N.Witness_Sets
    out = empty(D)
    for k in dims
        haskey(D, k) || continue
        Ws = filter(W -> keep(W.irreducibility), D[k])
        isempty(Ws) || (out[k] = Ws)
    end
    return out
end

"""
    witness_sets(N::NumericalIrreducibleDecomposition; dims)

Return the witness sets stored in `N` as a `Dict` keyed by dimension, restricted
to the dimensions in `dims`, by default every dimension present in `N`; an empty
`dims` selects nothing. Unresolved witness sets are included, so incomplete
numerical work is never hidden: [`irreducible_components`](@ref) and
[`unresolved_witness_sets`](@ref) select by [`Irreducibility`](@ref).
"""
witness_sets(N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N)) =
    select_witness_sets(Returns(true), N, dims)

"""
    irreducible_components(N::NumericalIrreducibleDecomposition; dims)

The witness sets of `N` in the dimensions `dims` proven irreducible by the
decomposition trace tests, keyed by dimension.
"""
irreducible_components(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
) = select_witness_sets(==(Irreducibility.IRREDUCIBLE), N, dims)

"""
    unresolved_witness_sets(N::NumericalIrreducibleDecomposition; dims)

The witness sets of `N` in the dimensions `dims` whose irreducibility has not
been decided, keyed by dimension.
"""
unresolved_witness_sets(
    N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
) = select_witness_sets(==(Irreducibility.UNKNOWN), N, dims)

"""
    unresolved_degree(N::NumericalIrreducibleDecomposition; dims) -> Int

The total degree of the witness sets in the dimensions `dims` whose
irreducibility is still unresolved.
"""
function unresolved_degree(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )::Int
    D = unresolved_witness_sets(N; dims = dims)
    return sum((degree(W) for Ws in values(D) for W in Ws); init = 0)
end

"""
    ncomponents(N::NumericalIrreducibleDecomposition; dims)

Return the number of *proven irreducible* components in the dimensions `dims`,
by default every dimension present in `N`. Unresolved witness sets are available
through [`unresolved_witness_sets`](@ref) and are not counted as components until
the trace test proves irreducibility.
"""
function ncomponents(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )::Int
    D = irreducible_components(N; dims = dims)
    return sum(length, values(D); init = 0)
end

"""
    degrees(N::NumericalIrreducibleDecomposition; dims)

Return a `Dict` mapping each dimension in `dims`, by default every dimension
present in `N`, to the degrees of its proven irreducible components. Unresolved
witness degree is reported separately by [`unresolved_degree`](@ref).
"""
function degrees(
        N::NumericalIrreducibleDecomposition; dims::Vector{Int} = witness_dims(N),
    )
    D = irreducible_components(N; dims = dims)
    return Dict(k => [degree(W) for W in Ws] for (k, Ws) in D)
end

"""
    statistics(N::NumericalIrreducibleDecomposition) -> NamedTuple

The counts of the witness supersets `N` was split from, and the seed of the run:
* `lost_paths`, `inconclusive_queries`: their sums over the supersets, see
  `statistics(W)` of a [`WitnessSet`](@ref); a positive count means a component may
  be missing points, or missing altogether;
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

The worst [`DecompositionCode`](@ref) of the superset trace tests in the
dimensions `dims`, by default every decomposed dimension: `INCOMPLETE`
over `INCONCLUSIVE` over `COMPLETE`. A dimension whose superset had no
witness points ran no test and does not count.
"""
function return_code(
        N::NumericalIrreducibleDecomposition;
        dims::Vector{Int} = collect(Int, keys(N.codes)),
    )::DecompositionCode.T
    code = DecompositionCode.COMPLETE
    for k in dims
        haskey(N.codes, k) && (code = max(code, N.codes[k]))
    end
    return code
end

function max_dim(N::NumericalIrreducibleDecomposition)::Int
    ks = keys(irreducible_components(N))
    return isempty(ks) ? -1 : maximum(ks)
end

function Base.show(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)
    U = unresolved_witness_sets(N)
    total = sum(length, values(D); init = 0)
    unresolved_sets = sum(length, values(U); init = 0)
    unresolved_deg = unresolved_degree(N)
    s = total == 1 ? "component" : "components"
    header = "Numerical irreducible decomposition with $total proven $s"
    println(io, header)
    println(io, "="^length(header))
    if unresolved_sets > 0
        println(io, "• $unresolved_sets unresolved witness set(s), total degree $unresolved_deg.")
    end
    s = statistics(N)
    q = s.inconclusive_queries
    q > 0 && println(io, "• $q inconclusive hypersurface membership quer$(q == 1 ? "y" : "ies"): components may be missing points.")
    l = s.lost_paths
    l > 0 && println(io, "• $l lost path(s): components may be missing points.")
    for d in stable_sort!(collect(Int, keys(N.codes)), isgreater_than)
        N.codes[d] == DecompositionCode.COMPLETE ||
            println(io, "• dimension $d: $(N.codes[d]), components may be missing points.")
    end
    mdim = max_dim(N)
    if mdim >= 0
        for d in mdim:-1:0
            if haskey(D, d)
                n = length(D[d])
                n > 0 && println(io, "• $n proven component(s) of dimension $d.")
            end
        end
        println(io, "\n degree table of proven components:")
        degree_table(io, N)
    end
    return
end

function degree_table(io::IO, N::NumericalIrreducibleDecomposition)
    D = irreducible_components(N)
    ks = stable_sort!(collect(Int, keys(D)), isgreater_than)

    rows = Vector{Tuple{String, String}}()
    for k in ks
        comps = stable_sort!(Int[degree(W) for W in D[k]], isgreater_than)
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
        Ws::AbstractVector{WT}, alg::IrreducibleDecomposition, run::RunSettings,
    )::NumericalIrreducibleDecomposition{WT} where {WT <: WitnessSet}
    return decompose(collect(WT, Ws), alg, run, seed(run))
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
        F::S,
        alg::IrreducibleDecomposition,
        run::RunSettings,
    )::NumericalIrreducibleDecomposition{WitnessSet{S}} where {S <: System}
    rng = Random.MersenneTwister(seed(run))
    regeneration = Regeneration(;
        alg.tracker_options, alg.monodromy_options, alg.atol, alg.rtol,
    )
    Ws = solve(F, regeneration, with_seed(run, rand(rng, UInt32)))
    return decompose(Ws, alg, with_seed(run, rand(rng, UInt32)), seed(run))
end
