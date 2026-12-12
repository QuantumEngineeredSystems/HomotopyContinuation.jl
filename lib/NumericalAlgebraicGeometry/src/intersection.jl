const IntersectionOptions = @NamedTuple{
    trace_tol::Float64, atol::Float64, rtol::Float64, tracker_options::TrackerOptions,
    endgame_options::EndgameOptions, monodromy_options::MonodromyOptions,
}

# Points and subspaces are stored in ordered ambient coordinates, so equal dimension
# is insufficient.
check_same_ambient_variables(F::System, G::System)::Nothing =
    variables(F) == variables(G) ? nothing : throw(
        ArgumentError(
            "the second system must use the variables of the witness set in the same " *
            "order, $(variables(F)), but it uses $(variables(G)).",
        ),
    )

check_nonempty_system(G::System)::Nothing =
    size(G)[1] >= 1 ? nothing : throw(
        ArgumentError(
            "`intersect` needs a system of at least one equation, but the given system has 0.",
        ),
    )

hypersurface_geometry(V::WitnessSet, ::Geometry.T)::Geometry.T = V.geometry
hypersurface_geometry(V::System, geometry::Geometry.T)::Geometry.T =
    geometry == Geometry.PROJECTIVE && !is_homogeneous(V) ? Geometry.AFFINE : geometry

"""
    intersect(W::WitnessSet, V; trace_tol, atol, rtol, tracker_options, endgame_options, monodromy_options, run...) -> Vector{WitnessSet}

Intersect the witness set `W` with `V`, either a `System` in the variables of `W`
or another [`WitnessSet`](@ref) in the same ambient space, and return the witness
sets of `V(system(W)) ∩ V`, one per dimension in decreasing order.

When either argument is a hypersurface (a system of one equation), a single
u-regeneration step followed by a monodromy fill-up is used. A multi-equation
`System` is intersected equation by equation. Two witness sets of arbitrary
codimension are intersected by diagonal intersection: forming the product witness
set `W × V` in doubled variables `(x, y)`, intersecting sequentially with the
diagonal hyperplanes `x_k - y_k = 0`, and projecting back to `x`. `W` and `V` are
both projective or both affine; a homogeneous `System` meets an affine `W` as an
affine variety. A `System` must be polynomial: for rational equations, pass the
`System` of their numerators.

Always a `Vector`, including when the intersection has a single dimension:
unwrapping that case would make the return type depend on the result rather than on
the arguments. Dimensions without points are omitted. As for
[`Regeneration`](@ref), a witness set that may miss points says so in its
[`return_code`](@ref).

## Options

* `trace_tol = 1e-6`, `atol = 1e-14`, `rtol = sqrt(eps())`,
  `monodromy_options = MonodromyOptions()`: as for [`Regeneration`](@ref), with the
  same defaults, for the fill-up.
* `tracker_options = TrackerOptions()`, `endgame_options`: the
  [`TrackerOptions`](@ref) and [`EndgameOptions`](@ref) of the regeneration step and
  of the witness set of a `System`, with the default `endgame_options` of
  [`Regeneration`](@ref).

The run keywords are those of [`solve`](@ref). The run's `show_progress` draws the
bar of the witness set computed for a `System`; the regeneration step and the
fill-up run without one.
"""
function Base.intersect(
        W::WitnessSet, V::Union{System, WitnessSet};
        trace_tol::Real = 1.0e-6, atol::Real = 1.0e-14, rtol::Real = sqrt(eps()),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = WITNESS_ENDGAME,
        monodromy_options::MonodromyOptions = MonodromyOptions(), run...,
    )
    check_option(0 < trace_tol < Inf, :trace_tol, trace_tol, "positive and finite")
    check_point_tolerances(atol, rtol)
    G = V isa WitnessSet ? system(V) : V
    check_nonempty_system(system(W))
    check_nonempty_system(G)
    check_same_ambient_variables(system(W), G)
    check_regeneration_input(system(W), "`intersect`")
    check_regeneration_input(G, "`intersect`")
    W.geometry == hypersurface_geometry(V, W.geometry) || throw(
        ArgumentError(
            "cannot intersect a projective set with an affine one; both must be " *
                "projective or both affine.",
        ),
    )
    opts = (;
        trace_tol = Float64(trace_tol), atol = Float64(atol), rtol = Float64(rtol),
        tracker_options, endgame_options, monodromy_options,
    )
    return intersect(W, V, opts, RunSettings(; run...))
end

function intersect_hypersurface(
        W::WitnessSet, H::WitnessSet, opts::IntersectionOptions, run::RunSettings,
    )::Vector{WitnessSet}
    tracker_options = opts.tracker_options
    endgame_options = opts.endgame_options
    atol = opts.atol
    rtol = opts.rtol
    rng = Random.MersenneTwister(seed(run))

    vars = collect(variables(system(W)))
    u = fresh_variable(vars)
    vars_u = [vars; u]
    geometry = W.geometry

    eqs = regeneration_equations(system(W))
    heqs = regeneration_equations(system(H))
    h = heqs[1]
    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, length(vars)) : Float64[]
    ℓ = linear_form([eqs; h], vars, ℓ_coeffs)

    flagW = get_flag(1:2, subspace(W), rng)
    flagH = get_flag(1:1, subspace(H), rng)
    cW = u_value(flagW[1][1])
    cH = u_value(flagH[1][1])

    W₁ = WitnessPoints(
        flagW[1][1], flagW[1][2], [ComplexF64[x; cW] for x in solutions(W)],
    )
    Ws = WitnessPoints[W₁]
    dim(W) == 0 ||
        push!(Ws, WitnessPoints(flagW[2][1], flagW[2][2], Vector{Vector{ComplexF64}}()))
    Hᵤ = WitnessSet(
        System(heqs; parameters = empty(vars_u), variables = vars_u), flagH[1][1],
        [ComplexF64[x; cH] for x in solutions(H)],
    )

    intersect_state = RegenerationState(
        [eqs; h], vars_u, u, length(eqs) + 1, 2,
        System(eqs; parameters = empty(vars_u), variables = vars_u),
        geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )

    if length(Ws) == 2
        intersect_with_hypersurface!(W₁, Hᵤ, Ws[2], intersect_state, run, atol, rtol)
    else
        intersect_with_hypersurface!(W₁, Hᵤ, intersect_state, run, atol, rtol)
    end
    # The d-th-root tracking can reach one solution twice, so the seeds are deduplicated.
    for Wi in Ws
        isempty(Wi.R) || (Wi.R = Wi.R[first.(clusters(Wi.R; atol, rtol))])
    end
    G = System([eqs; h]; parameters = empty(vars), variables = vars)
    fill_up!(Ws, opts, G, rng, run)
    place_singular_endpoints!(Ws, G, geometry, rng, run, atol, rtol)
    # A point missing from `W` or `H` may be missing from every set of the intersection.
    inconc_pts = length(W.inconclusive) + length(H.inconclusive)
    for Wi in Ws
        Wi.lost_paths += statistics(W).lost_paths + statistics(H).lost_paths
        Wi.inconclusive_queries += statistics(W).inconclusive_queries +
            statistics(H).inconclusive_queries + inconc_pts
        Wi.monodromy_stopped |= W.monodromy_stopped || H.monodromy_stopped
    end

    out = WitnessSet[]
    for Wi in Ws
        push!(out, u_transform(Wi, G, geometry))
    end
    remove_contained_points!(out, rng, run, atol, rtol)
    filter!(has_points, out)
    return map(W -> as_run_output(W, seed(run)), out)
end

function fresh_copy_variables(vars::Vector{Expression})::Vector{Expression}
    used = Set{String}()
    for v in vars
        push!(used, string(v))
    end
    out = Vector{Expression}(undef, length(vars))
    for i in eachindex(vars)
        name = "_y_$(i)"
        while name in used
            name = "_" * name
        end
        push!(used, name)
        out[i] = variable(name)
    end
    return out
end

function bilinear_dot(a::Vector{ComplexF64}, b::Vector{ComplexF64})::ComplexF64
    acc = zero(ComplexF64)
    @inbounds for i in eachindex(a, b)
        acc += a[i] * b[i]
    end
    return acc
end

function deduplicate_witness_points(
        pts::Vector{Vector{ComplexF64}},
        geometry::Geometry.T,
        rng::Random.MersenneTwister,
        atol::Float64,
        rtol::Float64,
    )::Vector{Vector{ComplexF64}}
    length(pts) <= 1 && return pts
    if geometry == Geometry.AFFINE
        return pts[first.(clusters(pts; atol, rtol))]
    end
    n = length(pts[1])
    c = Vector{ComplexF64}(undef, n)
    for _ in 1:10
        Random.randn!(rng, c)
        all(p -> abs(bilinear_dot(c, p)) > 1.0e-8 * LA.norm(p), pts) && break
    end
    scaled = Vector{Vector{ComplexF64}}(undef, length(pts))
    for i in eachindex(pts)
        p = pts[i]
        d = bilinear_dot(c, p)
        scaled[i] = (isfinite(d) && !iszero(d)) ? (p ./ d) : copy(p)
    end
    return pts[first.(clusters(scaled; atol, rtol))]
end

function merge_same_dim_witness_sets(
        sets::Vector{WitnessSet},
        opts::IntersectionOptions,
        rng::Random.MersenneTwister,
        run::RunSettings,
    )::Vector{WitnessSet}
    length(sets) <= 1 && return sets
    by_dim = Dict{Int, Vector{WitnessSet}}()
    for W in sets
        push!(get!(by_dim, dim(W), WitnessSet[]), W)
    end
    dims = sort!(collect(keys(by_dim)); rev = true)
    merged = WitnessSet[]
    sizehint!(merged, length(dims))
    for d in dims
        group = by_dim[d]
        if length(group) == 1
            push!(merged, group[1])
            continue
        end
        base = group[1]
        L_target = subspace(base)
        geometry = base.geometry
        pts = copy(solutions(base))
        inconc = copy(inconclusive_points(base))
        lost = statistics(base).lost_paths
        inconc_q = statistics(base).inconclusive_queries
        mono_stopped = base.monodromy_stopped
        move_opts = (;
            coords = SubspaceCoords.AUTO,
            tracker_options = opts.tracker_options,
            endgame_options = opts.endgame_options,
        )
        for k in 2:length(group)
            Wk = group[k]
            if d == 0 || (degree(Wk) == 0 && isempty(Wk.inconclusive))
                append!(pts, solutions(Wk))
                append!(inconc, inconclusive_points(Wk))
                lost += statistics(Wk).lost_paths
            else
                moved = move_slice(
                    Wk, L_target, move_opts, nested_run(run, rand(rng, UInt32)),
                )
                append!(pts, solutions(moved))
                append!(inconc, inconclusive_points(moved))
                lost += statistics(moved).lost_paths
            end
            inconc_q += statistics(Wk).inconclusive_queries
            mono_stopped |= Wk.monodromy_stopped
        end
        pts = deduplicate_witness_points(pts, geometry, rng, opts.atol, opts.rtol)
        push!(
            merged,
            WitnessSet(
                system(base), L_target, pts;
                geometry, inconclusive = inconc, inconclusive_queries = inconc_q,
                lost_paths = lost, monodromy_stopped = mono_stopped,
            ),
        )
    end
    return merged
end

function strip_witness_diagnostics(W::WitnessSet)::Tuple{WitnessSet, Int, Int, Bool}
    stats = statistics(W)
    clean = WitnessSet(
        system(W), subspace(W), solutions(W);
        ambient_vars = W.ambient_vars,
        geometry = W.geometry,
        irreducibility = W.irreducibility,
        inconclusive = inconclusive_points(W),
    )
    return (clean, stats.lost_paths, stats.inconclusive_queries, W.monodromy_stopped)
end

function sample_well_conditioned_matrix(
        rng::Random.MersenneTwister, n::Int,
    )::Matrix{ComplexF64}
    R = Matrix{ComplexF64}(undef, n, n)
    for _ in 1:10
        Random.randn!(rng, R)
        minimum(LA.svdvals(R)) > 1.0e-2 && return R
    end
    return Matrix{ComplexF64}(LA.I, n, n)
end

function random_diagonal_equations(
        rng::Random.MersenneTwister, vars::Vector{Expression}, y_vars::Vector{Expression},
    )::Vector{Expression}
    n = length(vars)
    R = sample_well_conditioned_matrix(rng, n)
    eqs = Vector{Expression}(undef, n)
    for i in 1:n
        acc = Expression(0)
        for j in 1:n
            acc += R[i, j] * (vars[j] - y_vars[j])
        end
        eqs[i] = acc
    end
    return eqs
end

function intersect_sequential_equations(
        W::WitnessSet,
        eqs::Vector{Expression},
        vars::Vector{Expression},
        opts::IntersectionOptions,
        rng::Random.MersenneTwister,
        run::RunSettings,
    )::Tuple{Vector{WitnessSet}, Int, Int, Bool}
    W_clean, total_lost, total_inconc, total_mono = strip_witness_diagnostics(W)
    if degree(W_clean) == 0 && isempty(W_clean.inconclusive)
        return (WitnessSet[], total_lost, total_inconc, total_mono)
    end
    current = WitnessSet[W_clean]
    for f in eqs
        H_sys = System(Expression[f]; variables = vars)
        H_raw = hypersurface_witness_set(H_sys, rng, opts, run, W.geometry)
        H_clean, h_lost, h_inconc, h_mono = strip_witness_diagnostics(H_raw)
        total_lost += h_lost
        total_inconc += h_inconc
        total_mono |= h_mono
        next_sets = WitnessSet[]
        for Wi in current
            append!(
                next_sets,
                intersect_hypersurface(Wi, H_clean, opts, nested_run(run, rand(rng, UInt32))),
            )
        end
        merged = merge_same_dim_witness_sets(next_sets, opts, rng, run)
        if length(merged) > 1
            remove_contained_points!(
                merged, rng, nested_run(run, rand(rng, UInt32)), opts.atol, opts.rtol,
            )
        end
        kept = WitnessSet[]
        for Wi in merged
            Wi_clean, w_lost, w_inconc, w_mono = strip_witness_diagnostics(Wi)
            total_lost += w_lost
            total_inconc += w_inconc
            total_mono |= w_mono
            if degree(Wi_clean) > 0 || !isempty(Wi_clean.inconclusive)
                push!(kept, Wi_clean)
            end
        end
        current = kept
        isempty(current) && break
    end
    return (current, total_lost, total_inconc, total_mono)
end

function product_witness_set(
        W₁::WitnessSet,
        W₂::WitnessSet,
        vars::Vector{Expression},
        y_vars::Vector{Expression},
        rng::Random.MersenneTwister,
    )::WitnessSet
    n = length(vars)
    geometry = W₁.geometry
    eqs₁ = regeneration_equations(system(W₁))
    eqs₂ = regeneration_equations(system(W₂))
    eqs₂_y = subs(eqs₂, vars => y_vars)

    all_eqs = Expression[]
    sizehint!(all_eqs, length(eqs₁) + length(eqs₂_y))
    append!(all_eqs, eqs₁)
    append!(all_eqs, eqs₂_y)

    vars_xy = Expression[]
    sizehint!(vars_xy, 2n)
    append!(vars_xy, vars)
    append!(vars_xy, y_vars)
    F_prod = System(all_eqs; variables = vars_xy)

    E₁ = extrinsic(subspace(W₁))
    E₂ = extrinsic(subspace(W₂))
    k₁ = size(E₁.A, 1)
    k₂ = size(E₂.A, 1)
    R₁ = solutions(W₁)
    R₂ = solutions(W₂)

    L_prod, pts_prod = if geometry == Geometry.AFFINE
        A_prod = zeros(ComplexF64, k₁ + k₂, 2n)
        @inbounds A_prod[1:k₁, 1:n] .= E₁.A
        @inbounds A_prod[(k₁ + 1):(k₁ + k₂), (n + 1):2n] .= E₂.A
        b_prod = ComplexF64[E₁.b; E₂.b]
        L = AffineSubspace(ExtrinsicDescription(A_prod, b_prod; orthonormal = true))
        pts = Vector{Vector{ComplexF64}}(undef, length(R₁) * length(R₂))
        idx = 1
        for x in R₁, y in R₂
            xy = Vector{ComplexF64}(undef, 2n)
            @inbounds xy[1:n] .= x
            @inbounds xy[(n + 1):2n] .= y
            pts[idx] = xy
            idx += 1
        end
        (L, pts)
    else
        # Projective join in P^(2n-1): rescale x on c₁⋅x = 1 and y on c₂⋅y = 1
        # so the extra homogeneous slice c₁⋅x - c₂⋅y = 0 identifies a unique
        # projective point [(x, y)] for every pair (x, y) ∈ R₁ × R₂.
        c₁ = Vector{ComplexF64}(undef, n)
        c₂ = Vector{ComplexF64}(undef, n)
        for _ in 1:10
            Random.randn!(rng, c₁)
            all(x -> abs(bilinear_dot(c₁, x)) > 1.0e-8 * LA.norm(x), R₁) && break
        end
        for _ in 1:10
            Random.randn!(rng, c₂)
            all(y -> abs(bilinear_dot(c₂, y)) > 1.0e-8 * LA.norm(y), R₂) && break
        end
        R₁_s = Vector{Vector{ComplexF64}}(undef, length(R₁))
        for i in eachindex(R₁)
            d = bilinear_dot(c₁, R₁[i])
            R₁_s[i] = (isfinite(d) && !iszero(d)) ? (R₁[i] ./ d) : copy(R₁[i])
        end
        R₂_s = Vector{Vector{ComplexF64}}(undef, length(R₂))
        for i in eachindex(R₂)
            d = bilinear_dot(c₂, R₂[i])
            R₂_s[i] = (isfinite(d) && !iszero(d)) ? (R₂[i] ./ d) : copy(R₂[i])
        end
        A_prod = zeros(ComplexF64, k₁ + k₂ + 1, 2n)
        @inbounds A_prod[1:k₁, 1:n] .= E₁.A
        @inbounds A_prod[(k₁ + 1):(k₁ + k₂), (n + 1):2n] .= E₂.A
        @inbounds A_prod[k₁ + k₂ + 1, 1:n] .= c₁
        @inbounds A_prod[k₁ + k₂ + 1, (n + 1):2n] .= -c₂
        L = AffineSubspace(A_prod)
        pts = Vector{Vector{ComplexF64}}(undef, length(R₁_s) * length(R₂_s))
        idx = 1
        for x in R₁_s, y in R₂_s
            xy = Vector{ComplexF64}(undef, 2n)
            @inbounds xy[1:n] .= x
            @inbounds xy[(n + 1):2n] .= y
            pts[idx] = xy
            idx += 1
        end
        (L, pts)
    end

    return WitnessSet(F_prod, L_prod, pts_prod; geometry)
end

function project_diagonal_witness_set(
        W_diag::WitnessSet,
        G::System,
        n::Int,
        extra_lost::Int,
        extra_inconc::Int,
        extra_mono::Bool,
    )::WitnessSet
    geometry = W_diag.geometry
    E = extrinsic(subspace(W_diag))
    k = size(E.A, 1)
    A_proj = Matrix{ComplexF64}(undef, k, n)
    @inbounds for j in 1:n, i in 1:k
        A_proj[i, j] = E.A[i, j] + E.A[i, n + j]
    end
    L_proj = if geometry == Geometry.PROJECTIVE
        AffineSubspace(A_proj)
    else
        AffineSubspace(A_proj, copy(E.b))
    end
    pts_proj = [p[1:n] for p in solutions(W_diag)]
    inconc_proj = [p[1:n] for p in inconclusive_points(W_diag)]
    return WitnessSet(
        G, L_proj, pts_proj;
        geometry,
        inconclusive = inconc_proj,
        inconclusive_queries = statistics(W_diag).inconclusive_queries + extra_inconc,
        lost_paths = statistics(W_diag).lost_paths + extra_lost,
        monodromy_stopped = W_diag.monodromy_stopped || extra_mono,
    )
end

function empty_diagnostic_witness_set(
        G::System,
        geometry::Geometry.T,
        lost_paths::Int,
        inconclusive_queries::Int,
        monodromy_stopped::Bool,
        s::UInt32,
    )::WitnessSet
    n = nvariables(G)
    L₀ = geometry == Geometry.PROJECTIVE ?
        AffineSubspace(zeros(ComplexF64, 0, n)) :
        AffineSubspace(zeros(ComplexF64, 0, n), ComplexF64[])
    return as_run_output(
        WitnessSet(
            G, L₀, Vector{Vector{ComplexF64}}();
            geometry, inconclusive_queries, lost_paths, monodromy_stopped,
        ),
        s,
    )
end

function Base.intersect(
        W₁::WitnessSet, W₂::WitnessSet, opts::IntersectionOptions, run::RunSettings,
    )::Vector{WitnessSet}
    if size(system(W₂))[1] == 1 && codim(W₂) == 1
        return intersect_hypersurface(W₁, W₂, opts, run)
    elseif size(system(W₁))[1] == 1 && codim(W₁) == 1
        return intersect_hypersurface(W₂, W₁, opts, run)
    end

    vars = collect(variables(system(W₁)))
    n = length(vars)
    eqs₁ = regeneration_equations(system(W₁))
    eqs₂ = regeneration_equations(system(W₂))
    all_eqs = Expression[]
    sizehint!(all_eqs, length(eqs₁) + length(eqs₂))
    append!(all_eqs, eqs₁)
    append!(all_eqs, eqs₂)
    G = System(all_eqs; variables = vars)

    base_lost = statistics(W₁).lost_paths + statistics(W₂).lost_paths
    base_inconc = statistics(W₁).inconclusive_queries + statistics(W₂).inconclusive_queries +
        length(W₁.inconclusive) + length(W₂.inconclusive)
    base_mono = W₁.monodromy_stopped || W₂.monodromy_stopped

    if isempty(solutions(W₁)) || isempty(solutions(W₂))
        if base_lost > 0 || base_inconc > 0 || base_mono
            return WitnessSet[
                empty_diagnostic_witness_set(
                    G, W₁.geometry, base_lost, base_inconc, base_mono, seed(run),
                ),
            ]
        end
        return WitnessSet[]
    end

    rng = Random.MersenneTwister(seed(run))
    y_vars = fresh_copy_variables(vars)
    vars_xy = Expression[]
    sizehint!(vars_xy, 2n)
    append!(vars_xy, vars)
    append!(vars_xy, y_vars)

    W_prod = product_witness_set(W₁, W₂, vars, y_vars, rng)
    if dim(W_prod) > 0
        # The product slice is block-diagonal in (x, y) and non-generic for the
        # diagonal hyperplanes x_k - y_k = 0; move it to a generic slice first.
        L_gen = rand_subspace(
            rng, 2n; codim = dim(W_prod), linear = W_prod.geometry == Geometry.PROJECTIVE,
        )
        move_opts = (;
            coords = SubspaceCoords.AUTO,
            tracker_options = opts.tracker_options,
            endgame_options = opts.endgame_options,
        )
        W_prod = move_slice(W_prod, L_gen, move_opts, nested_run(run, rand(rng, UInt32)))
    end
    # Random invertible combinations R * (x - y) = 0 cut out the same diagonal x = y
    # while keeping intermediate slices off the singular join vertices {0} × V₂ and V₁ × {0}.
    diag_eqs = random_diagonal_equations(rng, vars, y_vars)
    diag_sets, seq_lost, seq_inconc, seq_mono = intersect_sequential_equations(
        W_prod, diag_eqs, vars_xy, opts, rng, without_progress(run),
    )

    input_lost = base_lost + seq_lost
    input_inconc = base_inconc + seq_inconc
    input_mono = base_mono || seq_mono
    max_dim = min(dim(W₁), dim(W₂))
    for Wd in diag_sets
        if dim(Wd) > max_dim
            input_lost += statistics(Wd).lost_paths
            input_inconc += statistics(Wd).inconclusive_queries + length(Wd.inconclusive)
            input_mono |= Wd.monodromy_stopped
        end
    end

    out = WitnessSet[]
    for Wd in diag_sets
        if dim(Wd) <= max_dim
            push!(
                out,
                project_diagonal_witness_set(
                    Wd, G, n, input_lost, input_inconc, input_mono,
                ),
            )
        end
    end
    if length(out) > 1
        remove_contained_points!(
            out, rng, nested_run(run, rand(rng, UInt32)), opts.atol, opts.rtol,
        )
    end
    filter!(W -> degree(W) > 0 || !isempty(W.inconclusive), out)
    if isempty(out) && (input_lost > 0 || input_inconc > 0 || input_mono)
        return WitnessSet[
            empty_diagnostic_witness_set(
                G, W₁.geometry, input_lost, input_inconc, input_mono, seed(run),
            ),
        ]
    end
    sort!(out; lt = dim_greater)
    return WitnessSet[as_run_output(W, seed(run)) for W in out]
end

function Base.intersect(
        W::WitnessSet, V::System, opts::IntersectionOptions, run::RunSettings,
    )::Vector{WitnessSet}
    rng = Random.MersenneTwister(seed(run))
    if size(V)[1] == 1
        H = hypersurface_witness_set(V, rng, opts, run, W.geometry)
        out = intersect_hypersurface(W, H, opts, nested_run(run, rand(rng, UInt32)))
        return WitnessSet[as_run_output(Wi, seed(run)) for Wi in out]
    end
    vars = collect(variables(system(W)))
    eqs_W = regeneration_equations(system(W))
    eqs_V = regeneration_equations(V)
    out, extra_lost, extra_inconc, extra_mono =
        intersect_sequential_equations(W, eqs_V, vars, opts, rng, run)
    if isempty(out) && (extra_lost > 0 || extra_inconc > 0 || extra_mono)
        all_eqs = Expression[]
        append!(all_eqs, eqs_W)
        append!(all_eqs, eqs_V)
        G = System(all_eqs; variables = vars)
        return WitnessSet[
            empty_diagnostic_witness_set(
                G, W.geometry, extra_lost, extra_inconc, extra_mono, seed(run),
            ),
        ]
    end
    if extra_lost > 0 || extra_inconc > 0 || extra_mono
        out = WitnessSet[
            WitnessSet(
                system(Wi), subspace(Wi), solutions(Wi);
                geometry = Wi.geometry,
                inconclusive = inconclusive_points(Wi),
                inconclusive_queries = statistics(Wi).inconclusive_queries + extra_inconc,
                lost_paths = statistics(Wi).lost_paths + extra_lost,
                monodromy_stopped = Wi.monodromy_stopped || extra_mono,
            ) for Wi in out
        ]
    end
    sort!(out; lt = dim_greater)
    return WitnessSet[as_run_output(Wi, seed(run)) for Wi in out]
end

# Matches the flag the regeneration step builds.
hypersurface_slice(rng::Random.MersenneTwister, n::Int, geometry::Geometry.T) =
    geometry == Geometry.PROJECTIVE ? rand_subspace(rng, n; dim = 2, linear = true) :
    rand_subspace(rng, n; dim = 1)

function hypersurface_witness_set(
        V::System, rng::Random.MersenneTwister, opts::IntersectionOptions,
        run::RunSettings, geometry::Geometry.T,
    )::WitnessSet
    alg = Witness(;
        solver = TotalDegree(;
            tracker_options = opts.tracker_options, endgame_options = opts.endgame_options,
        ),
        codim = 1,
    )
    # An affine slice of a homogeneous hypersurface is wanted here, when the witness
    # set it meets is affine, so the slice bypasses `Witness(; subspace)`.
    L = hypersurface_slice(rng, nvariables(V), geometry)
    hyper_run = with_seed(run, rand(rng, UInt32))
    Wp = witness_set_on_slice(V, L, Random.MersenneTwister(seed(hyper_run)), alg, hyper_run)
    return WitnessSet(
        V, subspace(Wp), solutions(Wp); geometry, lost_paths = statistics(Wp).lost_paths,
    )
end
