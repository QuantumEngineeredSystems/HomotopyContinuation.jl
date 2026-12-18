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
    u = unique_variable(:u, vars, Expression[])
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
        [ComplexF64[x; cH] for x in solutions(H)]; geometry,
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

function intersect_sequential_equations(
        W::WitnessSet,
        eqs::Vector{Expression},
        vars::Vector{Expression},
        opts::IntersectionOptions,
        rng::Random.MersenneTwister,
        run::RunSettings,
    )::Tuple{Vector{WitnessSet}, Int, Int, Bool}
    W_clean, total_lost, total_inconc, total_mono = strip_witness_diagnostics(W)
    total_inconc += length(W_clean.inconclusive)
    if degree(W_clean) == 0
        return (WitnessSet[], total_lost, total_inconc, total_mono)
    end

    geometry = W_clean.geometry
    eqs_W = regeneration_equations(system(W_clean))
    d₀ = dim(W_clean)
    depth = min(d₀, length(eqs)) + 1

    u = unique_variable(:u, vars, Expression[])
    vars_u = Expression[vars; u]
    flag = get_flag(1:depth, subspace(W_clean), rng)
    cW = u_value(flag[1][1])
    Ws = Vector{WitnessPoints}(undef, depth)
    Ws[1] = WitnessPoints(
        flag[1][1], flag[1][2], [ComplexF64[x; cW] for x in solutions(W_clean)],
    )
    for k in 2:depth
        Ws[k] = WitnessPoints(flag[k][1], flag[k][2], Vector{Vector{ComplexF64}}())
    end

    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, length(vars)) : Float64[]
    ℓ = linear_form([eqs_W; eqs], vars, ℓ_coeffs)
    cur_eqs = copy(eqs_W)

    for (j, h) in enumerate(eqs)
        H_sys = System(Expression[h]; variables = vars)
        H_raw = hypersurface_witness_set(H_sys, rng, opts, run, geometry)
        H_clean, h_lost, h_inconc, h_mono = strip_witness_diagnostics(H_raw)
        total_lost += h_lost
        total_inconc += h_inconc + length(H_clean.inconclusive)
        total_mono |= h_mono
        flagH = get_flag(1:1, subspace(H_clean), rng)
        cH = u_value(flagH[1][1])
        Hᵤ = WitnessSet(
            System(Expression[h]; parameters = empty(vars_u), variables = vars_u),
            flagH[1][1],
            [ComplexF64[x; cH] for x in solutions(H_clean)];
            geometry,
        )

        step_run = RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true)
        state = RegenerationState(
            [cur_eqs; h], vars_u, u, length(cur_eqs) + 1, depth,
            System(cur_eqs; parameters = empty(vars_u), variables = vars_u),
            geometry, ℓ, ℓ_coeffs,
            opts.tracker_options, opts.endgame_options, rng,
        )
        max_k = min(j, depth)
        for k in max_k:-1:1
            degree(Ws[k]) == 0 && continue
            if k < depth
                intersect_with_hypersurface!(
                    Ws[k], Hᵤ, Ws[k + 1], state, step_run, opts.atol, opts.rtol,
                )
            else
                intersect_with_hypersurface!(
                    Ws[k], Hᵤ, state, step_run, opts.atol, opts.rtol,
                )
            end
        end
        for k in 1:min(j + 1, depth)
            if degree(Ws[k]) > 1
                Ws[k].R = deduplicate_witness_points(
                    Ws[k].R, geometry, rng, opts.atol, opts.rtol,
                )
            end
        end
        push!(cur_eqs, h)
        G_cur = System(cur_eqs; parameters = empty(vars), variables = vars)
        fill_up!(Ws, opts, G_cur, rng, step_run)
        place_singular_endpoints!(Ws, G_cur, geometry, rng, step_run, opts.atol, opts.rtol)
        all(w -> degree(w) == 0, Ws) && break
    end

    G_final = System([eqs_W; eqs]; parameters = empty(vars), variables = vars)
    out = WitnessSet[u_transform(Wi, G_final, geometry) for Wi in Ws]
    if length(out) > 1
        remove_contained_points!(
            out, rng, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true), opts.atol, opts.rtol,
        )
    end
    kept = WitnessSet[]
    for Wi in out
        if degree(Wi) > 0 || !isempty(Wi.inconclusive)
            push!(kept, Wi)
        else
            total_lost += statistics(Wi).lost_paths
            total_inconc += statistics(Wi).inconclusive_queries
            total_mono |= Wi.monodromy_stopped
        end
    end
    return (kept, total_lost, total_inconc, total_mono)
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

function empty_diagnostic_witness_set(
        G::System,
        geometry::Geometry.T,
        lost_paths::Int,
        inconclusive_queries::Int,
        monodromy_stopped::Bool,
        s::UInt32,
    )::WitnessSet
    n = nvariables(G)
    L₀ = full_subspace(n)
    return as_run_output(
        WitnessSet(
            G, L₀, Vector{Vector{ComplexF64}}();
            geometry, inconclusive_queries, lost_paths, monodromy_stopped,
        ),
        s,
    )
end

mutable struct DiagonalLevel
    const dim::Int
    const slice::AffineSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    singular::Vector{SingularEndpoint}
    lost_paths::Int
    inconclusive_queries::Int
    monodromy_stopped::Bool
end

function fill_up_levels!(
        levels::Vector{DiagonalLevel}, opts::IntersectionOptions, F::System,
        geometry::Geometry.T, rng::Random.MersenneTwister, run::RunSettings,
    )::Nothing
    for lv in levels
        (lv.dim > 0 && !isempty(lv.R)) || continue
        distinct = length(lv.R) > 1 ?
            deduplicate_witness_points(lv.R, geometry, rng, opts.atol, opts.rtol) : lv.R
        if fill_up_trace_precheck(
                F, lv.slice, distinct, opts.trace_tol, opts.tracker_options, rng, run,
            )
            lv.R = distinct
        else
            monodromy = stage_monodromy(
                distinct, lv.slice, opts.tracker_options,
                opts.monodromy_options, opts.atol, opts.rtol;
                trace_tol = opts.trace_tol,
            )
            res = solve(F, monodromy, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
            lv.monodromy_stopped |= return_code(res) != MonodromyCode.SUCCESS
            lv.R = deduplicate_witness_points(
                solutions(res), geometry, rng, opts.atol, opts.rtol,
            )
        end
    end
    return nothing
end

function place_singular_levels!(
        levels::Vector{DiagonalLevel}, F::System, geometry::Geometry.T,
        rng::Random.MersenneTwister, run::RunSettings, atol::Float64, rtol::Float64,
    )::Nothing
    last_sing = findlast(lv -> !isempty(lv.singular), levels)
    last_sing === nothing && return nothing
    transformed = Vector{WitnessSet}(undef, last_sing - 1)
    has_transformed = falses(last_sing - 1)
    for k in 1:(last_sing - 1)
        if !isempty(levels[k].R)
            transformed[k] = WitnessSet(F, levels[k].slice, levels[k].R; geometry)
            has_transformed[k] = true
        end
    end
    base_opts = membership_options(atol, rtol)
    for c in eachindex(levels)
        E = levels[c].singular
        isempty(E) && continue
        pts = Vector{ComplexF64}[e.point for e in E]
        rtols = Float64[max(rtol, e.rtol) for e in E]
        unresolved = trues(length(E))
        for k in 1:(c - 1)
            has_transformed[k] || continue
            idx = findall(unresolved)
            isempty(idx) && break
            Y = transformed[k]
            query(sub) = membership_codes(
                pts[sub], Y, base_opts, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true), true, rtols[sub],
            )
            codes = decide_membership!(query(idx)) do sub_k
                query(idx[sub_k])
            end
            for (pos, code) in zip(idx, codes)
                code == MembershipCode.MEMBER && (unresolved[pos] = false)
            end
        end
        levels[c].lost_paths += count(unresolved)
        empty!(E)
    end
    return nothing
end

function slice_subspace_rows(
        A::Matrix{ComplexF64}, b::Vector{ComplexF64}, rows::UnitRange{Int},
        geometry::Geometry.T,
    )::AffineSubspace{ComplexF64}
    if geometry == Geometry.PROJECTIVE
        return AffineSubspace(ExtrinsicDescription(A[rows, :], zeros(ComplexF64, length(rows)); orthonormal = true))
    end
    return AffineSubspace(ExtrinsicDescription(A[rows, :], b[rows]; orthonormal = true))
end

# Intrinsic linear-slice diagonal intersection: replaces `n` hypersurface solves,
# `u`-homotopies, and membership tracks with direct linear-slice subspace moves on
# `F_prod = [F₁(x); F₂(y)]` whose intrinsic dimension shrinks toward `n - d`.
function intersect_diagonal_intrinsic(
        W_prod::WitnessSet,
        G::System,
        vars::Vector{Expression},
        y_vars::Vector{Expression},
        vars_xy::Vector{Expression},
        max_dim::Int,
        opts::IntersectionOptions,
        rng::Random.MersenneTwister,
        run::RunSettings,
    )::Tuple{Vector{WitnessSet}, Int, Int, Bool}
    n = length(vars)
    geometry = W_prod.geometry
    F_prod = system(W_prod)
    eqs_prod = regeneration_equations(F_prod)
    E_gen = extrinsic(subspace(W_prod))
    A_gen = E_gen.A
    b_gen = E_gen.b
    D = size(A_gen, 1)
    depth = min(D, n) + 1

    # Random invertible combinations R * (x - y) = 0 cut out the same diagonal x = y
    # while keeping intermediate slices off the singular join vertices {0} × V₂ and V₁ × {0}.
    R = sample_well_conditioned_matrix(rng, n)
    A_diag = Matrix{ComplexF64}(undef, n, 2n)
    diag_eqs = Vector{Expression}(undef, n)
    for i in 1:n
        row_norm = 0.0
        @inbounds for j in 1:n
            row_norm += 2.0 * abs2(R[i, j])
        end
        inv_nrm = inv(sqrt(row_norm))
        acc = Expression(0)
        for j in 1:n
            c = R[i, j] * inv_nrm
            @inbounds A_diag[i, j] = c
            @inbounds A_diag[i, n + j] = -c
            acc += c * (vars[j] - y_vars[j])
        end
        diag_eqs[i] = acc
    end

    levels = Vector{DiagonalLevel}(undef, depth)
    for k in 1:depth
        d_k = D - (k - 1)
        rows = k <= D ? (k:D) : ((D + 1):D)
        levels[k] = DiagonalLevel(
            d_k,
            slice_subspace_rows(A_gen, b_gen, rows, geometry),
            k == 1 ? copy(solutions(W_prod)) : Vector{Vector{ComplexF64}}(),
            SingularEndpoint[],
            0,
            0,
            false,
        )
    end

    seq_lost = statistics(W_prod).lost_paths
    seq_inconc = statistics(W_prod).inconclusive_queries + length(W_prod.inconclusive)
    seq_mono = W_prod.monodromy_stopped

    h_j = Vector{ComplexF64}(undef, 2n)
    for j in 1:n
        @inbounds for col in 1:2n
            h_j[col] = A_diag[j, col]
        end
        step_run = RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true)
        max_k = min(j, depth)
        for k in max_k:-1:1
            pts = levels[k].R
            isempty(pts) && continue
            on_h = Vector{ComplexF64}[]
            off_h = Vector{ComplexF64}[]
            for p in pts
                scale = geometry == Geometry.PROJECTIVE ? LA.norm(p) : max(1.0, LA.norm(p))
                if abs(bilinear_dot(h_j, p)) <= max(opts.atol, opts.rtol * scale)
                    push!(on_h, p)
                else
                    push!(off_h, p)
                end
            end
            levels[k].R = on_h
            (k < depth && !isempty(off_h)) || continue

            levels[k].monodromy_stopped && (levels[k + 1].monodromy_stopped = true)
            d_k = levels[k].dim
            m_rows = (j - 1) + d_k
            max_rows = 2n - (geometry == Geometry.PROJECTIVE)
            if m_rows >= max_rows
                levels[k + 1].lost_paths += length(off_h)
                continue
            end
            A_start = Matrix{ComplexF64}(undef, m_rows, 2n)
            A_target = Matrix{ComplexF64}(undef, m_rows, 2n)
            if j > 1
                @inbounds A_start[1:(j - 1), :] .= @view(A_diag[1:(j - 1), :])
                @inbounds A_target[1:(j - 1), :] .= @view(A_diag[1:(j - 1), :])
            end
            @inbounds A_start[j, :] .= @view(A_gen[k, :])
            @inbounds A_target[j, :] .= @view(A_diag[j, :])
            if k < D
                @inbounds A_start[(j + 1):m_rows, :] .= @view(A_gen[(k + 1):D, :])
                @inbounds A_target[(j + 1):m_rows, :] .= @view(A_gen[(k + 1):D, :])
            end
            L_start, L_target = if geometry == Geometry.PROJECTIVE
                AffineSubspace(A_start), AffineSubspace(A_target)
            else
                b_start = zeros(ComplexF64, m_rows)
                b_target = zeros(ComplexF64, m_rows)
                @inbounds b_start[j] = b_gen[k]
                if k < D
                    @inbounds b_start[(j + 1):m_rows] .= @view(b_gen[(k + 1):D])
                    @inbounds b_target[(j + 1):m_rows] .= @view(b_gen[(k + 1):D])
                end
                AffineSubspace(A_start, b_start), AffineSubspace(A_target, b_target)
            end

            cont = Continuation(
                off_h, L_start => L_target;
                coords = SubspaceCoords.AUTO,
                tracker_options = opts.tracker_options,
                endgame_options = opts.endgame_options,
            )
            res = solve(F_prod, cont, RunSettings(step_run; seed = rand(rng, UInt32), show_progress = false, nested = true))
            next_lv = levels[k + 1]
            for pr in path_results(res)
                if is_success(pr) && !is_singular(pr)
                    push!(next_lv.R, solution(pr))
                elseif is_singular(pr)
                    r = accuracy(pr)
                    push!(next_lv.singular, SingularEndpoint(solution(pr), isfinite(r) ? r : 0.0))
                elseif is_failed(pr) && last(last_path_point(pr)) >= opts.endgame_options.endgame_start
                    next_lv.lost_paths += 1
                end
            end
        end

        for k in 1:min(j + 1, depth)
            if length(levels[k].R) > 1
                levels[k].R = deduplicate_witness_points(
                    levels[k].R, geometry, rng, opts.atol, opts.rtol,
                )
            end
        end

        if j < n
            need_post = any(
                k -> (levels[k].dim > 0 && !isempty(levels[k].R)) || !isempty(levels[k].singular),
                1:min(j + 1, depth),
            )
            if need_post
                F_j = System([eqs_prod; diag_eqs[1:j]]; variables = vars_xy)
                active_lvs = levels[1:min(j + 1, depth)]
                fill_up_levels!(active_lvs, opts, F_j, geometry, rng, step_run)
                place_singular_levels!(active_lvs, F_j, geometry, rng, step_run, opts.atol, opts.rtol)
            end
            all(lv -> isempty(lv.R) && isempty(lv.singular), levels) && break
        end
    end

    # Project directly to n-variable space before the final fill-up and singular check.
    proj_levels = DiagonalLevel[]
    for lv in levels
        if lv.dim > max_dim
            seq_lost += lv.lost_paths + length(lv.singular)
            seq_inconc += lv.inconclusive_queries
            seq_mono |= lv.monodromy_stopped
            continue
        end
        E_lv = extrinsic(lv.slice)
        k_rows = size(E_lv.A, 1)
        A_proj = Matrix{ComplexF64}(undef, k_rows, n)
        @inbounds for col in 1:n, row in 1:k_rows
            A_proj[row, col] = E_lv.A[row, col] + E_lv.A[row, n + col]
        end
        L_proj = geometry == Geometry.PROJECTIVE ? AffineSubspace(A_proj) :
            AffineSubspace(A_proj, copy(E_lv.b))
        pts_proj = Vector{ComplexF64}[p[1:n] for p in lv.R]
        if length(pts_proj) > 1
            pts_proj = deduplicate_witness_points(pts_proj, geometry, rng, opts.atol, opts.rtol)
        end
        sings_proj = SingularEndpoint[SingularEndpoint(e.point[1:n], e.rtol) for e in lv.singular]
        push!(
            proj_levels,
            DiagonalLevel(
                lv.dim, L_proj, pts_proj, sings_proj,
                lv.lost_paths, lv.inconclusive_queries, lv.monodromy_stopped,
            ),
        )
    end

    final_run = RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true)
    fill_up_levels!(proj_levels, opts, G, geometry, rng, final_run)
    place_singular_levels!(proj_levels, G, geometry, rng, final_run, opts.atol, opts.rtol)

    out = WitnessSet[]
    for lv in proj_levels
        if !isempty(lv.R)
            push!(
                out,
                WitnessSet(
                    G, lv.slice, lv.R;
                    geometry,
                    inconclusive_queries = lv.inconclusive_queries,
                    lost_paths = lv.lost_paths,
                    monodromy_stopped = lv.monodromy_stopped,
                ),
            )
        else
            seq_lost += lv.lost_paths
            seq_inconc += lv.inconclusive_queries
            seq_mono |= lv.monodromy_stopped
        end
    end
    return (out, seq_lost, seq_inconc, seq_mono)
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
    y_vars = Expression[]
    sizehint!(y_vars, n)
    for i in 1:n
        push!(y_vars, unique_variable(Symbol("_y_", i), vars, y_vars))
    end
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
        W_prod = move_slice(W_prod, L_gen, move_opts, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
    end
    max_dim = min(dim(W₁), dim(W₂))
    raw_out, seq_lost, seq_inconc, seq_mono = intersect_diagonal_intrinsic(
        W_prod, G, vars, y_vars, vars_xy, max_dim, opts, rng,
        RunSettings(run; show_progress = false, nested = true),
    )

    input_lost = base_lost + seq_lost
    input_inconc = base_inconc + seq_inconc
    input_mono = base_mono || seq_mono
    out = if input_lost > 0 || input_inconc > 0 || input_mono
        WitnessSet[
            WitnessSet(
                G, subspace(Wi), solutions(Wi);
                geometry = Wi.geometry,
                inconclusive = inconclusive_points(Wi),
                inconclusive_queries = statistics(Wi).inconclusive_queries + input_inconc,
                lost_paths = statistics(Wi).lost_paths + input_lost,
                monodromy_stopped = Wi.monodromy_stopped || input_mono,
            ) for Wi in raw_out
        ]
    else
        raw_out
    end
    if length(out) > 1
        remove_contained_points!(
            out, rng, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true), opts.atol, opts.rtol,
        )
    end
    kept_out = WitnessSet[]
    dropped_lost = 0
    dropped_inconc = 0
    dropped_mono = false
    for W in out
        if degree(W) > 0 || !isempty(W.inconclusive)
            push!(kept_out, W)
        else
            dropped_lost += statistics(W).lost_paths
            dropped_inconc += statistics(W).inconclusive_queries
            dropped_mono |= W.monodromy_stopped
        end
    end
    out = kept_out
    if isempty(out) && (
            input_lost > 0 || input_inconc > 0 || input_mono ||
                dropped_lost > 0 || dropped_inconc > 0 || dropped_mono
        )
        return WitnessSet[
            empty_diagnostic_witness_set(
                G, W₁.geometry,
                input_lost + dropped_lost, input_inconc + dropped_inconc,
                input_mono || dropped_mono, seed(run),
            ),
        ]
    elseif !isempty(out) && (dropped_lost > 0 || dropped_inconc > 0 || dropped_mono)
        out = WitnessSet[
            WitnessSet(
                G, subspace(Wi), solutions(Wi);
                geometry = Wi.geometry,
                inconclusive = inconclusive_points(Wi),
                inconclusive_queries = statistics(Wi).inconclusive_queries + dropped_inconc,
                lost_paths = statistics(Wi).lost_paths + dropped_lost,
                monodromy_stopped = Wi.monodromy_stopped || dropped_mono,
            ) for Wi in out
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
        out = intersect_hypersurface(W, H, opts, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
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
    hyper_run = RunSettings(run; seed = rand(rng, UInt32))
    Wp = witness_set_on_slice(V, L, Random.MersenneTwister(seed(hyper_run)), alg, hyper_run)
    return WitnessSet(
        V, subspace(Wp), solutions(Wp); geometry, lost_paths = statistics(Wp).lost_paths,
    )
end
