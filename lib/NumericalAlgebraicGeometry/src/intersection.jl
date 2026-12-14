const IntersectionOptions = @NamedTuple{
    trace_tol::Float64, atol::Float64, rtol::Float64, tracker_options::TrackerOptions,
    endgame_options::EndgameOptions, monodromy_options::MonodromyOptions,
}

# Points and subspaces are stored in ordered ambient coordinates, so equal dimension
# is insufficient.
check_same_ambient_variables(F::System, G::System)::Nothing =
    variables(F) == variables(G) ? nothing : throw(
        ArgumentError(
            "the hypersurface must use the variables of the witness set in the same " *
            "order, $(variables(F)), but it uses $(variables(G)).",
        ),
    )

check_single_equation(G::System)::Nothing =
    size(G)[1] == 1 ? nothing : throw(
        ArgumentError(
            "`intersect` needs a hypersurface, a system of one equation, but the " *
            "given system has $(size(G)[1]) equations.",
        ),
    )

hypersurface_geometry(V::WitnessSet, ::Geometry.T)::Geometry.T = V.geometry
hypersurface_geometry(V::System, geometry::Geometry.T)::Geometry.T =
    geometry == Geometry.PROJECTIVE && !is_homogeneous(V) ? Geometry.AFFINE : geometry

flag_u_value(flag) = extrinsic(flag[1][1]).b[1]

"""
    intersect(W::WitnessSet, V; trace_tol, atol, rtol, tracker_options, endgame_options, monodromy_options, run...) -> Vector{WitnessSet}

Intersect the witness set `W` with the hypersurface `V`, a `System` of one equation
in the variables of `W` or the [`WitnessSet`](@ref) of one, and return the witness
sets of `V(system(W)) ∩ V`, one per dimension in decreasing order, obtained by one
u-regeneration step followed by a monodromy fill-up. The witness set of a `System`
is computed first. `W` and `V` are both projective or both affine; a homogeneous
`System` meets an affine `W` as an affine hypersurface. A `System` must be
polynomial: for a rational equation, pass the `System` of its numerator.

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
    check_single_equation(G)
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

function Base.intersect(
        W::WitnessSet, H::WitnessSet, opts::IntersectionOptions, run::RunSettings,
    )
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
    cW = flag_u_value(flagW)
    cH = flag_u_value(flagH)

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
    fill_state = RegenerationState(
        [eqs; h], vars_u, u, length(eqs) + 1, 2,
        System([eqs; h]; parameters = empty(vars_u), variables = vars_u),
        geometry, ℓ, ℓ_coeffs,
        tracker_options, endgame_options, rng,
    )
    # The d-th-root tracking can reach one solution twice, so the seeds are deduplicated.
    for Wi in Ws
        isempty(Wi.R) || (Wi.R = unique_points(Wi.R; atol = atol, rtol = rtol))
    end
    fill_up!(Ws, opts, fill_state, run)
    G = System([eqs; h]; parameters = empty(vars), variables = vars)
    place_singular_endpoints!(Ws, G, geometry, rng, run, atol, rtol)
    # A point missing from `W` or `H` may be missing from every set of the intersection.
    for Wi in Ws
        Wi.lost_paths += statistics(W).lost_paths + statistics(H).lost_paths
    end

    out = WitnessSet[]
    for Wi in Ws
        push!(out, u_transform(Wi, G, geometry))
    end
    remove_contained_points!(out, rng, run, atol, rtol)
    filter!(has_points, out)
    return map(W -> as_run_output(W, seed(run)), out)
end

function Base.intersect(
        W::WitnessSet, V::System, opts::IntersectionOptions, run::RunSettings,
    )
    rng = Random.MersenneTwister(seed(run))
    H = hypersurface_witness_set(V, rng, opts, run, W.geometry)
    out = intersect(W, H, opts, nested_run(run, rand(rng, UInt32)))
    return map(W -> as_run_output(W, seed(run)), out)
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
