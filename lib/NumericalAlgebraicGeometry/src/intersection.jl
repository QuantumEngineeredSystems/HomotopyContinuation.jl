"""
    Intersection(; trace_tol, atol, rtol, monodromy_options, options...)

Intersect a [`WitnessSet`](@ref) with another witness set or with a hypersurface,
by one regeneration step followed by a monodromy fill-up.

## Options

* `trace_tol`, `atol`, `rtol`, `monodromy_options`: as for
  [`Regeneration`](@ref), with the same defaults, for the fill-up.
* `options...`: the keywords `tracker_options` and `endgame_options` of the
  regeneration step, with the default `endgame_options` of
  [`Regeneration`](@ref). One regeneration step renders no bar of its own: the
  run's `show_progress` applies to the witness set computed for a hypersurface
  argument.
"""
struct Intersection <: AbstractAlgorithm
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    monodromy_options::MonodromyOptions
    trace_tol::Float64
    atol::Float64
    rtol::Float64
end

function Intersection(;
        atol::Real = 1.0e-14,
        rtol::Real = sqrt(eps()),
        trace_tol::Real = 1.0e-6,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = WITNESS_ENDGAME,
        monodromy_options::MonodromyOptions = MonodromyOptions(),
    )
    check_option(trace_tol > 0, :trace_tol, trace_tol, "positive")
    check_point_tolerances(atol, rtol)
    return Intersection(
        tracker_options, endgame_options, monodromy_options, Float64(trace_tol), atol,
        rtol,
    )
end

algorithm_tracker_options(alg::Intersection)::TrackerOptions = alg.tracker_options
algorithm_endgame_options(alg::Intersection)::EndgameOptions = alg.endgame_options

# Points and subspaces are stored in ordered ambient coordinates, so equal dimension
# is insufficient.
check_same_ambient_variables(F::System, G::System)::Nothing =
    variables(F) == variables(G) ? nothing : throw(
        ArgumentError(
            "witness sets must use the same ambient variables in the same order.",
        ),
    )

flag_u_value(flag) = extrinsic(flag[1][1]).b[1]

"""
    intersect(W::WitnessSet, H::WitnessSet, alg = Intersection(); run...)

Intersect the witness set `W` with the witness set `H` of a single hypersurface,
returning the witness sets of `V(system(W)) ∩ V(system(H))` obtained by one
u-regeneration step, one per dimension.

Always a `Vector`, including when the intersection has a single dimension:
unwrapping that case would make the return type depend on the result rather than on
the arguments. As for [`Regeneration`](@ref), a witness set that may miss points
says so in its [`return_code`](@ref) and is returned even without points.

    intersect(W::WitnessSet, f, alg = Intersection(); run...)

Compute a witness set `H` for the hypersurface `f` and return `intersect(W, H)`.
"""
function Base.intersect(W::WitnessSet, h, args...; run...)
    any(a -> a isa RunSettings, args) && throw(MethodError(intersect, (W, h, args...)))
    return intersect(W, h, args..., RunSettings(; run...))
end

Base.intersect(W::WitnessSet, h, run::RunSettings) = intersect(W, h, Intersection(), run)

function Base.intersect(
        W::WitnessSet,
        H::WitnessSet,
        alg::Intersection,
        run::RunSettings,
    )
    tracker_options = algorithm_tracker_options(alg)
    endgame_options = algorithm_endgame_options(alg)
    atol = alg.atol
    rtol = alg.rtol
    rng = Random.MersenneTwister(seed(run))
    size(system(H))[1] == 1 ||
        throw(ArgumentError("The second argument must be defined by a single equation."))
    size(system(W))[2] == size(system(H))[2] ||
        throw(ArgumentError("Witness sets must be in the same ambient space."))
    check_same_ambient_variables(system(W), system(H))
    check_regeneration_input(system(W), "`intersect`")
    check_regeneration_input(system(H), "`intersect`")

    vars = collect(variables(system(W)))
    u = fresh_variable(vars)
    vars_u = [vars; u]
    W.geometry == H.geometry || throw(
        ArgumentError(
            "cannot intersect a projective witness set with an affine one; both " *
                "must be projective or both affine.",
        ),
    )
    geometry = W.geometry

    eqs = regeneration_equations(system(W))
    heqs = regeneration_equations(system(H))
    h = heqs[1]
    ℓ_coeffs = geometry == Geometry.PROJECTIVE ? randn(rng, length(vars)) : Float64[]
    ℓ = linear_form([eqs; h], vars, ℓ_coeffs)

    flagW = get_flag(1:2, linear_subspace(W), rng)
    flagH = get_flag(1:1, linear_subspace(H), rng)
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
    fill_up!(Ws, alg, fill_state, run)

    G = System([eqs; h]; parameters = empty(vars), variables = vars)
    out = WitnessSet{typeof(G)}[]
    for Wi in Ws
        push!(out, u_transform(Wi, G, geometry))
    end
    remove_contained_points!(out, rng, run, atol, rtol)
    filter!(has_points, out)
    return out
end

Base.intersect(
    W::WitnessSet, f::MP.AbstractPolynomialLike, alg::Intersection,
    run::RunSettings,
) = intersect(W, Expression(f), alg, run)

function Base.intersect(
        W::WitnessSet,
        f::Expression,
        alg::Intersection,
        run::RunSettings,
    )
    rng = Random.MersenneTwister(seed(run))
    H = hypersurface_witness_set(
        f, as_variables(collect(variables(system(W)))), rng, alg, run, W.geometry,
    )
    return intersect(W, H, alg, nested_run(run, rand(rng, UInt32)))
end

hypersurface_witness(alg::Intersection)::Witness{TotalDegree} = Witness(
    TotalDegree(;
        tracker_options = algorithm_tracker_options(alg),
        endgame_options = algorithm_endgame_options(alg),
    ),
)

# Matches the flag the regeneration step builds.
hypersurface_slice(rng::Random.MersenneTwister, n::Int, geometry::Geometry.T) =
    geometry == Geometry.PROJECTIVE ? rand_subspace(rng, n; dim = 2, linear = true) :
    rand_subspace(rng, n; dim = 1)

function hypersurface_witness_set(
        f::Expression, vars::Vector{Expression}, rng::Random.MersenneTwister,
        alg::Intersection, run::RunSettings, geometry::Geometry.T,
    )::WitnessSet
    extra = variables(f; parameters = vars)
    isempty(extra) || throw(
        ArgumentError(
            "the hypersurface must be given in the variables of the witness set, " *
                "but `$(f)` also uses $(join(extra, ", ")).",
        ),
    )
    (p, q) = num_den(f)
    !(is_polynomial(p, vars) && is_polynomial(q, vars)) && throw(
        ArgumentError(
            "`intersect` needs a hypersurface that is polynomial or rational in " *
                "the variables, but `$(f)` is neither.",
        ),
    )
    h = System([f]; parameters = Expression[], variables = vars)
    return with_numerator_system(f, h, vars) do G, Q
        Wp = solve(
            G, hypersurface_slice(rng, length(vars), geometry),
            hypersurface_witness(alg), with_seed(run, rand(rng, UInt32)),
        )
        R = drop_poles(Q, solutions(Wp))
        WitnessSet(h, linear_subspace(Wp), R; geometry = geometry)
    end
end
