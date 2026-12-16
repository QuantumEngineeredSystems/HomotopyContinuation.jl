"""
    Irreducibility

Whether a [`WitnessSet`](@ref) has been shown to be irreducible:
`Irreducibility.IRREDUCIBLE`, or `Irreducibility.UNKNOWN` before
[`IrreducibleDecomposition`](@ref) has decided.
"""
@enumx Irreducibility::Int8 begin
    UNKNOWN
    IRREDUCIBLE
end

@enumx Geometry::Int8 begin
    AFFINE
    PROJECTIVE
end

witness_geometry(F::System, L::AffineSubspace)::Geometry.T =
    is_linear(L) && is_homogeneous(F) ? Geometry.PROJECTIVE : Geometry.AFFINE

"""
    WitnessSetCode.SUCCESS
    WitnessSetCode.MONODROMY_STOPPED
    WitnessSetCode.PATHS_LOST
    WitnessSetCode.INCONCLUSIVE_QUERIES

What the computation of a [`WitnessSet`](@ref) knows it may have missed, read with
[`return_code`](@ref). `SUCCESS` when nothing is known to be missing.
`MONODROMY_STOPPED` when the last [`Monodromy`](@ref) run that filled the set
ended short of `MonodromyCode.SUCCESS`. `PATHS_LOST` when `statistics(W).lost_paths`
is positive. `INCONCLUSIVE_QUERIES` when `statistics(W).inconclusive_queries` is
positive. When
several hold, the first in this list is returned. A witness set other than
`SUCCESS` may miss witness points.
"""
@enumx WitnessSetCode::Int8 begin
    SUCCESS
    MONODROMY_STOPPED
    PATHS_LOST
    INCONCLUSIVE_QUERIES
end

"""
    WitnessSet(F, L, points; inconclusive = [], inconclusive_queries = 0, lost_paths = 0,
               monodromy_stopped = false)

Store the points `points` of `V(F) ∩ L` as a witness set. `F` is the system,
`L` the (affine) linear subspace, and `points` the witness points (only the
nonsingular solutions are kept). `inconclusive` holds points of `V(F) ∩ L` whose
place a membership query could not decide, see [`inconclusive_points`](@ref); they
are not witness points and do not count towards the degree. `inconclusive_queries`
counts the points of this slice that a hypersurface query could not place.
`lost_paths` counts the paths towards witness points that failed, and
`monodromy_stopped` records that the monodromy run that filled the set stopped
short of success; all three enter its [`return_code`](@ref), and the counts its
[`statistics`](@ref). A set built here is not from a run and has seed `0`.
"""
struct WitnessSet
    F::System
    L::AffineSubspace{ComplexF64}
    R::Vector{Vector{ComplexF64}}
    ambient_vars::Int
    geometry::Geometry.T
    irreducibility::Irreducibility.T
    inconclusive::Vector{Vector{ComplexF64}}
    inconclusive_queries::Int
    lost_paths::Int
    monodromy_stopped::Bool
    from_run::Bool
    seed::UInt32
end

function WitnessSet(
        F::System,
        L::AffineSubspace,
        R::Vector{Vector{ComplexF64}};
        ambient_vars::Int = nvariables(F),
        geometry::Geometry.T = witness_geometry(F, L),
        irreducibility::Irreducibility.T = Irreducibility.UNKNOWN,
        inconclusive::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[],
        inconclusive_queries::Int = 0,
        lost_paths::Int = 0,
        monodromy_stopped::Bool = false,
    )
    check_no_variable_groups(F, "a `WitnessSet`")
    nparameters(F) == 0 || throw(
        ArgumentError(
            "a `WitnessSet` requires a parameter-free system, but the system has " *
                "$(nparameters(F)) parameter(s). Fix them first with " *
                "`fix_parameters(F, p)`.",
        ),
    )
    n = nvariables(F)
    ambient_dim(L) == n || throw(
        ArgumentError(
            "the subspace lives in dimension $(ambient_dim(L)), but the system has $n variables.",
        ),
    )
    geometry == Geometry.PROJECTIVE && dim(L) < 1 && throw(
        ArgumentError("a projective `WitnessSet` requires a subspace of dimension at least 1."),
    )
    for p in R
        length(p) == n || throw(
            ArgumentError("a witness point has length $(length(p)), expected $n."),
        )
        all(isfinite, p) || throw(
            ArgumentError("witness points must have finite coordinates."),
        )
    end
    check_option(1 <= ambient_vars <= n, :ambient_vars, ambient_vars, "in 1:$n")
    check_option(lost_paths >= 0, :lost_paths, lost_paths, "non-negative")
    check_option(inconclusive_queries >= 0, :inconclusive_queries, inconclusive_queries, "non-negative")
    return WitnessSet(
        F, convert(AffineSubspace{ComplexF64}, L), R, ambient_vars, geometry, irreducibility,
        inconclusive, inconclusive_queries, lost_paths, monodromy_stopped, false, UInt32(0),
    )
end

# The run that returns `W` reports its seed on it.
function as_run_output(W::WitnessSet, s::UInt32)::WitnessSet
    return WitnessSet(
        W.F, W.L, W.R, W.ambient_vars, W.geometry, W.irreducibility, W.inconclusive,
        W.inconclusive_queries, W.lost_paths, W.monodromy_stopped, true, s,
    )
end

"""
    system(W::WitnessSet)

Return the system stored in `W`.
"""
system(W::WitnessSet) = W.F

"""
    subspace(W::WitnessSet)

Return the affine subspace stored in `W`.
"""
subspace(W::WitnessSet) = W.L

"""
    solutions(W::WitnessSet)

Return the witness points stored in `W`.
"""
solutions(W::WitnessSet) = W.R

"""
    degree(W::WitnessSet)

Return the degree of the witness set, i.e. the number of witness points.
"""
degree(W::WitnessSet)::Int = length(W.R)

"""
    dim(W::WitnessSet)

The dimension of the algebraic set encoded by the witness set.
"""
dim(W::WitnessSet)::Int = codim(W.L)

dim_greater(a, b)::Bool = dim(a) > dim(b)

"""
    codim(W::WitnessSet)

The codimension of the algebraic set encoded by the witness set: in projective
space when the set is projective, as for the `codim` keyword of [`Witness`](@ref),
so that `dim(W) + codim(W)` is the dimension of the ambient space.
"""
codim(W::WitnessSet)::Int = dim(W.L) - (W.geometry == Geometry.PROJECTIVE)

"""
    irreducibility(W::WitnessSet) -> Irreducibility.T

`Irreducibility.IRREDUCIBLE` if `W` was computed to be irreducible and
`Irreducibility.UNKNOWN` if [`IrreducibleDecomposition`](@ref) has not decided.
"""
irreducibility(W::WitnessSet)::Irreducibility.T = W.irreducibility

"""
    inconclusive_points(W::WitnessSet)

The points of `V(F) ∩ L` that [`Regeneration`](@ref) or
`intersect` could not place: the membership query that decides whether
the point is junk failed on every attempt (`MembershipCode.INCONCLUSIVE`). They are
kept here rather than dropped or counted as witness points;
[`IrreducibleDecomposition`](@ref) reports them as an unresolved witness set.
"""
inconclusive_points(W::WitnessSet)::Vector{Vector{ComplexF64}} = W.inconclusive

"""
    statistics(W::WitnessSet) -> NamedTuple

The counts of the run that computed `W`, and its seed:
* `lost_paths`: the paths towards witness points that failed: the paths of
  [`Witness`](@ref) that failed or ended singular, as on a non-reduced component,
  the u-homotopy paths of [`Regeneration`](@ref) or `intersect` that failed before
  reaching the endgame, and the points that did not arrive when `W` was moved to a
  new subspace;
* `inconclusive_queries`: the points of this slice [`Regeneration`](@ref) or
  `intersect` could not test against a later hypersurface, because the
  membership query failed on every attempt (`MembershipCode.INCONCLUSIVE`); such a
  point is regenerated into the next codimension as a point off the hypersurface;
* `from_run`: whether a run computed `W`, `false` for a set built from given points;
* `seed`: the seed of that run, `0` when `from_run` is `false`.

A positive `lost_paths` or `inconclusive_queries` means `W` may miss up to that
many witness points.
"""
statistics(
    W::WitnessSet,
)::@NamedTuple{lost_paths::Int, inconclusive_queries::Int, from_run::Bool, seed::UInt32} = (;
    lost_paths = W.lost_paths, inconclusive_queries = W.inconclusive_queries,
    from_run = W.from_run, seed = W.seed,
)

"""
    return_code(W::WitnessSet) -> WitnessSetCode.T

The [`WitnessSetCode`](@ref) that says whether the computation of `W` knows it may
have missed witness points, and why.
"""
function return_code(W::WitnessSet)::WitnessSetCode.T
    W.monodromy_stopped && return WitnessSetCode.MONODROMY_STOPPED
    W.lost_paths > 0 && return WitnessSetCode.PATHS_LOST
    W.inconclusive_queries > 0 && return WitnessSetCode.INCONCLUSIVE_QUERIES
    return WitnessSetCode.SUCCESS
end

# An undecided point may be a witness point the set lacks.
may_miss_points(W::WitnessSet)::Bool =
    return_code(W) != WitnessSetCode.SUCCESS || !isempty(W.inconclusive)

function Base.show(io::IO, W::WitnessSet)
    print(io, "Witness set for dimension $(dim(W)) of degree $(degree(W))")
    u = length(W.inconclusive)
    u > 0 && print(io, " and $u inconclusive point(s)")
    q = W.inconclusive_queries
    q > 0 && print(io, ", $q inconclusive hypersurface quer$(q == 1 ? "y" : "ies")")
    l = W.lost_paths
    l > 0 && print(io, ", $l lost path(s)")
    W.monodromy_stopped && print(io, ", monodromy stopped before its trace test passed")
    return
end

# The step limits let a move that degenerates fail fast. `Witness` keeps the default
# limits for its slice solve, because some nonsingular slice points need more steps.
const WITNESS_ENDGAME = EndgameOptions(;
    max_endgame_steps = 100, max_endgame_extended_steps = 100,
)

@enumx DimensionSpec::Int8 begin
    DIM
    CODIM
    SUBSPACE
end

"""
    Witness(; solver = TotalDegree(), dim, codim, subspace)

Compute a [`WitnessSet`](@ref) for a system by intersecting it with a random
linear subspace of complementary dimension, or with the given `subspace`.

`solver` is the start-system algorithm of the underlying intersection
(`AbstractStartSystemAlgorithm`, such as [`TotalDegree`](@ref) or `Polyhedral`),
and carries the tracker and endgame options of that intersection and of
[`trace_test`](@ref); with a [`Monodromy`](@ref) solver, which
runs no endgame, neither does the trace test. With a
[`Monodromy`](@ref) solver the witness points are found by tracking loops of
subspaces from one point of the component, which avoids the paths of a full solve.
This draws its slice through a start point, so `subspace` is an `ArgumentError`. The loops
stop on a trace test, and a run that ends without passing it warns that the
witness set may be incomplete and returns it with [`return_code`](@ref)
`WitnessSetCode.MONODROMY_STOPPED`; [`trace_test`](@ref) checks a witness set
afterwards.

## Options

* `solver = TotalDegree()`: the algorithm of the intersection, see above.
* `dim`, `codim`, `subspace`: the dimension (resp. codimension) of the component of
  interest, non-negative and less than that of the ambient space, or the (affine)
  linear subspace to intersect with, which fixes the dimension from its own. Give
  exactly one, since the rank of the system bounds the dimension only from below.
  For a homogeneous system `dim` and `codim` are those of the projective variety,
  and the subspace must be linear: an affine `subspace` is an `ArgumentError`.

The run keywords of [`solve`](@ref) govern `solver` too: its seed descends from the
run's `seed`, and `show_progress` lets it draw its progress bar.
"""
struct Witness{
        S <: Union{AbstractStartSystemAlgorithm, Monodromy},
        D <: Union{Int, AffineSubspace{ComplexF64}},
    } <: AbstractAlgorithm
    dimension::DimensionSpec.T
    # The dimension or codimension under `DIM` and `CODIM`, and the slice itself under
    # `SUBSPACE`.
    given::D
    solver::S
end

function Base.show(io::IO, ::MIME"text/plain", alg::Witness)
    print(io, "Witness")
    alg.dimension == DimensionSpec.DIM && print(io, "\n • dim → ", alg.given)
    alg.dimension == DimensionSpec.CODIM && print(io, "\n • codim → ", alg.given)
    alg.dimension == DimensionSpec.SUBSPACE && print(io, "\n • subspace → ", alg.given)
    print(io, "\n • solver → ")
    show(io, alg.solver)
    return nothing
end

function Witness(;
        solver::Union{AbstractStartSystemAlgorithm, Monodromy} = TotalDegree(),
        dimension...,
    )
    spec, given = dimension_spec(values(dimension))
    solver isa Monodromy && spec == DimensionSpec.SUBSPACE && throw(
        ArgumentError(
            "`Witness` with a `Monodromy` solver draws its slice through a start " *
                "point, so it takes `dim` or `codim`, not `subspace`. To intersect " *
                "with a given subspace `L` from known points, use " *
                "`solve(F, Monodromy(starts, L))`.",
        ),
    )
    check_witness_solver(solver)
    return Witness(spec, given, solver)
end

check_witness_solver(
    ::Union{AbstractStartSystemAlgorithm, Monodromy{HeuristicDuplicates}},
)::Nothing = nothing
check_witness_solver(solver::Monodromy) = throw(
    ArgumentError(
        "`Witness` keeps witness points it cannot certify, so its `Monodromy` solver " *
            "only accepts `duplicate_check = HeuristicDuplicates()`, got " *
            "`duplicate_check = $(repr(solver.options.duplicate_check))`; certify the " *
            "points of the witness set afterwards.",
    ),
)

algorithm_tracker_options(alg::Witness)::TrackerOptions =
    algorithm_tracker_options(alg.solver)
algorithm_endgame_options(alg::Witness)::EndgameOptions =
    algorithm_endgame_options(alg.solver)

dimension_spec(::@NamedTuple{}) = throw(
    ArgumentError(
        "`Witness` needs the `dim`, `codim` or `subspace` of the component of " *
            "interest; the rank of the system bounds the dimension only from below.",
    ),
)
dimension_spec(d::NamedTuple{(:dim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.DIM, checked_dimension(d.dim, :dim))
dimension_spec(d::NamedTuple{(:codim,), <:Tuple{Integer}})::Tuple{DimensionSpec.T, Int} =
    (DimensionSpec.CODIM, checked_dimension(d.codim, :codim))
dimension_spec(
    d::NamedTuple{(:subspace,), <:Tuple{AffineSubspace}},
)::Tuple{DimensionSpec.T, AffineSubspace{ComplexF64}} =
    (DimensionSpec.SUBSPACE, convert(AffineSubspace{ComplexF64}, d.subspace))
function dimension_spec(d::NamedTuple)::Tuple{DimensionSpec.T, Int}
    ks = keys(d)
    issubset(ks, (:dim, :codim, :subspace)) && length(ks) >= 2 && throw(
        ArgumentError("`Witness` takes at most one of `dim`, `codim` and `subspace`."),
    )
    throw(
        ArgumentError(
            "`Witness` got unsupported keyword(s) or values $(d); `dim` and `codim` " *
                "take an integer and `subspace` an `AffineSubspace`.",
        ),
    )
end

function checked_dimension(k::Integer, name::Symbol)::Int
    check_option(k >= 0, name, k, "non-negative")
    check_option(k <= typemax(Int), name, k, "at most $(typemax(Int))")
    return Int(k)
end

const MAX_HYPERSURFACE_LINE_DEGREE = 64

# Direct 1D parameterization for intersecting a single polynomial hypersurface `f(x) = 0`
# with a 1D affine line (or projective line when `f` is homogeneous): recovers univariate
# coefficients by `(d + 1)`-point IDFT, solves via companion eigenvalues (closed form for
# `d == 1`), polishes with scalar Newton, and returns `(false, ...)` to fall back to
# `TotalDegree` on any singular, ill-conditioned, or degree-dropped slice.
function hypersurface_line_roots(
        F::System, L::AffineSubspace,
    )::Tuple{Bool, Vector{Vector{ComplexF64}}}
    m, n = size(F)
    (m == 1 && nparameters(F) == 0 && length(variable_groups(F)) <= 1) ||
        return (false, Vector{ComplexF64}[])
    vars = variables(F)
    f = only(expressions(F))
    is_polynomial(f, vars) || return (false, Vector{ComplexF64}[])
    d = degree(f, vars)
    (0 <= d <= MAX_HYPERSURFACE_LINE_DEGREE) || return (false, Vector{ComplexF64}[])

    L_c = convert(AffineSubspace{ComplexF64}, L)
    if dim(L_c) == 1 && !(is_homogeneous(F) && is_linear(L_c))
        I = intrinsic(L_c)
        p0 = I.b
        v = vec(I.A)
    elseif dim(L_c) == 2 && is_linear(L_c) && is_homogeneous(F)
        I = intrinsic(L_c)
        p0 = Vector{ComplexF64}(@view I.A[:, 1])
        v = Vector{ComplexF64}(@view I.A[:, 2])
    else
        return (false, Vector{ComplexF64}[])
    end

    ev = system_evaluator(F)
    x_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
    u_buf = FSVec{ComplexF64}(zeros(ComplexF64, 1))
    J_buf = FSMat{ComplexF64}(zeros(ComplexF64, 1, n))

    if d == 0
        copyto!(x_buf, p0)
        evaluate!(u_buf, ev, x_buf, EMPTY_PARAMS)
        val = u_buf[1]
        (isfinite(val) && !iszero(val)) && return (true, Vector{ComplexF64}[])
        return (false, Vector{ComplexF64}[])
    end

    if d == 1
        copyto!(x_buf, p0)
        evaluate!(u_buf, ev, x_buf, EMPTY_PARAMS)
        c0 = u_buf[1]
        @inbounds for j in 1:n
            x_buf[j] = p0[j] + v[j]
        end
        evaluate!(u_buf, ev, x_buf, EMPTY_PARAMS)
        c1 = u_buf[1] - c0
        (isfinite(c0) && isfinite(c1) && abs(c1) > 1.0e-12 * max(1.0, abs(c0))) ||
            return (false, Vector{ComplexF64}[])
        t = -c0 / c1
        isfinite(t) || return (false, Vector{ComplexF64}[])
        @inbounds for j in 1:n
            x_buf[j] = p0[j] + t * v[j]
        end
        evaluate_and_jacobian!(u_buf, J_buf, ev, x_buf, EMPTY_PARAMS)
        df = zero(ComplexF64)
        @inbounds for j in 1:n
            df += J_buf[1, j] * v[j]
        end
        (isfinite(u_buf[1]) && isfinite(df) && abs(df) > 1.0e-12 * max(1.0, abs(c1))) ||
            return (false, Vector{ComplexF64}[])
        t -= u_buf[1] / df
        @inbounds for j in 1:n
            x_buf[j] = p0[j] + t * v[j]
        end
        evaluate!(u_buf, ev, x_buf, EMPTY_PARAMS)
        (isfinite(u_buf[1]) && abs(u_buf[1]) <= 1.0e-11 * max(1.0, abs(c0), abs(c1) * abs(t))) ||
            return (false, Vector{ComplexF64}[])
        return (true, Vector{ComplexF64}[Vector{ComplexF64}(x_buf)])
    end

    Npts = d + 1
    vals = Vector{ComplexF64}(undef, Npts)
    @inbounds for k in 0:d
        ζ = cispi(2.0 * k / Npts)
        for j in 1:n
            x_buf[j] = p0[j] + ζ * v[j]
        end
        evaluate!(u_buf, ev, x_buf, EMPTY_PARAMS)
        vk = u_buf[1]
        isfinite(vk) || return (false, Vector{ComplexF64}[])
        vals[k + 1] = vk
    end

    coeffs = Vector{ComplexF64}(undef, Npts)
    inv_N = inv(Float64(Npts))
    c_max = 0.0
    @inbounds for m_idx in 0:d
        s = zero(ComplexF64)
        for k in 0:d
            s += vals[k + 1] * cispi(-2.0 * mod(m_idx * k, Npts) / Npts)
        end
        cm = s * inv_N
        isfinite(cm) || return (false, Vector{ComplexF64}[])
        coeffs[m_idx + 1] = cm
        c_max = max(c_max, abs(cm))
    end
    lead = coeffs[Npts]
    (c_max > 0.0 && abs(lead) > 1.0e-10 * c_max) || return (false, Vector{ComplexF64}[])

    C = zeros(ComplexF64, d, d)
    inv_lead = -inv(lead)
    @inbounds for i in 1:(d - 1)
        C[i + 1, i] = one(ComplexF64)
    end
    @inbounds for i in 1:d
        C[i, d] = coeffs[i] * inv_lead
    end
    ts = try
        LA.eigvals!(C)
    catch
        return (false, Vector{ComplexF64}[])
    end
    length(ts) == d || return (false, Vector{ComplexF64}[])

    pts = Vector{Vector{ComplexF64}}(undef, d)
    @inbounds for r_idx in 1:d
        t = ComplexF64(ts[r_idx])
        isfinite(t) || return (false, Vector{ComplexF64}[])
        converged = false
        for _ in 1:8
            for j in 1:n
                x_buf[j] = p0[j] + t * v[j]
            end
            evaluate_and_jacobian!(u_buf, J_buf, ev, x_buf, EMPTY_PARAMS)
            val = u_buf[1]
            df = zero(ComplexF64)
            for j in 1:n
                df += J_buf[1, j] * v[j]
            end
            (isfinite(val) && isfinite(df)) || break
            scale_t = max(1.0, abs(t))
            val_scale = c_max * scale_t^d
            df_scale = c_max * scale_t^(d - 1)
            if abs(df) <= 1.0e-10 * max(1.0, df_scale)
                break
            end
            step = val / df
            t -= step
            if abs(step) <= 1.0e-13 * scale_t && abs(val) <= 1.0e-11 * max(1.0, val_scale)
                converged = true
                break
            end
        end
        converged || return (false, Vector{ComplexF64}[])
        # Final residual and non-singularity check at polished root.
        for j in 1:n
            x_buf[j] = p0[j] + t * v[j]
        end
        evaluate_and_jacobian!(u_buf, J_buf, ev, x_buf, EMPTY_PARAMS)
        val = u_buf[1]
        df = zero(ComplexF64)
        for j in 1:n
            df += J_buf[1, j] * v[j]
        end
        scale_t = max(1.0, abs(t))
        (
            isfinite(val) && isfinite(df) &&
                abs(val) <= 1.0e-11 * max(1.0, c_max * scale_t^d) &&
                abs(df) > 1.0e-10 * max(1.0, c_max * scale_t^(d - 1))
        ) || return (false, Vector{ComplexF64}[])
        ts[r_idx] = t
        pts[r_idx] = Vector{ComplexF64}(x_buf)
    end
    @inbounds for a in 1:d, b in (a + 1):d
        abs(ts[a] - ts[b]) <= 1.0e-7 * max(1.0, abs(ts[a]), abs(ts[b])) &&
            return (false, Vector{ComplexF64}[])
    end
    return (true, pts)
end

# The slice draws its chart off `rng` and the solve its seed after it, so one seed
# reproduces subspace and solve. The witness points are the nonsingular endpoints; a
# path that failed or ended singular, as on a non-reduced component, may have been
# heading for one and is lost.
function witness_init(
        F::System,
        L::AffineSubspace,
        rng::Random.MersenneTwister,
        alg::Witness{<:AbstractStartSystemAlgorithm},
        run::RunSettings,
    )::Tuple{Vector{Vector{ComplexF64}}, Int}
    if alg.solver isa TotalDegree &&
            algorithm_tracker_options(alg.solver) == TrackerOptions() &&
            (
            algorithm_endgame_options(alg.solver) == EndgameOptions() ||
                algorithm_endgame_options(alg.solver) == WITNESS_ENDGAME
        ) &&
            early_stop_callback(alg.solver) === EarlyStop()
        ok, line_pts = hypersurface_line_roots(F, L)
        ok && return line_pts, 0
    end
    S = slice(F, L; seed = rand(rng, UInt32))
    res = solve(S, alg.solver, RunSettings(run; seed = rand(rng, UInt32)))
    points = [solution(pr) for pr in results(res; singularity = Singularity.NONSINGULAR)]
    lost = count(pr -> is_failed(pr) || is_singular(pr), path_results(res))
    return points, lost
end

# Each move draws its own chart and gamma from a seed off `rng`; points on a
# projective chart represent their lines, so a caller comparing moves maps them onto
# one chart.
const MoveOptions = @NamedTuple{
    coords::SubspaceCoords.T, tracker_options::TrackerOptions, endgame_options::EndgameOptions,
}


move_witness_points(
    F::System, starts::AbstractVector{<:AbstractVector}, L_start::AffineSubspace,
    L_target::AffineSubspace, rng::Random.AbstractRNG, opts::MoveOptions,
    run::RunSettings,
)::Result = solve(
    F, Continuation(starts, L_start => L_target; opts...), RunSettings(run; seed = rand(rng, UInt32)),
)

# A regular endpoint near a singular one is still a witness point, so each path is
# judged on its own endgame: at zero tolerance only an identical singular endpoint
# merges with it. Two regular paths on one point mean a path jumped: one copy is
# kept and the caller counts the other.
function arrived_points(res::Result)::Vector{Vector{ComplexF64}}
    paths = any(is_singular, path_results(res)) ?
        path_results(recluster(res; atol = 0.0, rtol = 0.0)) : path_results(res)
    R = Vector{ComplexF64}[solution(pr) for pr in paths if is_success(pr) && !is_singular(pr)]
    length(R) <= 1 && return R
    return R[first.(clusters(R))]
end


"""
    solve(F, alg::Witness; run...)

Compute a [`WitnessSet`](@ref) for `F` in the dimension (resp. codimension) the
algorithm names, by sampling a random affine linear subspace `L` and solving
`V(F) ∩ L`, or on the `subspace` the algorithm holds.

`F` may be any system input [`solve`](@ref) takes, and must be parameter-free;
fix the values first with [`fix_parameters`](@ref): the parameters are
substituted into `F` and the returned witness set stores the resulting
parameter-free `System`.

Every random choice descends from the run's `seed`, so passing the same `seed`
reproduces the same witness set regardless of the state of the global random
number generator.

# Example
```julia
@polyvar x y
F = System([x^2 + y^2 - 5])
W = solve(F, Witness(; dim = 1))   # degree 2
```
"""
function solve(
        F::SystemInput,
        alg::Witness{<:AbstractStartSystemAlgorithm},
        run::RunSettings,
    )::WitnessSet
    F = as_system(F)
    check_witness_system(F, "`Witness`")
    rng = Random.MersenneTwister(seed(run))
    # `rng` and not a fresh one from `seed`, so the chart drawn downstream is
    # independent of `L`.
    return witness_set_on_slice(F, witness_slice(F, alg, rng), rng, alg, run)
end

function variety_dimension(F::System, alg::Witness{<:Any, Int})::Int
    n = nvariables(F)
    projective = is_homogeneous(F)
    ambient = n - Int(projective)
    variety_dim = alg.dimension == DimensionSpec.CODIM ? ambient - alg.given : alg.given
    variety_dim < 0 && throw(
        ArgumentError(
            "The variety has negative dimension $variety_dim (V(F) is empty).",
        ),
    )
    variety_dim >= ambient && throw(
        ArgumentError(
            "`Witness` asks for a component of dimension $variety_dim, but the " *
                "ambient space has dimension $ambient, so its witness set is empty " *
                "unless F vanishes identically. " *
                (
                projective ?
                    "The system is homogeneous, so `dim` and `codim` are those of " *
                    "the projective variety in ℙ^$ambient, one less than the affine " *
                    "cone in its $n variables." :
                    "The system is not homogeneous, so the ambient space is the " *
                    "affine space of its $n variables."
            ),
        ),
    )
    return variety_dim
end

function witness_slice(
        F::System, alg::Witness{<:AbstractStartSystemAlgorithm, Int}, rng::Random.MersenneTwister,
    )::AffineSubspace{ComplexF64}
    n = nvariables(F)
    projective = is_homogeneous(F)
    variety_dim = variety_dimension(F, alg)
    return variety_dim == 0 ? full_subspace(n) :
        rand_subspace(rng, n; codim = variety_dim, linear = projective)
end

function witness_slice(
        F::System, alg::Witness{<:AbstractStartSystemAlgorithm, AffineSubspace{ComplexF64}},
        ::Random.MersenneTwister,
    )::AffineSubspace{ComplexF64}
    L = alg.given
    is_homogeneous(F) && !is_linear(L) && throw(
        ArgumentError(
            "the system is homogeneous, so its witness set lies on a linear " *
                "subspace, but `subspace` is affine (b ≠ 0).",
        ),
    )
    return L
end

function solve(
        F::SystemInput,
        alg::Witness{<:Monodromy},
        run::RunSettings,
    )::WitnessSet
    rng = Random.MersenneTwister(seed(run))
    solver = alg.solver
    solver_run = RunSettings(run; seed = rand(rng, UInt32))
    G = as_system(F)
    check_witness_system(G, "`Witness`")
    variety_dimension(G, alg)
    x = find_start_pair(G; seed = rand(rng, UInt32)).x
    projective = is_homogeneous(G)
    n = length(x)
    L = if alg.dimension == DimensionSpec.DIM
        rand_subspace(rng, n; codim = alg.given, linear = projective, through = x)
    else
        rand_subspace(rng, n; dim = alg.given + Int(projective), linear = projective, through = x)
    end
    result = solve(G, rebase(solver, [x], L), solver_run)
    # A target count or a callback ends a run with `SUCCESS` too, so only the trace
    # tells whether the set is complete.
    passed = statistics(result).trace_collected && trace_residual(result) < trace_tol(result)
    !is_nested(run) && !passed && @warn(
        "Monodromy stopped with $(return_code(result)) without its trace test " *
            "passing: the witness set may be incomplete."
    )
    W = WitnessSet(G, L, solutions(result); monodromy_stopped = !passed)
    return as_run_output(W, seed(run))
end

function witness_set_on_slice(
        F::System, L::AffineSubspace, rng::Random.MersenneTwister,
        alg::Witness{<:AbstractStartSystemAlgorithm}, run::RunSettings,
    )::WitnessSet
    points, lost = witness_init(F, L, rng, alg, run)
    return as_run_output(WitnessSet(F, L, points; lost_paths = lost), seed(run))
end

"""
    move_slice(W::WitnessSet, L::AffineSubspace; coords, tracker_options,
               endgame_options, run...) -> WitnessSet

Move the witness set `W` to the subspace `L` by continuation of its points from
`subspace(W)` to `L`. A point whose path fails, ends singular or ends on the
endpoint of another path is lost; the moved set keeps one copy of a shared
endpoint, adds the lost points to the `lost_paths` of its [`statistics`](@ref) and
a warning counts them. The [`inconclusive_points`](@ref) move along, and a second
warning counts those lost. An affine `L` for a projective `W` is an
`ArgumentError`.

## Options

* `coords = SubspaceCoords.AUTO`: the [`SubspaceCoords`](@ref) the paths are
  tracked in.
* `tracker_options = TrackerOptions()`, `endgame_options = EndgameOptions()`: the
  [`TrackerOptions`](@ref) and [`EndgameOptions`](@ref) of the paths.

The run keywords are those of [`solve`](@ref); the run's `seed` reproduces the move.
"""
function move_slice(
        W::WitnessSet, L::AffineSubspace;
        coords::SubspaceCoords.T = SubspaceCoords.AUTO,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(), run...,
    )::WitnessSet
    W.geometry == Geometry.PROJECTIVE && !is_linear(L) && throw(
        ArgumentError(
            "`L` is an affine subspace (b ≠ 0), but the witness set is projective, " *
                "so it moves only to a linear subspace.",
        ),
    )
    return move_slice(W, L, (; coords, tracker_options, endgame_options), RunSettings(; run...))
end

function move_slice(
        W::WitnessSet, L_in::AffineSubspace, opts::MoveOptions, run::RunSettings,
    )::WitnessSet
    L = convert(AffineSubspace{ComplexF64}, L_in)
    rng = Random.Xoshiro(seed(run))
    R = arrived_points(move_witness_points(W.F, W.R, W.L, L, rng, opts, run))
    U = isempty(W.inconclusive) ? W.inconclusive :
        arrived_points(move_witness_points(W.F, W.inconclusive, W.L, L, rng, opts, run))
    lost = degree(W) - length(R)
    lost > 0 && @warn(
        "$lost of $(degree(W)) witness point(s) did not arrive at the new " *
            "subspace as distinct nonsingular solutions: the moved witness set is " *
            "incomplete."
    )
    lost_inconclusive = length(W.inconclusive) - length(U)
    lost_inconclusive > 0 && @warn(
        "$lost_inconclusive of $(length(W.inconclusive)) inconclusive point(s) did not " *
            "arrive at the new subspace as distinct nonsingular solutions and were " *
            "dropped."
    )
    moved = WitnessSet(
        W.F, L, R;
        ambient_vars = W.ambient_vars,
        geometry = is_linear(L) ? W.geometry : Geometry.AFFINE, inconclusive = U,
        inconclusive_queries = W.inconclusive_queries, lost_paths = W.lost_paths + lost,
        monodromy_stopped = W.monodromy_stopped,
    )
    return as_run_output(moved, seed(run))
end

"""
    trace_test(W::WitnessSet; trace_opts..., run...) -> TraceTestResult

The [`trace_test`](@ref) of the witness set `W`: move its points to two parallel
translates of its subspace, as far from it as the median point norm, and compare the
three sums of points. The verdict is `COMPLETE` below `trace_tol`, `INCOMPLETE` above
`incomplete_tol` and `INCONCLUSIVE` in between, or when a point does not arrive at a
translate as a distinct nonsingular solution. `COMPLETE` means complete on the
components of `V(F)` through the points of `W`. A witness set of dimension zero is
complete. The keywords are those of [`trace_test`](@ref), and the run's `seed`
reproduces the same verdict. Throws an `ArgumentError` for a witness set without
points.
"""
function trace_test(W::WitnessSet; kwargs...)::TraceTestResult
    opts, run = trace_test_settings(; kwargs...)
    rng = Random.Xoshiro(seed(run))
    # One chart for the witness points and both translates, so the sums compare.
    chart = W.geometry == Geometry.PROJECTIVE ?
        AffineChart(randn(rng, ComplexF64, nvariables(W.F))) : AffineChart()
    return trace_test_on_slice(W.F, W.L, W.R, chart, rng, opts, run; trace_vars = W.ambient_vars)
end
