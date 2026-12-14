"""
    EndgameOptions(; options...)

Settings of the endgame that classifies a path near `t = 0`, accepted by every
algorithm as `endgame_options`.

## Options

* `endgame_start = 0.1`: the endgame runs once the homotopy parameter `t` is
  below this value. Non-negative.
* `max_endgame_steps = 2000`: steps a path may take inside the endgame.
  Non-negative.
* `max_endgame_extended_steps = 400`: steps in extended precision a path may take
  inside the endgame. Non-negative.
* `only_nonsingular = false`: skip the singular endgame.
* `at_infinity_check = true`: classify diverging paths as at infinity.
* `zero_is_at_infinity = false`: treat a coordinate tending to zero like one
  tending to infinity.
* `max_winding_number = 6`: largest winding number the singular endgame accepts.
  At least `1`.
* `val_finite_tol = 0.05`: tolerance on the valuation for a finite endpoint and a
  reliable winding number. Positive.
* `val_at_infinity_tol = 0.01`: tolerance on the valuation for marking a
  coordinate as diverging. Positive.
* `singular_max_accuracy = 1e-6`: largest accuracy, the norm of the last Newton
  update, with which a singular endpoint prediction is accepted. Positive.
* `min_cond = 1e6`: condition number a singular classification requires.
  Positive.
* `min_cond_growth = 1e4`: factor by which the condition number must grow to
  confirm a diverging path; a condition number above `max(1e8, min_cond)` confirms
  it too. Non-negative.
* `max_coord_growth = 100`: cap on the factor by which a coordinate must grow, from
  the moment it is marked as diverging, before the path is declared at infinity. A
  coordinate of valuation `v` must grow by `256^(-v)`, at least `20`;
  `max_coord_growth` bounds that demand from above, the floor of `20` included.
  Non-negative.
* `singular_cond = 1/eps()`: an endpoint whose condition number exceeds this is
  singular. Positive. When it exceeds `1e8` at an endpoint the endgame has not
  already found singular, the condition number is measured again at the endpoint
  refined in double-double precision, where an exactly singular Jacobian is
  separated from an ill-conditioned regular one. There a multiple root is told from
  a regular one by two Newton steps with the double-double Jacobian, which converge
  quadratically only to a regular root. It is `Inf` when the refinement does not
  converge or Newton does not converge quadratically. A custom homotopy keeps the
  double-precision condition number. A `NaN` condition number or accuracy makes the
  endpoint singular.
* `singular_accuracy = 1e-12`: an endpoint whose accuracy, the norm of the last
  Newton update, exceeds this is singular. Positive. An endpoint refined in
  double-double for its condition number takes the refined point, and the last
  Newton update there as its accuracy.
* `max_residual = 1e-3`: maximum relative residual at `t = 0` accepted for an
  endpoint. A regular endpoint exceeding this is at infinity when
  `at_infinity_check` is true, and otherwise fails with an accuracy limit.
  Positive.
* `refine_steps = 3`: Newton steps in extended precision at the endpoint, after a
  first one that always runs when `extended_precision` is enabled. Non-negative.
  An endpoint the singular endgame predicted with winding number one is refined
  until Newton converges, in at most 12 steps.
* `λ = 0.25`: factor by which the singular endgame shrinks `t` per sample.
  In `(0, 1)`.

An invalid value throws an `ArgumentError`.
"""
struct EndgameOptions
    endgame_start::Float64
    max_endgame_steps::Int
    max_endgame_extended_steps::Int
    only_nonsingular::Bool
    at_infinity_check::Bool
    zero_is_at_infinity::Bool
    max_winding_number::Int
    val_finite_tol::Float64
    val_at_infinity_tol::Float64
    singular_max_accuracy::Float64
    min_cond::Float64
    min_cond_growth::Float64
    max_coord_growth::Float64
    singular_cond::Float64
    singular_accuracy::Float64
    max_residual::Float64
    refine_steps::Int
    λ::Float64
end

function EndgameOptions(;
        endgame_start::Real = 0.1,
        max_endgame_steps::Int = 2000,
        max_endgame_extended_steps::Int = 400,
        only_nonsingular::Bool = false,
        at_infinity_check::Bool = true,
        zero_is_at_infinity::Bool = false,
        max_winding_number::Int = 6,
        val_finite_tol::Real = 0.05,
        val_at_infinity_tol::Real = 0.01,
        singular_max_accuracy::Real = 1.0e-6,
        min_cond::Real = 1.0e6,
        min_cond_growth::Real = 1.0e4,
        max_coord_growth::Real = 100.0,
        # Double precision refines no regular root conditioned worse than `1/eps`.
        singular_cond::Real = inv(eps(Float64)),
        singular_accuracy::Real = 1.0e-12,
        max_residual::Real = 1.0e-3,
        refine_steps::Int = 3,
        λ::Real = 0.25,
    )::EndgameOptions
    check_option(endgame_start >= 0, :endgame_start, endgame_start, "non-negative")
    check_option(
        max_endgame_steps >= 0, :max_endgame_steps, max_endgame_steps, "non-negative",
    )
    check_option(
        max_endgame_extended_steps >= 0, :max_endgame_extended_steps,
        max_endgame_extended_steps, "non-negative",
    )
    check_option(
        max_winding_number >= 1, :max_winding_number, max_winding_number, "at least 1",
    )
    check_option(val_finite_tol > 0, :val_finite_tol, val_finite_tol, "positive")
    check_option(
        val_at_infinity_tol > 0, :val_at_infinity_tol, val_at_infinity_tol, "positive",
    )
    check_option(
        singular_max_accuracy > 0, :singular_max_accuracy, singular_max_accuracy,
        "positive",
    )
    check_option(min_cond > 0, :min_cond, min_cond, "positive")
    check_option(min_cond_growth >= 0, :min_cond_growth, min_cond_growth, "non-negative")
    check_option(
        max_coord_growth >= 0, :max_coord_growth, max_coord_growth, "non-negative",
    )
    check_option(singular_cond > 0, :singular_cond, singular_cond, "positive")
    check_option(singular_accuracy > 0, :singular_accuracy, singular_accuracy, "positive")
    check_option(max_residual > 0, :max_residual, max_residual, "positive")
    check_option(refine_steps >= 0, :refine_steps, refine_steps, "non-negative")
    check_option(0 < λ < 1, :λ, λ, "in (0, 1)")
    return EndgameOptions(
        endgame_start, max_endgame_steps, max_endgame_extended_steps,
        only_nonsingular, at_infinity_check, zero_is_at_infinity, max_winding_number,
        val_finite_tol, val_at_infinity_tol, singular_max_accuracy, min_cond,
        min_cond_growth, max_coord_growth, singular_cond, singular_accuracy,
        max_residual, refine_steps, λ,
    )
end

Base.show(io::IO, o::EndgameOptions) = show_call(io, o, EndgameOptions())

"""
    EndgameCode.T

How [`track!`](@ref) on an [`EndgameTracker`](@ref) stopped: `SUCCESS` when the
path reached its target, `AT_INFINITY` or `AT_ZERO` for a path classified as
diverging, `TRACKING` while it is under way, and a `TERMINATED_*` value naming
the reason of a failure.
"""
@enumx EndgameCode::Int8 begin
    TRACKING
    SUCCESS
    AT_INFINITY
    AT_ZERO
    TERMINATED_MAX_STEPS
    TERMINATED_MAX_EXTENDED_STEPS
    TERMINATED_MAX_WINDING_NUMBER
    TERMINATED_ACCURACY_LIMIT
    TERMINATED_INVALID_STARTVALUE
    TERMINATED_INVALID_STARTVALUE_SINGULAR_JACOBIAN
    TERMINATED_STEP_SIZE_TOO_SMALL
end

mutable struct EndgameState
    code::EndgameCode.T
    target::ComplexF64
    in_endgame::Bool
    in_singular_endgame::Bool
    winding_number::Int
    const solution::FSVec{ComplexF64}
    accuracy::Float64
    cond::Float64
    singular::Bool
    # Set once Newton from the tracker's point reached a regular root whose γ-theorem
    # ball does not hold the point: the path is in a cluster of regular roots.
    cluster::Bool
    steps_eg::Int
    ext_steps_eg_start::Int
    # (prev_prev, prev): whether the tracker proposed a step reaching t = 0, which gates
    # singular endgame entry for m = 1 paths.
    jump_to_zero_attempted::Tuple{Bool, Bool}
    # Largest t from which a jump to t = 0 may land inside the endpoint's Smale γ-ball;
    # lowered whenever `landed_on_path` rejects a premature jump.
    max_jump_to_zero_t::Float64
    const at_inf_starts::FSVec{Float64}
    const at_inf_abs_coords::FSVec{Float64}
    const at_inf_conds::FSVec{Float64}
    const at_inf_finite_scale::FSVec{Float64}
    const at_inf_active::Vector{Bool}
    const samples::Vector{TaylorVector{2, ComplexF64}}
    const sample_times::FSVec{Float64}
    const sample_conds::FSVec{Float64}
    singular_steps::Int
    const prediction::FSVec{ComplexF64}
    # Per coordinate, whether the prediction's limit is zero.
    const limit_is_zero::Vector{Bool}
    # Best singular prediction handed back to the tracker, so a later regular
    # endpoint cannot replace it with a worse one.
    const best_singular::FSVec{ComplexF64}
    best_singular_accuracy::Float64
    best_singular_winding::Int
    # Endgame condition numbers scale columns only: Skeel row scaling would erase the row
    # norm spread that a path running to infinity leaves behind.
    const col_scaling::FSVec{Float64}
    endpoint_linearized::Bool
end

function EndgameState(n::Int)
    return EndgameState(
        EndgameCode.TRACKING,
        zero(ComplexF64),
        false, false, 0,
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        NaN, 1.0, false, false,
        0, typemax(Int),
        (false, false),
        Inf,
        FSVec{Float64}(fill(NaN, n)),
        FSVec{Float64}(fill(NaN, n)),
        FSVec{Float64}(fill(NaN, n)),
        FSVec{Float64}(zeros(n)),
        fill(false, n),
        [TaylorVector{2, ComplexF64}(n) for _ in 1:3],
        FSVec{Float64}(zeros(3)),
        FSVec{Float64}(zeros(3)),
        0,
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        fill(false, n),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        Inf, 0,
        FSVec{Float64}(zeros(n)),
        false,
    )
end

struct PrecisionBuffers
    x::FSVec{ComplexDF64}
    y::FSVec{ComplexDF64}
    u::FSVec{ComplexDF64}
    r::FSVec{ComplexF64}
    δ::FSVec{ComplexF64}
    J::FSMat{ComplexDF64}
    col::FSVec{ComplexDF64}
    row_sums::FSVec{Float64}
    piv::Vector{Int}
    rdiag::FSVec{ComplexDF64}
    β::FSVec{DoubleF64}
end

PrecisionBuffers(m::Int, n::Int) = PrecisionBuffers(
    FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, m)),
    FSVec{ComplexF64}(zeros(ComplexF64, m)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSMat{ComplexDF64}(zeros(ComplexDF64, m, n)),
    FSVec{ComplexDF64}(zeros(ComplexDF64, max(m, n))),
    FSVec{Float64}(zeros(max(m, n))),
    zeros(Int, n),
    FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
    FSVec{DoubleF64}(zeros(DoubleF64, n)),
)

# The start of the inverse iteration for the near-null direction has entries on the unit
# circle with phases advancing by the golden angle, which never repeat or line up with
# any structure of the system. It is fixed, so serial and parallel runs probe alike.
const GOLDEN_ANGLE = π * (3 - sqrt(5))

struct AlphaTestBuffers
    rounded_residual::FSVec{ComplexF64}
    root::FSVec{ComplexF64}
    direction::FSVec{ComplexF64}
    shifted::FSVec{ComplexF64}
    shifted_jacobian::FSMat{ComplexF64}
    previous::FSVec{ComplexF64}
    golden_phases::FSVec{ComplexF64}
    row_norms2::FSVec{Float64}
end

AlphaTestBuffers(m::Int, n::Int) = AlphaTestBuffers(
    FSVec{ComplexF64}(zeros(ComplexF64, m)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSMat{ComplexF64}(zeros(ComplexF64, m, n)),
    FSVec{ComplexF64}(zeros(ComplexF64, n)),
    FSVec{ComplexF64}([cis(GOLDEN_ANGLE * i) for i in 1:m]),
    FSVec{Float64}(zeros(Float64, m)),
)

"""
    EndgameTracker(H; options = EndgameOptions(), tracker_options = TrackerOptions())
    EndgameTracker(tracker::Tracker; options = EndgameOptions())

A [`Tracker`](@ref) for the paths of `H` followed by the endgame near `t = 0`,
which classifies each path as regular, singular or diverging and recovers the
endpoints of singular paths. `H` is an [`AbstractHomotopy`](@ref) or a
parameter-free [`Homotopy`](@ref); `options` are the [`EndgameOptions`](@ref)
and `tracker_options` the [`TrackerOptions`](@ref) of the tracker it builds.

Track a path with [`track`](@ref) or [`track!`](@ref). An endgame tracker owns
mutable buffers, so concurrent tasks each need their own.
"""
struct EndgameTracker
    tracker::Tracker
    state::EndgameState
    val::Valuation
    options::EndgameOptions
    precision::PrecisionBuffers
    alpha::AlphaTestBuffers
end

function EndgameTracker(
        tracker::Tracker; options::EndgameOptions = EndgameOptions(),
    )::EndgameTracker
    m, n = size(tracker.state.jacobian.workspace)
    return EndgameTracker(
        tracker, EndgameState(n), Valuation(n), options, PrecisionBuffers(m, n),
        AlphaTestBuffers(m, n),
    )
end

EndgameTracker(
    H::HomotopyLike;
    options::EndgameOptions = EndgameOptions(),
    tracker_options::TrackerOptions = TrackerOptions(),
)::EndgameTracker = endgame_tracker(as_homotopy(H), tracker_options, options)

"""
    endgame_tracker(H::AbstractHomotopy, tracker_options::TrackerOptions, endgame_options::EndgameOptions) -> EndgameTracker

Construct an [`EndgameTracker`](@ref) wrapping `H` with the given tracker and endgame options.
"""
function endgame_tracker(
        H::AbstractHomotopy, tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )::EndgameTracker
    return EndgameTracker(
        Tracker(HomotopyEvaluator(H); options = tracker_options);
        options = endgame_options,
    )
end
