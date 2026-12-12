# Trace test (del Campo & Rodriguez 2017; Leykin, Rodriguez & Sottile 2018).

function build_verification_system(
        polys::AbstractVector{Expression},
        x::AbstractVector{Expression}, p::AbstractVector{Expression}, n::Int, m::Int,
    )::System
    taken = Expression[x; p]
    fresh(name)::Expression = (w = unique_variable(name, taken, Expression[]); push!(taken, w); w)

    t = fresh(:t)
    λ = fresh(:λ)
    v = Expression[fresh(Symbol("v", map_subscripts(i))) for i in 1:m]
    a = Expression[fresh(Symbol("a", map_subscripts(i))) for i in 1:n]

    exprs = Expression[subs(f, p => p .+ λ .* v) for f in polys]
    push!(exprs, (sum(a .* x) - 1) * λ + t)
    return System(
        exprs; variables = Expression[x; λ], parameters = Expression[t; p; v; a],
    )
end

# Unreachable: the auxiliary system always has vector parameters.
function zero_first_parameter_sampler(
        rng::Random.AbstractRNG, pp::AbstractVector,
    )::Vector{ComplexF64}
    return [0.0 + 0.0im; randn(rng, ComplexF64, length(pp) - 1)]
end

function zero_first_parameter_sampler(::Random.AbstractRNG, ::LinearSubspace)
    throw(ArgumentError("the completeness verification sampler only supports vector parameters"))
end

"""
    TraceTest(; trace_test_tol = 1e-14, max_loops_no_progress = 5, options...)

The trace test [`verify_solution_completeness`](@ref) runs to decide whether a set
of solutions is the whole fiber.

## Options

* `trace_test_tol = 1e-14`: the solutions are complete when the relative third
  singular value of the trace matrix is below this tolerance. Positive. It is far
  tighter than the `trace_test_tol` that stops a [`Monodromy`](@ref) run, since a
  set short of one solution can leave a trace residual of order `1e-10`.
* `max_loops_no_progress = 5`: the auxiliary monodromy run that computes witnesses
  on the second component stops after this many loop generations in a row found
  no new witness. Non-negative.
* `options...`: the keywords `tracker_options` and `endgame_options`. `tracker_options` apply to
  every path, `endgame_options` to the two trace parameter homotopies (the
  auxiliary monodromy run uses the endgame of [`Monodromy`](@ref)). The run's
  `seed` and `show_progress` apply to the whole verification.
"""
struct TraceTest <: AbstractAlgorithm
    common::CommonOptions
    trace_test_tol::Float64
    max_loops_no_progress::Int
end

function TraceTest(;
        trace_test_tol::Real = 1.0e-14,
        max_loops_no_progress::Int = 5,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )
    check_option(trace_test_tol > 0, :trace_test_tol, trace_test_tol, "positive")
    check_option(
        max_loops_no_progress >= 0, :max_loops_no_progress, max_loops_no_progress,
        "non-negative",
    )
    return TraceTest(
        CommonOptions(tracker_options, endgame_options),
        Float64(trace_test_tol), max_loops_no_progress,
    )
end

"""
    verify_solution_completeness(F::System, R::MonodromyResult, alg = TraceTest(); run...)
    verify_solution_completeness(F::System, sols, p, alg = TraceTest(); run...)

Verify that a monodromy computation found all solutions of the polynomial
system `F(x; p) = 0` on the fiber over the parameters `p` using the trace
test. The correctness of this verification procedure requires that the
parametrized family is irreducible and that the given solutions are correct.

The algorithm constructs the augmented system
`[F(x, p + λv); (Σᵢ aᵢxᵢ - 1)λ + t]` in the variables `[x; λ]` with
parameters `[t; p; v; a]`, computes additional witnesses on the `λ ≠ 0`
component via monodromy (with the first parameter `t` fixed to zero), and
then performs two parameter homotopies moving `t` along a random complex
direction. The combined witness set is complete if and only if the traces of
the three witness sets are colinear; the deviation from colinearity is
measured by the relative third singular value of the trace matrix and
compared against the `trace_test_tol` of the [`TraceTest`](@ref) `alg`, which
supplies every other setting as well.

Returns a [`Completeness`](@ref) verdict: `COMPLETE`, `INCOMPLETE`, or
`INCONCLUSIVE` when a parameter homotopy lost solutions or the auxiliary monodromy
run failed, so no verdict is possible.
"""
verify_solution_completeness(F::System, args...; run...)::Completeness.T =
    verify_solution_completeness(F, args..., RunSettings(; run...))

verify_solution_completeness(
    F::System, R::MonodromyResult, run::RunSettings,
)::Completeness.T = verify_solution_completeness(F, R, TraceTest(), run)

verify_solution_completeness(
    F::System, sols::AbstractVector{<:AbstractVector}, q::AbstractVector,
    run::RunSettings,
)::Completeness.T = verify_solution_completeness(F, sols, q, TraceTest(), run)

function verify_solution_completeness(
        F::System,
        mres::MonodromyResult,
        alg::TraceTest,
        run::RunSettings{E},
    )::Completeness.T where {E <: AbstractExecutor}
    return verify_solution_completeness(
        F, solutions(mres), Vector(base_point(mres)), alg, run,
    )
end

"""
    Completeness

Verdict of [`verify_solution_completeness`](@ref).

- `COMPLETE`: the given solutions are all of them.
- `INCOMPLETE`: a further solution exists.
- `INCONCLUSIVE`: a solution was lost during a parameter homotopy, or the
  auxiliary monodromy run failed, so the check could not decide.
"""
@enumx Completeness::Int8 begin
    COMPLETE
    INCOMPLETE
    INCONCLUSIVE
end

function verify_solution_completeness(
        F::System,
        sols::AbstractVector{<:AbstractVector},
        q::AbstractVector,
        alg::TraceTest,
        run::RunSettings{E},
    )::Completeness.T where {E <: AbstractExecutor}
    endgame_options = algorithm_endgame_options(alg)
    show_progress = run.show_progress
    tracker_options = algorithm_tracker_options(alg)
    n = nvariables(F)
    m = nparameters(F)

    verify_system = build_verification_system(
        F.polys, collect(F.variables), collect(F.parameters), n, m,
    )

    # t = 0 and λ ≠ 0 keep the monodromy run on a different irreducible component.
    if show_progress
        @info "Compute additional witnesses for completeness check..."
    end

    rng = Random.MersenneTwister(run.seed)
    q0 = convert(Vector{ComplexF64}, q)

    qq = randn(rng, ComplexF64, m)
    qq_res = solve(
        F, Continuation(sols[1:min(n, length(sols))], q0 => qq; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    if nsolutions(qq_res) != min(n, length(sols))
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return Completeness.INCONCLUSIVE
    end
    a0 = reduce(vcat, transpose.(solutions(qq_res))) \ ones(nsolutions(qq_res))
    Y = map(s -> [s; 1], solutions(qq_res))
    base_params = [q0; qq .- q0; a0]

    additional_mres = solve(
        verify_system,
        Monodromy(
            Y, [0.0; base_params];
            parameter_sampler = zero_first_parameter_sampler, tracker_options,
            max_loops_no_progress = alg.max_loops_no_progress,
        ),
        with_seed(run, rand(rng, UInt32)),
    )
    # The run ends on its no-progress bound; any other stop leaves the witnesses
    # on the second component unknown.
    return_code(additional_mres) in (MonodromyCode.SUCCESS, MonodromyCode.HEURISTIC_STOP) || begin
        show_progress && @warn "The auxiliary monodromy run failed. Abort."
        return Completeness.INCONCLUSIVE
    end
    additional_sols = solutions(additional_mres)
    if show_progress
        @info additional_mres
        @info "Computed $(length(additional_sols)) additional witnesses"
        @info "Compute trace using two parameter homotopies..."
    end

    S = [map(s -> [s; 0], sols); additional_sols]
    γ = randn(rng, ComplexF64)
    res1 = solve(
        verify_system,
        Continuation(S, [0.0; base_params] => [0.5 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    S1 = solutions(res1)
    if length(S1) != length(S)
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return Completeness.INCONCLUSIVE
    end

    res2 = solve(
        verify_system,
        Continuation(S1, [0.5 * γ; base_params] => [1.0 * γ; base_params]; tracker_options, endgame_options),
        RunSettings(; executor = SerialExecutor(), seed = rand(rng, UInt32), show_progress),
    )
    S2 = solutions(res2)
    if length(S2) != length(S)
        show_progress && @warn "Lost solution during parameter homotopy. Abort."
        return Completeness.INCONCLUSIVE
    end

    trace_norm = trace_colinearity(ComplexF64[sum(S) sum(S1) sum(S2); 1 1 1])

    if show_progress
        @info "Norm of trace: $trace_norm"
    end

    return trace_norm < alg.trace_test_tol ? Completeness.COMPLETE : Completeness.INCOMPLETE
end
