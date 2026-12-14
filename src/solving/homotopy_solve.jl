function check_start_target(G::CloneableSystem, F::CloneableSystem)::Nothing
    check_parameter_free(G, "`Continuation(starts, G)`")
    check_parameter_free(F, "`Continuation(starts, G)`")
    size(G) == size(F) || throw(
        ArgumentError(
            "the start system has size $(size(G)), but the target system has size " *
                "$(size(F)); a homotopy needs both to agree.",
        ),
    )
    is_homogeneous(G) == is_homogeneous(F) || throw(
        ArgumentError(
            "the target system is $(is_homogeneous(F) ? "" : "not ")homogeneous and " *
                "the start system is $(is_homogeneous(G) ? "" : "not ")homogeneous; a " *
                "homotopy between them would be tracked in the wrong coordinates.",
        ),
    )
    if is_homogeneous(F)
        check_projective_determined(F, "`Continuation(starts, G)`")
    else
        check_square_or_overdetermined(F)
    end
    return nothing
end

function check_start_length(points::Vector{Vector{ComplexF64}}, n::Int)::Nothing
    for x in points
        length(x) == n || throw(
            ArgumentError(
                "a start solution has length $(length(x)), but $n variable(s) are " *
                    "tracked.",
            ),
        )
    end
    return nothing
end

function solve_cache(
        F::CloneableSystem, alg::Continuation{<:StartSystemEnd}, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    G = alg.ends.system
    check_start_target(G, F)

    rng = Random.MersenneTwister(run.seed)
    γ = random_gamma(rng)
    chart = is_homogeneous(F) ? random_affine_chart(rng, F) : ComplexF64[]

    points = tracked_starts(alg)
    check_start_length(points, nvariables(F))
    isempty(chart) || place_on_chart!(points, chart)

    plan = TrackingPlan(
        StartTargetRoute(G, F, chart, γ), points, projective_groups(F, chart), alg.common, run,
    )
    return SolveCache(run, plan, alg)
end

place_on_chart!(::Vector{Vector{ComplexF64}}, ::AbstractHomotopy)::Nothing = nothing

place_on_chart!(
    points::Vector{Vector{ComplexF64}}, H::AffineChartHomotopy,
)::Nothing = place_on_chart!(points, H.chart)

place_on_chart!(
    points::Vector{Vector{ComplexF64}}, H::FixedParameterHomotopy,
)::Nothing = place_on_chart!(points, H.homotopy)

function place_on_chart!(
        points::Vector{Vector{ComplexF64}}, chart::Vector{ComplexF64},
    )::Nothing
    for x in points
        on_chart!(x, chart)
    end
    return nothing
end

function solve_cache(
        H::AbstractHomotopy, alg::Continuation{HomotopyEnds}, run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    m, n = size(H)
    m >= n || throw(
        ArgumentError(
            "the homotopy has $m equation(s) in $n variables. The solution set is " *
                "positive-dimensional; only square or overdetermined homotopies with " *
                "finitely many solutions are supported.",
        ),
    )
    route = homotopy_route(run.executor, H)
    points = tracked_starts(alg)
    check_start_length(points, n)
    place_on_chart!(points, H)
    plan = TrackingPlan(route, points, projective_groups(H), alg.common, run)
    return SolveCache(run, plan, alg)
end

solve_cache(
    H::Homotopy, alg::Continuation{HomotopyEnds}, run::RunSettings{E},
) where {E <: AbstractExecutor} = solve_cache(as_homotopy(H), alg, run)

function solve_cache(::HomotopyLike, ::Continuation, ::RunSettings)
    throw(
        ArgumentError(
            "A homotopy carries both ends of its path, so it is tracked with " *
                "`Continuation(starts)`, without ends.",
        ),
    )
end

homotopy_route(::SerialExecutor, H::AbstractHomotopy)::CustomHomotopyRoute =
    CustomHomotopyRoute(SharedHomotopyFactory(H))

function homotopy_route(::AbstractExecutor, H::AbstractHomotopy)::CustomHomotopyRoute
    clone_homotopy(H)   # a homotopy that cannot be rebuilt fails here, not in a task
    return CustomHomotopyRoute(ClonedHomotopyFactory(H))
end
