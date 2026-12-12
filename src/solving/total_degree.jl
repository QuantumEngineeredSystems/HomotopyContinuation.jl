"""
    TotalDegree(; early_stop_callback, excess_residual_tol, options...)

Algorithm that constructs a total-degree (Bezout) start system.
The number of paths tracked is prod(degrees), the Bezout bound.

## Options

* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `excess_residual_tol = 0.0`: see [`excess_residual_tol`](@ref). Non-negative.
* `options...`: the keywords `tracker_options` and `endgame_options`.

# Examples
```julia
@polyvar x y
F = System([x^2 + y - 1, x*y - 2])
result = solve(F, TotalDegree())

# With an explicit seed for reproducibility
result = solve(F, TotalDegree(); seed = 42)

# Tune tracker options
result = solve(F, TotalDegree(; tracker_options = TrackerOptions(; max_steps = 500)))
```
"""
struct TotalDegree <: AbstractAlgorithm
    common::CommonOptions
    early_stop::EarlyStop
    excess_residual_tol::Float64
end

TotalDegree(;
    early_stop_callback = never_stop,
    excess_residual_tol::Real = 0.0,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
) = TotalDegree(
    CommonOptions(tracker_options, endgame_options),
    to_early_stop(early_stop_callback),
    checked_excess_residual_tol(excess_residual_tol),
)

early_stop_callback(alg::TotalDegree)::EarlyStop = alg.early_stop

excess_residual_tol(alg::TotalDegree)::Float64 = alg.excess_residual_tol

function total_degree_startsystem(degrees::Vector{Int})::TotalDegreeStartSystem
    return TotalDegreeStartSystem(copy(degrees))
end

function total_degree_startevaluator(degrees::Vector{Int})::SystemEvaluator
    return SystemEvaluator(total_degree_startsystem(degrees))
end

function bezout_number(degrees::Vector{Int})::Int
    npaths = 1
    for d in degrees
        npaths = try
            Base.checked_mul(npaths, d)
        catch e
            e isa OverflowError || rethrow()
            throw(
                ArgumentError(
                    "the total degree $(join(degrees, " × ")) overflows `Int`, so " *
                        "its paths cannot be tracked; use `Polyhedral()` or " *
                        "`variable_groups` for a smaller start system.",
                ),
            )
        end
    end
    return npaths
end

"""
    total_degree_start_solutions(degrees) -> Vector{Vector{ComplexF64}}

The `prod(degrees)` solutions of the total-degree start system
`[xᵢ^dᵢ - 1 for (i, dᵢ) in enumerate(degrees)]`, in the order
[`solve`](@ref) tracks them. Throws an `ArgumentError` when that number does not
fit in an `Int`.

```julia
total_degree_start_solutions([2, 2])   # the four points (±1, ±1)
```
"""
function total_degree_start_solutions(degrees::Vector{Int})::Vector{Vector{ComplexF64}}
    n = length(degrees)
    npaths = bezout_number(degrees)
    result = Vector{Vector{ComplexF64}}(undef, npaths)
    for path_index in 0:(npaths - 1)
        quotient = path_index
        solution = Vector{ComplexF64}(undef, n)
        @inbounds for variable_index in 1:n
            degree = degrees[variable_index]
            root_index, quotient = divrem(quotient, degree)
            solution[variable_index] = cis(2π * quotient / degree)
            quotient = root_index
        end
        result[path_index + 1] = solution
    end
    return result
end
