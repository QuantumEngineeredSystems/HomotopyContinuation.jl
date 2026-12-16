"""
    TotalDegree(; early_stop_callback, excess_residual_tol, options...)

Algorithm that constructs a total-degree (Bezout) start system.
The number of paths tracked is prod(degrees), the Bezout bound.

## Options

* `early_stop_callback`: called with each successful [`PathResult`](@ref); returning
  `true` stops the run. Stops nothing by default.
* `excess_residual_tol = 0.0`: bound on `‖F(x)‖∞` (measured on the equations
  [`evaluate`](@ref) gives; divide by [`equation_scales`](@ref) to express it
  in normalized units) at which an endpoint of an overdetermined system solving
  only the squared-up system is still reported as a solution rather than an
  excess solution. Non-negative; `0.0` performs a strict check.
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
struct TotalDegree <: AbstractStartSystemAlgorithm
    common::CommonOptions
    early_stop::EarlyStop
    excess_residual_tol::Float64
end

TotalDegree(;
    early_stop_callback::F = EarlyStop(),
    excess_residual_tol::Real = 0.0,
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
) where {F} = TotalDegree(
    CommonOptions(tracker_options, endgame_options),
    EarlyStop(early_stop_callback),
    checked_excess_residual_tol(excess_residual_tol),
)

algorithm_tracker_options(alg::TotalDegree)::TrackerOptions = alg.common.tracker_options
algorithm_endgame_options(alg::TotalDegree)::EndgameOptions = alg.common.endgame_options
early_stop_callback(alg::TotalDegree)::EarlyStop = alg.early_stop

@inline sanitize_equation_scale(s::Float64)::Float64 =
    (s > 0.0 && isfinite(s)) ? s : 1.0

# Match `sᵢ (xᵢ^dᵢ - 1)` to the leading degree-`dᵢ` scale `s_top = max_{|α|=dᵢ} |c_{i,α}|`,
# floored at `1e-6 * s_max` (`s_max = max_α |c_{i,α}|`) so `Gᵢ` is never swamped by a
# constant term near `t = 1`. Homogeneous of degree 1 under equation rescaling `Fᵢ ↦ λᵢ Fᵢ`,
# while affine shifts `x ↦ x - a` do not inflate `sᵢ` by `a^dᵢ`.
@inline function combine_top_max_scale(s_top::Float64, s_max::Float64)::Float64
    return sanitize_equation_scale(max(s_top, 1.0e-6 * s_max))
end

function total_degree_scales(F::System)::Vector{Float64}
    polys = expressions(F)
    degs = degrees(F)
    scales = Vector{Float64}(undef, length(polys))
    vars = variables(F)
    if nparameters(F) == 0 && all(p -> is_polynomial(p, vars), polys)
        supports, coeffs = support_coefficients(F)
        @inbounds for i in eachindex(degs, supports, coeffs, scales)
            Ai = supports[i]
            ci = coeffs[i]
            di = degs[i]
            nvars, nterms = size(Ai)
            s_top = 0.0
            s_max = 0.0
            for j in 1:nterms
                a = fast_abs(ci[j])
                s_max = max(s_max, a)
                d = 0
                for k in 1:nvars
                    d += Int(Ai[k, j])
                end
                if d == di
                    s_top = max(s_top, a)
                end
            end
            scales[i] = combine_top_max_scale(s_top, s_max)
        end
    else
        @inbounds for i in eachindex(polys, scales)
            scales[i] = sanitize_equation_scale(expression_scale(polys[i]))
        end
    end
    return scales
end

function total_degree_scales(S::SlicedSystem)::Vector{Float64}
    base = total_degree_scales(S.system)
    E = extrinsic(S.subspace)
    A, b = E.A, E.b
    k = size(A, 1)
    ncharts = length(S.chart)
    scales = Vector{Float64}(undef, length(base) + k + ncharts)
    copyto!(scales, 1, base, 1, length(base))
    m = length(base)
    @inbounds for i in 1:k
        s_top = 0.0
        for j in axes(A, 2)
            s_top = max(s_top, fast_abs(A[i, j]))
        end
        scales[m + i] = combine_top_max_scale(s_top, max(s_top, abs(b[i])))
    end
    @inbounds for r in 1:ncharts
        s_top = 0.0
        for c in S.chart.normals[r]
            s_top = max(s_top, fast_abs(c))
        end
        scales[m + k + r] = combine_top_max_scale(s_top, max(s_top, 1.0))
    end
    return scales
end

total_degree_scales(C::CompositionSystem)::Vector{Float64} = ones(Float64, size(C)[1])
total_degree_scales(F::FixedParameterSystem)::Vector{Float64} = ones(Float64, size(F)[1])

function randomized_scales(
        scales::Vector{Float64}, A::FSMat{ComplexF64}, perm::Vector{Int},
    )::Vector{Float64}
    n = size(A, 1)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        s = scales[perm[i]]
        for j in axes(A, 2)
            s += fast_abs(A[i, j]) * scales[perm[n + j]]
        end
        out[i] = sanitize_equation_scale(s)
    end
    return out
end

function total_degree_startsystem(
        degrees::Vector{Int},
        scales::Vector{Float64} = ones(Float64, length(degrees)),
    )::TotalDegreeStartSystem
    return TotalDegreeStartSystem(copy(degrees), scales)
end

function total_degree_startevaluator(
        degrees::Vector{Int},
        scales::Vector{Float64} = ones(Float64, length(degrees)),
    )::SystemEvaluator
    return SystemEvaluator(total_degree_startsystem(degrees, scales))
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
