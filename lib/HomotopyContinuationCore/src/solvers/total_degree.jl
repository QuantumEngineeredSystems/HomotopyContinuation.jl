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

function total_degree_scales_from_supports(
        degs::Vector{Int}, supports::Vector{Matrix{Int32}}, coeffs::Vector{Vector{ComplexF64}},
    )::Vector{Float64}
    scales = Vector{Float64}(undef, length(degs))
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
    return scales
end

# Estimate per-equation leading degree-`dᵢ` scale and overall magnitude directly via the
# lowered evaluator without forcing symbolic monomial expansion of factored DAGs.
function total_degree_scales_from_evaluator(
        F::System, degs::Vector{Int},
    )::Vector{Float64}
    m, n = size(F)
    scales = Vector{Float64}(undef, m)
    m == 0 && return scales
    ev = system_evaluator(F)
    x = FSVec{ComplexF64}(zeros(ComplexF64, n))
    p = FSVec{ComplexF64}(ComplexF64[])
    u = FSVec{ComplexF64}(zeros(ComplexF64, m))
    s_max = zeros(Float64, m)
    s_top = zeros(Float64, m)
    max_deg = maximum(degs; init = 1)
    log2_R = clamp(200.0 / max(1, max_deg), 1.0e-6, 40.0)
    R = exp2(log2_R)
    inv_R_deg = Float64[d > 0 ? exp2(-d * log2_R) : 1.0 for d in degs]
    nsamples = 4
    rng = Random.Xoshiro(0x6c8e9cf570932bd5)
    @inbounds for _ in 1:nsamples
        for j in 1:n
            x[j] = cispi(2.0 * rand(rng))
        end
        evaluate!(u, ev, x, p)
        for i in 1:m
            v = abs(u[i])
            isfinite(v) && (s_max[i] = max(s_max[i], v))
        end
        for j in 1:n
            x[j] *= R
        end
        evaluate!(u, ev, x, p)
        for i in 1:m
            v = abs(u[i]) * inv_R_deg[i]
            isfinite(v) && (s_top[i] = max(s_top[i], v))
        end
    end
    @inbounds for i in 1:m
        st = s_top[i] > 0.0 ? s_top[i] : s_max[i]
        sm = s_max[i] > 0.0 ? s_max[i] : st
        scales[i] = st > 0.0 ? combine_top_max_scale(st, sm) :
            sanitize_equation_scale(expression_scale(F.polys[i]))
    end
    return scales
end

function total_degree_scales(F::System)::Vector{Float64}
    polys = expressions(F)
    degs = degrees(F)
    vars = variables(F)
    if nparameters(F) == 0 && all(p -> is_polynomial(p, vars), polys)
        if is_installed(F._support_coefficients) ||
                (maximum(degs; init = 0) <= 3 && length(vars) <= 20)
            supports, coeffs = support_coefficients(F)
            return total_degree_scales_from_supports(degs, supports, coeffs)
        end
        return total_degree_scales_from_evaluator(F, degs)
    end
    scales = Vector{Float64}(undef, length(polys))
    @inbounds for i in eachindex(polys, scales)
        scales[i] = sanitize_equation_scale(expression_scale(polys[i]))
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

function degree_roots_table(degrees::Vector{Int})::Vector{Vector{ComplexF64}}
    return Vector{ComplexF64}[
        ComplexF64[cis(2π * k / d) for k in 0:(d - 1)] for d in degrees
    ]
end

# Lazy start-solution container for total-degree solves so `HC.init` and early-stopped
# runs avoid materializing `prod(degrees)` vectors upfront, while wrapping explicit
# multi-homogeneous starts in the same concrete type so `solve_cache` stays type-stable.
struct TotalDegreeStarts <: AbstractVector{Vector{ComplexF64}}
    degrees::Vector{Int}
    roots::Vector{Vector{ComplexF64}}
    explicit::Vector{Vector{ComplexF64}}
    npaths::Int
end

function TotalDegreeStarts(degrees::Vector{Int})::TotalDegreeStarts
    degs = copy(degrees)
    npaths = bezout_number(degs)
    roots = npaths == 0 ? Vector{ComplexF64}[] : degree_roots_table(degs)
    return TotalDegreeStarts(degs, roots, Vector{ComplexF64}[], npaths)
end

TotalDegreeStarts(starts::Vector{Vector{ComplexF64}})::TotalDegreeStarts =
    TotalDegreeStarts(Int[], Vector{ComplexF64}[], starts, length(starts))

Base.size(s::TotalDegreeStarts)::Tuple{Int} = (s.npaths,)
Base.length(s::TotalDegreeStarts)::Int = s.npaths
Base.IndexStyle(::Type{TotalDegreeStarts}) = IndexLinear()

function Base.getindex(s::TotalDegreeStarts, idx::Int)::Vector{ComplexF64}
    isempty(s.explicit) || return s.explicit[idx]
    1 <= idx <= s.npaths || throw(BoundsError(s, idx))
    degs = s.degrees
    roots = s.roots
    n = length(degs)
    solution = Vector{ComplexF64}(undef, n)
    q = idx - 1
    @inbounds for v in 1:n
        d = degs[v]
        q, r = divrem(q, d)
        solution[v] = roots[v][r + 1]
    end
    return solution
end

start_points(s::TotalDegreeStarts)::Vector{Vector{ComplexF64}} =
    isempty(s.explicit) ? total_degree_start_solutions(s.degrees) : copy(s.explicit)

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
    npaths == 0 && return result
    if n == 0
        result[1] = ComplexF64[]
        return result
    end
    roots = degree_roots_table(degrees)
    idx = ones(Int, n)
    cur = ComplexF64[roots[v][1] for v in 1:n]
    @inbounds for p in 1:npaths
        result[p] = copy(cur)
        p == npaths && break
        for v in 1:n
            nxt = idx[v] + 1
            if nxt <= degrees[v]
                idx[v] = nxt
                cur[v] = roots[v][nxt]
                break
            else
                idx[v] = 1
                cur[v] = roots[v][1]
            end
        end
    end
    return result
end
