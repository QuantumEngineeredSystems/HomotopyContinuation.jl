"""
    full_subspace(n::Int) -> AffineSubspace{ComplexF64}

Return the codimension-0 affine subspace representing all of `ℂ^n`.
"""
full_subspace(n::Int)::AffineSubspace{ComplexF64} =
    AffineSubspace(zeros(ComplexF64, 0, n), ComplexF64[])

"""
    linear_equations(L::AffineSubspace, vars::AbstractVector{Expression}) -> Vector{Expression}

Return the extrinsic linear equations `A x - b` defining `L` in `vars`.
"""
function linear_equations(
        L::AffineSubspace, vars::AbstractVector{Expression},
    )::Vector{Expression}
    E = extrinsic(L)
    A, b = E.A, E.b
    n = length(vars)
    return Expression[
        sum(A[i, j] * vars[j] for j in 1:n) - b[i] for i in 1:size(A, 1)
    ]
end

function sliced_system(
        polys::AbstractVector, vars::AbstractVector, L::AffineSubspace,
        chart::AffineChart, params::AbstractVector, compile::CompileMode.T,
    )::System
    lin = linear_equations(L, vars)
    eqs = vcat(collect(polys), lin, chart_equations(chart, vars))
    return System(eqs; parameters = params, variables = vars, compile = compile)
end

"""
    rebuild_sliced(G::System, L::AffineSubspace, chart::AffineChart; compile) -> System

Rebuild `G` with the linear equations of `L` and `chart` explicitly appended as equations.
"""
rebuild_sliced(
    G::System, L::AffineSubspace, chart::AffineChart;
    compile::CompileMode.T = compile_mode(G),
)::System = sliced_system(
    expressions(G), collect(variables(G)), L, chart, collect(parameters(G)), compile,
)

# `L = {b₀ + K u}` is invariant under scaling coordinates `g` by α ∈ ℂ* iff
# `A * P_g(x) == 0` for all `x ∈ L`, i.e., `A[:, g] * b₀[g] ≈ 0` and
# `A[:, g] * K[g, :] ≈ 0`. Checking via extrinsic × intrinsic is basis-independent.
function group_compatible_with_subspace(L::AffineSubspace, g::Vector{Int})::Bool
    codim(L) == 0 && return true
    isempty(g) && return true
    A = extrinsic(L).A
    I = intrinsic(L)
    b₀, K = I.b, I.A
    m, n = size(A)
    row_max = zeros(Float64, m)
    @inbounds for j in 1:n, i in 1:m
        a = abs(A[i, j])
        if a > row_max[i] || isnan(a)
            row_max[i] = a
        end
    end
    row_s2 = zeros(Float64, m)
    @inbounds for j in 1:n, i in 1:m
        rm = row_max[i]
        if rm > 0.0 && isfinite(rm)
            row_s2[i] += abs2(A[i, j] / rm)
        end
    end
    row_tols = Vector{Float64}(undef, m)
    @inbounds for i in 1:m
        rm = row_max[i]
        nrm = (rm > 0.0 && isfinite(rm)) ? rm * sqrt(row_s2[i]) : rm
        row_tols[i] = 1.0e-12 * max(1.0, nrm)
    end
    Ag = A[:, g]
    bg = b₀[g]
    b_scale = max(1.0, LA.norm(bg))
    ab = Ag * bg
    @inbounds for i in 1:m
        abs(ab[i]) <= row_tols[i] * b_scale || return false
    end
    size(K, 2) == 0 && return true
    Kg = K[g, :]
    AK = Ag * Kg
    @inbounds for col in axes(Kg, 2)
        col_scale = max(1.0, LA.norm(view(Kg, :, col)))
        for i in 1:m
            abs(AK[i, col]) <= row_tols[i] * col_scale || return false
        end
    end
    return true
end

"""
    compatible_projective_groups(F::CloneableSystem, L::AffineSubspace) -> Vector{Vector{Int}}

Return the projective variable groups of `F` that remain homogeneous on the slice `L`.
"""
function compatible_projective_groups(F::CloneableSystem, L::AffineSubspace)::Vector{Vector{Int}}
    ambient_dim(L) == nvariables(F) || return Vector{Int}[]
    return Vector{Int}[g for g in projective_groups(F) if group_compatible_with_subspace(L, g)]
end

function random_affine_chart(
        rng::Random.AbstractRNG, groups::Vector{Vector{Int}}, n::Int,
    )::AffineChart
    isempty(groups) && return AffineChart()
    return AffineChart(
        [copy(g) for g in groups],
        [randn(rng, ComplexF64, length(g)) for g in groups],
        n,
    )
end

function group_chart_alignment(
        v::Vector{ComplexF64}, g::Vector{Int}, S::AbstractVector{<:AbstractVector},
        x_norms::Vector{Float64}, cutoff::Float64,
    )::Float64
    q = Inf
    nv = LA.norm(v)
    @inbounds for idx in eachindex(S, x_norms)
        nx = x_norms[idx]
        iszero(nx) && continue
        x = S[idx]
        λ = zero(ComplexF64)
        for l in eachindex(g, v)
            λ += v[l] * x[g[l]]
        end
        q = min(q, abs(λ) / (nv * nx))
        q <= cutoff && return q
    end
    return q
end

# `on_chart!` divides by c'x[g], so a normal near-orthogonal to a start solution costs
# precision on every projective coordinate of that group.
"""
    conditioned_chart(rng, groups, n, S) -> AffineChart

Draw a well-conditioned [`AffineChart`](@ref) for `groups` in `ℂ^n` bounded away from
orthogonality to the start points `S`.
"""
function conditioned_chart(
        rng::Random.AbstractRNG, groups::Vector{Vector{Int}}, n::Int,
        S::AbstractVector{<:AbstractVector},
    )::AffineChart
    isempty(groups) && return AffineChart()
    normals = Vector{Vector{ComplexF64}}(undef, length(groups))
    x_norms = Vector{Float64}(undef, length(S))
    for (k, g) in enumerate(groups)
        m = length(g)
        @inbounds for idx in eachindex(S)
            x_norms[idx] = LA.norm(view(S[idx], g))
        end
        best = randn(rng, ComplexF64, m)
        q = group_chart_alignment(best, g, S, x_norms, -Inf)
        for _ in 2:16
            q >= 0.2 && break
            v = randn(rng, ComplexF64, m)
            qv = group_chart_alignment(v, g, S, x_norms, q)
            if qv > q
                best, q = v, qv
            end
        end
        normals[k] = best
    end
    return AffineChart([copy(g) for g in groups], normals, n)
end

function seeded_chart(
        F::CloneableSystem, L::AffineSubspace, seed::UInt32,
    )::AffineChart
    groups = compatible_projective_groups(F, L)
    return isempty(groups) ? AffineChart() :
        random_affine_chart(Random.MersenneTwister(seed), groups, nvariables(F))
end

"""
    slice(F, L::AffineSubspace; seed = 0) -> SlicedSystem

The problem `V(F) ∩ L`, solved in the ambient coordinates of `F`: its solutions
are points of `F`'s variables that lie on `L`. `F` is a [`System`](@ref), a
[`CompositionSystem`](@ref) or a [`FixedParameterSystem`](@ref); the slice
evaluates through `F`'s own evaluator with the equations `A x - b` of `L`
appended, so no code is generated.

A homogeneous `F` sliced by a linear `L` is put on the affine chart `c ⋅ x = 1`,
with `c` drawn from `seed`. The default seed is a constant, so a slice is fixed
problem data: solving it under any run seed returns representatives on the same
chart, read back with [`chart`](@ref).

# Example
```julia
@polyvar x y z
F = System([x^2 + y^2 + z^2 - 1])
L = rand_subspace(3; codim = 2)
solve(slice(F, L), TotalDegree())
```
"""
function slice(
        F::Union{SystemLike, FixedParameterSystem}, L::AffineSubspace;
        seed::Integer = 0,
    )::SlicedSystem
    return SlicedSystem(F, L, seeded_chart(F, L, checked_seed(seed)))
end

slice(::SlicedSystem, ::AffineSubspace; seed::Integer = 0) = throw(
    ArgumentError(
        "A `SlicedSystem` is sliced once: slice `system(S)` by a subspace of " *
            "`subspace(S)` instead.",
    ),
)

"""
    system(S::SlicedSystem)

The system `F` of `slice(F, L)`.
"""
system(S::SlicedSystem) = S.system

"""
    subspace(S::SlicedSystem) -> AffineSubspace{ComplexF64}

The subspace `L` of `slice(F, L)`.
"""
subspace(S::SlicedSystem)::AffineSubspace{ComplexF64} = S.subspace

"""
    chart(S::SlicedSystem) -> AffineChart

The affine chart(s) of a slice, empty when the slice has no chart.
"""
chart(S::SlicedSystem)::AffineChart = S.chart

"""
    System(S::SlicedSystem; compile = CompileMode.INTERPRETED) -> System

The equations of `F`, the linear equations of `L` and the chart equation of
`S = slice(F, L)` as one symbolic system, e.g. to certify the solutions of `S`. A
composition is substituted first, as `System(C)` does.
"""
System(S::SlicedSystem; compile::CompileMode.T = CompileMode.INTERPRETED)::System =
    rebuild_sliced(as_system(S.system), S.subspace, S.chart; compile)

as_system(S::SlicedSystem)::System =
    rebuild_sliced(as_system(S.system), S.subspace, S.chart)

check_polynomial(S::SlicedSystem, route::String)::Nothing =
    check_polynomial(S.system, route)

function check_parameter_free(S::SlicedSystem, route::String)::Nothing
    np = nparameters(S)
    np == 0 || throw(
        ArgumentError(
            "$route requires a parameter-free system, but the sliced system has " *
                "$np parameter(s). A slice cannot be fixed afterwards; slice the " *
                "fixed system, `slice(fix_parameters(F, p), L)`.",
        ),
    )
    return nothing
end

function solve_cache(
        ::SlicedSystem, ::Continuation{SubspaceEnds}, ::RunSettings,
    )
    throw(
        ArgumentError(
            "A `SlicedSystem` fixes its subspace, so it cannot be moved between " *
                "subspaces; move the solutions of `system(S)` between the subspaces instead.",
        ),
    )
end
