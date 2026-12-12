full_subspace(n::Int)::LinearSubspace{ComplexF64} =
    LinearSubspace(zeros(ComplexF64, 0, n), ComplexF64[])

function linear_equations(L::LinearSubspace, vars)
    E = extrinsic(L)
    A, b = E.A, E.b
    n = length(vars)
    return [
        sum(A[i, j] * vars[j] for j in 1:n) - b[i] for i in 1:size(A, 1)
    ]
end

function chart_equation(chart::AbstractVector, vars::AbstractVector)
    n = length(vars)
    return sum(chart[j] * vars[j] for j in 1:n) - 1
end

function sliced_system(
        polys::AbstractVector, vars::AbstractVector, L::LinearSubspace,
        chart::AbstractVector, params::AbstractVector, compile::CompileMode.T,
    )::System
    lin = linear_equations(L, vars)
    eqs = vcat(collect(polys), lin)
    isempty(chart) || push!(eqs, chart_equation(chart, vars))
    return System(eqs; parameters = params, variables = vars, compile = compile)
end

rebuild_sliced(
    G::System, L::LinearSubspace, chart::Vector{ComplexF64};
    compile::CompileMode.T = compile_mode(G),
)::System = sliced_system(
    expressions(G), collect(variables(G)), L, chart, collect(parameters(G)), compile,
)

# Every route that charts a projective system draws it here, so one guard covers all.
function random_affine_chart(
        rng::Random.MersenneTwister, F::CloneableSystem,
    )::Vector{ComplexF64}
    check_single_group(F)
    return randn(rng, ComplexF64, nvariables(F))
end

seeded_chart(F::CloneableSystem, L::LinearSubspace, seed::UInt32)::Vector{ComplexF64} =
    is_linear(L) && is_homogeneous(F) ?
    random_affine_chart(Random.MersenneTwister(seed), F) : ComplexF64[]

"""
    slice(F, L::LinearSubspace; seed = 0) -> SlicedSystem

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
        F::Union{SystemLike, FixedParameterSystem}, L::LinearSubspace;
        seed::Integer = 0,
    )::SlicedSystem
    return SlicedSystem(F, L, seeded_chart(F, L, RunSettings(; seed).seed))
end

slice(::SlicedSystem, ::LinearSubspace; seed::Integer = 0) = throw(
    ArgumentError(
        "A `SlicedSystem` is sliced once: slice `system(S)` by a subspace of " *
            "`linear_subspace(S)` instead.",
    ),
)

"""
    system(S::SlicedSystem)

The system `F` of `slice(F, L)`.
"""
system(S::SlicedSystem) = S.system

"""
    linear_subspace(S::SlicedSystem) -> LinearSubspace{ComplexF64}

The subspace `L` of `slice(F, L)`.
"""
linear_subspace(S::SlicedSystem)::LinearSubspace{ComplexF64} = S.subspace

"""
    chart(S::SlicedSystem) -> Vector{ComplexF64}

The normal `c` of the affine chart `c ⋅ x = 1` of a slice, empty when the slice
has no chart.
"""
chart(S::SlicedSystem)::Vector{ComplexF64} = S.chart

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

function CommonSolve.init(
        ::SlicedSystem, ::Continuation{SubspaceEnds}, ::RunSettings,
    )
    throw(
        ArgumentError(
            "A `SlicedSystem` fixes its subspace, so it cannot be moved between " *
                "subspaces; move the solutions of `system(S)` between the subspaces instead.",
        ),
    )
end
