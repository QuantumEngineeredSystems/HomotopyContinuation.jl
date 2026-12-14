"""
    SlicedSystem{S}

The intersection `V(F) ∩ L` of the zero set of a system `F` with an affine subspace
`L`, built by [`slice`](@ref). It is solved in the ambient coordinates of `F`,
through `F`'s own evaluator with the linear equations of `L` appended, so no code
is generated for it. A homogeneous `F` sliced by a linear `L` carries the affine
chart `c ⋅ x = 1` as one more equation.

Read it with [`system`](@ref), [`linear_subspace`](@ref) and [`chart`](@ref)
(empty when there is none); `System(S)` gives the equations of `F`, `L` and the
chart as one symbolic system.
"""
struct SlicedSystem{S <: Union{SystemLike, FixedParameterSystem}}
    system::S
    subspace::LinearSubspace{ComplexF64}
    chart::Vector{ComplexF64}

    function SlicedSystem(
            F::S, L::LinearSubspace, chart::Vector{ComplexF64},
        )::SlicedSystem{S} where {S <: Union{SystemLike, FixedParameterSystem}}
        n = nvariables(F)
        ambient_dim(L) == n || throw(
            ArgumentError(
                "The subspace lives in dimension $(ambient_dim(L)), but the system " *
                    "has $n variables.",
            ),
        )
        isempty(chart) || length(chart) == n || throw(
            ArgumentError("The chart has length $(length(chart)), expected $n."),
        )
        return new{S}(F, convert(LinearSubspace{ComplexF64}, L), chart)
    end
end

const CloneableSystem = Union{System, CompositionSystem, FixedParameterSystem, SlicedSystem}

clone_system_evaluator(S::SlicedSystem)::SystemEvaluator =
    sliced_evaluator(clone_system_evaluator(S.system), S.subspace, S.chart)

nlinear_rows(S::SlicedSystem)::Int = codim(S.subspace) + (isempty(S.chart) ? 0 : 1)

Base.size(S::SlicedSystem)::Tuple{Int, Int} =
    (size(S.system)[1] + nlinear_rows(S), nvariables(S.system))
nvariables(S::SlicedSystem)::Int = nvariables(S.system)
nparameters(S::SlicedSystem)::Int = nparameters(S.system)
variables(S::SlicedSystem)::Vector{Expression} = collect(Expression, variables(S.system))
parameters(S::SlicedSystem)::Vector{Expression} = collect(Expression, parameters(S.system))
degrees(S::SlicedSystem)::Vector{Int} = [degrees(S.system); ones(Int, nlinear_rows(S))]
# A chart row is affine, and without one either `F` or `L` is not homogeneous.
is_homogeneous(::SlicedSystem)::Bool = false

@inline function with_system_shape(f::F, S::SlicedSystem) where {F}
    m, n = size(S)
    return m < n ? f(UnderdeterminedShape()) :
        m == n ? f(SquareShape()) : f(OverdeterminedShape())
end

function Base.show(io::IO, S::SlicedSystem)
    m, n = size(S)
    print(
        io, "SlicedSystem: ", m, " equations, ", n, " variables, ",
        codim(S.subspace), " linear",
        isempty(S.chart) ? "" : " and 1 chart", " equation(s)",
    )
    return
end
