"""
    fix_parameters(F::System, p::AbstractVector{<:Number}) -> System
    fix_parameters(C::CompositionSystem, p::AbstractVector{<:Number}) -> FixedParameterSystem

The system with its parameters fixed at the values `p`, accepted by every route
that requires a parameter-free system.

```julia
@polyvar x y a b
F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
solve(fix_parameters(F, [2, 4]), TotalDegree())
```

A `System` has its values substituted into the equations, which keeps the tracked
tapes one evaluator hop shorter and is what the routes reading the support or the
equations (polyhedral, witness sets) need. A composition has no equations to
substitute into and binds them instead.
"""
function fix_parameters(F::System, p::AbstractVector{<:Number})
    values = parameter_values(F, p)
    # Not named `variables`: the local would shadow the getter on its own rhs.
    vars = collect(variables(F))
    groups = variable_groups(F)
    proj = projective_groups(F)
    polys = substitute_parameters(expressions(F), collect(parameters(F)), values)
    isempty(groups) && return System(polys; variables = vars, compile = compile_mode(F))
    explicit_groups = VariableGroup[
        g in proj ? Projective(vars[g]) : Affine(vars[g]) for g in groups
    ]
    return System(
        polys; variables = vars, compile = compile_mode(F),
        variable_groups = explicit_groups,
    )
end

substitute_parameters(
    polys::FSVec{Expression}, params::Vector{Expression}, pc::Vector{ComplexF64},
)::Vector{Expression} = [subs(f, params => pc) for f in polys]

function parameter_values(
        F, p::AbstractVector{<:Number},
    )::Vector{ComplexF64}
    np = nparameters(F)
    np == 0 && throw(
        ArgumentError(
            "Parameter values were given, but the system has no parameters.",
        ),
    )
    length(p) == np || throw(
        ArgumentError(
            "The number of parameter values ($(length(p))) does not match the " *
                "number of parameters ($np).",
        ),
    )
    return Vector{ComplexF64}(p)
end

"""
    FixedParameterSystem(F, p::AbstractVector{<:Number})

`F` with its parameters bound to `p` at the evaluator level, leaving the equations
alone. [`fix_parameters`](@ref) returns one of these for a composition, where
there are no equations to substitute into.

It has the accessors of a system: [`variables`](@ref) and [`nvariables`](@ref)
are those of `F`, [`parameters`](@ref) is empty and [`nparameters`](@ref) is
zero, and `size` is that of `F`. It is accepted by [`evaluate`](@ref),
[`jacobian`](@ref) and [`newton`](@ref).
"""
struct FixedParameterSystem{S <: SystemLike}
    system::S
    parameters::Vector{ComplexF64}

    function FixedParameterSystem(
            F::S, p::AbstractVector{<:Number},
        )::FixedParameterSystem{S} where {S <: SystemLike}
        return new{S}(F, parameter_values(F, p))
    end
end

fix_parameters(C::CompositionSystem, p::AbstractVector{<:Number})::FixedParameterSystem =
    FixedParameterSystem(C, p)

"""
    System(F::FixedParameterSystem) -> System

The equations of `F` with its parameter values substituted, without parameters.
A fixed composition is rebuilt symbolically first, as `System(C)` does.
"""
System(F::FixedParameterSystem)::System = as_system(F)

# Rebuilt per worker: the bound evaluator owns mutable tapes that must not be shared.
system_evaluator(F::FixedParameterSystem)::SystemEvaluator =
    bound_evaluator(system_evaluator(F.system), F.parameters)

degrees(F::FixedParameterSystem)::Vector{Int} = degrees(F.system)
nvariables(F::FixedParameterSystem)::Int = nvariables(F.system)
nparameters(::FixedParameterSystem)::Int = 0
variables(F::FixedParameterSystem)::Vector{Expression} =
    collect(Expression, variables(F.system))
parameters(::FixedParameterSystem)::Vector{Expression} = Expression[]
Base.size(F::FixedParameterSystem)::Tuple{Int, Int} = size(F.system)
# Conservative: binding values can only create homogeneity, never destroy it.
is_homogeneous(F::FixedParameterSystem)::Bool = is_homogeneous(F.system)
projective_groups(F::FixedParameterSystem)::Vector{Vector{Int}} =
    projective_groups(F.system)

bound_evaluator(
    inner::SystemEvaluator, p::AbstractVector{<:Number},
)::SystemEvaluator = SystemEvaluator(BoundParameterSystem(inner, p))
