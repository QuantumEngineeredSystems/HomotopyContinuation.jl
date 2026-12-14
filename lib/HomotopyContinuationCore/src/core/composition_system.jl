"""
    CompositionSystem

The composition `G(F(x; p); p)` of two systems, built by [`compose`](@ref) or
the infix operator `∘`. Accepted wherever a system is only evaluated: parameter
homotopies ([`solve`](@ref) with start solutions), `Monodromy` and
[`newton`](@ref). `solve(C)` works too, since the total-degree start system
needs only the folded degrees. Routes that need the composed monomials or
equations (polyhedral, witness sets) go through `System(C)`, which substitutes
the stages into each other.

`variables` (those of the innermost stage) and `parameters` come back as
[`Expression`](@ref)s whichever front-end the stages were built from.

`degrees` and `is_homogeneous` are folded stage by stage rather than read off the
composed equations: each stage is weighted by the degrees of the stage below it,
so `G ∘ F` is homogeneous when every equation of `F` is and every equation of `G`
is homogeneous in the weights `deg(fᵢ)`. As for a [`System`](@ref) the degrees
are upper bounds and homogeneity is structural, and an equation that is not
polynomial in its variables gives a degree of `-1`.
"""
struct CompositionSystem
    # innermost stage first
    stages::Vector{System}
    variables::Vector{Expression}
    parameters::Vector{Expression}
    degrees::Vector{Int}
    is_homogeneous::Bool
end

"""
    SystemLike

Closed union `Union{System, CompositionSystem}` of polynomial systems accepted directly
by slicing, parameter binding, and solver routines.
"""
const SystemLike = Union{System, CompositionSystem}

composition_stages(F::System)::Vector{System} = System[F]
composition_stages(C::CompositionSystem)::Vector{System} = C.stages

function fold_composition(stages::Vector{System})::SystemEvaluator
    evaluator = system_evaluator(stages[1])
    for k in 2:length(stages)
        evaluator = composition_evaluator(
            system_evaluator(stages[k]), evaluator,
            equation_scales(stages[k - 1]),
        )
    end
    return evaluator
end

# `gⱼ ∘ F` has the degree of `gⱼ` in the weights `deg(fᵢ)`; the uniform-degree branch
# reads no equations.
function fold_composition_degrees(stages::Vector{System})::Tuple{Vector{Int}, Bool}
    degs = copy(degrees(stages[1]))
    homogeneous = is_homogeneous(stages[1])
    for k in 2:length(stages)
        stage = stages[k]
        d = uniform_degree(degs)
        if d >= 0 && all(>=(0), degrees(stage))
            degs = degrees(stage) .* d
            homogeneous &= is_homogeneous(stage)
        else
            degs, homogeneous = weighted_stage_degrees(stage, degs, homogeneous)
        end
    end
    return degs, homogeneous
end

function weighted_stage_degrees(
        stage::System, inner::Vector{Int}, inner_homogeneous::Bool,
    )::Tuple{Vector{Int}, Bool}
    weights = Dict{Symbol, Int}(
        Symbol(v) => inner[i] for (i, v) in enumerate(variables(stage))
    )
    degs, homogeneous = weighted_degrees(expressions(stage), weights)
    return degs, homogeneous & inner_homogeneous
end

function uniform_degree(degs::Vector{Int})::Int
    isempty(degs) && return -1
    d = @inbounds degs[1]
    d < 0 && return -1
    for e in degs
        e == d || return -1
    end
    return d
end

composition_variables(F::System)::Vector{Expression} =
    as_expressions(F.variables)
composition_variables(C::CompositionSystem)::Vector{Expression} = C.variables

composition_parameters(F::System)::Vector{Expression} =
    as_expressions(F.parameters)
composition_parameters(C::CompositionSystem)::Vector{Expression} = C.parameters

"""
    compose(G::SystemLike, F::SystemLike) -> CompositionSystem

Construct the composition `G(F(x; p); p)`, also written `G ∘ F`. Both stages
receive the same parameters, so their parameter lists must agree unless one of
them is parameter-free.

```julia
@polyvar x y a b
f = System([y^2 + 2x + 3, x - 1])
g = System([x + y * a, x - b]; parameters = [a, b])
C = g ∘ f
```
"""
function compose(g::SystemLike, f::SystemLike)::CompositionSystem
    ng = size(g)[2]
    m = size(f)[1]
    ng == m || throw(
        ArgumentError(
            "cannot compose `G ∘ F`: `G` has $ng variables but `F` has $m equations",
        ),
    )
    pg = composition_parameters(g)
    pf = composition_parameters(f)
    (isempty(pg) || isempty(pf) || pg == pf) || throw(
        ArgumentError("cannot compose two systems with different parameters"),
    )
    stages = System[composition_stages(f); composition_stages(g)]
    degs, homogeneous = fold_composition_degrees(stages)
    return CompositionSystem(
        stages, composition_variables(f), isempty(pg) ? pf : pg, degs, homogeneous,
    )
end

Base.:∘(g::SystemLike, f::SystemLike)::CompositionSystem = compose(g, f)

Base.size(C::CompositionSystem)::Tuple{Int, Int} =
    (size(last(C.stages))[1], size(first(C.stages))[2])
nvariables(C::CompositionSystem)::Int = size(C)[2]
nparameters(C::CompositionSystem)::Int = maximum(nparameters, C.stages)
variables(C::CompositionSystem)::Vector{Expression} = C.variables
parameters(C::CompositionSystem)::Vector{Expression} = C.parameters
degrees(C::CompositionSystem)::Vector{Int} = C.degrees
is_homogeneous(C::CompositionSystem)::Bool = C.is_homogeneous
projective_groups(C::CompositionSystem)::Vector{Vector{Int}} =
    (C.is_homogeneous && nvariables(C) >= 2) ? [collect(1:nvariables(C))] : Vector{Int}[]


system_evaluator(C::CompositionSystem)::SystemEvaluator =
    fold_composition(C.stages)

# The evaluator undoes an inner stage's normalization and leaves the outermost
# stage's in place, so the symbolic fold has to do the same.
function stage_equations(stage::System, unscale::Bool)::Vector{Expression}
    eqs = collect(Expression, expressions(stage))
    unscale || return eqs
    scales = equation_scales(stage)
    return Expression[
        isone(scales[i]) ? e : e * scales[i] for (i, e) in enumerate(eqs)
    ]
end

"""
    System(C::CompositionSystem; compile = CompileMode.INTERPRETED) -> System

Rebuild the composed equations symbolically, substituting each stage into the
next. Routes that need the equations themselves rather than their values
(polyhedral, witness sets, certification) go through this.

This is the work a `CompositionSystem` exists to avoid: the substituted tree is
differentiated and compiled as one system, which for a deep composition of large
stages takes minutes and gigabytes. The result agrees with `C` up to a nonzero
constant factor per equation, since `System` renormalizes what it is given.
"""
function System(
        C::CompositionSystem;
        compile::CompileMode.T = CompileMode.INTERPRETED,
    )::System
    stages = C.stages
    last_stage = length(stages)
    exprs = stage_equations(stages[1], true)
    for k in 2:last_stage
        outer = stage_equations(stages[k], k < last_stage)
        exprs = subs(outer, collect(Expression, variables(stages[k])) => exprs)
    end
    return System(
        exprs; variables = C.variables, parameters = C.parameters, compile = compile,
    )
end

function Base.show(io::IO, C::CompositionSystem)
    m, n = size(C)
    print(
        io, "CompositionSystem of ", length(C.stages), " stages: ",
        m, " equations, ", n, " variables, ",
        nparameters(C), " parameters",
    )
    return
end
