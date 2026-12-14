const SupportCoefficients = Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}}
const PolyhedralSupportCache = Tuple{Vector{Matrix{Int32}}, EvaluatorKernels}

"""
    System

Compiled, ready-to-evaluate polynomial system. Lowers its equations once, so users
pay the compilation cost once and reuse it across multiple `solve` calls. It holds
no evaluation buffers, so one `System` is shared freely between tasks.

Construct from MultivariatePolynomials or from [`Expression`](@ref)s:

    F = System(polys; parameters = [], variables = [])

Empty `variables`, the default, are inferred from the equations. Either input is stored as `Expression`s, so `variables(F)`,
`parameters(F)` and the equations of `F` are `Expression`s.

# Examples
```julia
@polyvar x y
F = System([x^2 + y - 1, x*y - 2])
solve(F)
solve(F, Polyhedral())
```
"""
struct System
    polys::FSVec{Expression}
    parameters::FSVec{Expression}
    variables::FSVec{Expression}
    kernels::EvaluatorKernels
    degrees::Vector{Int}
    equation_scales::Vector{Float64}
    nvars::Int
    nparams::Int
    variable_groups::Vector{Vector{Int}}
    group_degrees::Matrix{Int}
    is_homogeneous::Bool
    _support_coefficients::LazyRef{SupportCoefficients}
    _polyhedral_affine::LazyRef{PolyhedralSupportCache}
    _polyhedral_torus::LazyRef{PolyhedralSupportCache}
end

function System(
        polys::Vector{Expression},
        parameters::Vector{Expression},
        variables::Vector{Expression},
        compile::CompileMode.T = CompileMode.INTERPRETED,
        variable_groups::Vector{Vector{Int}} = Vector{Int}[],
    )::System
    normalized, scales = normalize_expressions(polys)
    degrees, is_homogeneous = expression_degrees(normalized, variables)
    group_degrees = Matrix{Int}(undef, 0, 0)
    isempty(variable_groups) || (
        (group_degrees, is_homogeneous) =
            variable_group_degrees(normalized, variables, variable_groups)
    )
    return build_system(
        lower(SystemSpec(normalized, variables, parameters), compile), normalized, parameters, variables, degrees, scales,
        variable_groups, group_degrees, is_homogeneous,
    )
end

"""
    System(polys; parameters = [], variables = [], variable_groups = [],
           compile = CompileMode.INTERPRETED) -> System

Build a `System` from a vector of MultivariatePolynomials polynomials.
Compiles the full interpreter pipeline and caches everything for reuse.

`variables` empty, the default, means the variables are inferred: those of
`variable_groups` in group order when groups are given, and otherwise every
variable of `polys` that is not a parameter.

`compile` controls the evaluation backend:
- `CompileMode.INTERPRETED` (default): tape-based interpreter
- `CompileMode.COMPILED`: RuntimeGeneratedFunctions compiled eval + Jacobian, interpreter Taylor
- `CompileMode.COMPILED_ALL`: additionally compiles the Taylor kernels

`INTERPRETED` is the default because it skips runtime code generation, so the
first `solve` starts tracking immediately. The compiled modes trade a
per-system compilation pause for modestly faster solves; worthwhile when
repeatedly solving the same system.

`variable_groups` partitions the variables into groups, one degree per group
instead of one total degree. [`solve`](@ref) with [`TotalDegree`](@ref) then
tracks the multi-homogeneous Bezout number of paths, which is at most the total
Bezout number and usually far below it. The groups must cover every variable
exactly once, and when `variables` is empty they also fix the variable order.
Empty `variable_groups` means one group of all variables.

```julia
@polyvar x y v w
System([x * y - 2v * w, x^2 - 4v^2]; variable_groups = [[x, v], [y, w]])
```
"""
function System(
        polys::AbstractVector{<:MP.AbstractPolynomialLike};
        parameters::AbstractVector = Expression[],
        variables::AbstractVector = Expression[],
        variable_groups::AbstractVector = Vector{Expression}[],
        compile::CompileMode.T = CompileMode.INTERPRETED,
    )::System
    vars = system_variables(variables, variable_groups) do
        effective_variables_excluding(polys, parameters)
    end
    return System(
        as_expressions(polys), as_variables(parameters), vars, compile,
        variable_group_indices(variable_groups, vars),
    )
end

"""
    System(exprs::AbstractVector{Expression}; parameters = [], variables = [],
           variable_groups = [], compile = CompileMode.INTERPRETED) -> System

Build a `System` from symbolic [`Expression`](@ref)s. This is the front-end for
input that is not a polynomial: division, negative integer powers, `sqrt`, `sin`
and `cos`. The keywords mean what they mean for polynomial input.

```julia
@var x y a b
System([sqrt(a + b) * x^2 - y, (x * y + a - sqrt(b))^2 - 3]; parameters = [a, b])
```
"""
function System(
        exprs::AbstractVector{Expression};
        parameters::AbstractVector = Expression[],
        variables::AbstractVector = Expression[],
        variable_groups::AbstractVector = Vector{Expression}[],
        compile::CompileMode.T = CompileMode.INTERPRETED,
    )::System
    params = as_variables(parameters)
    vars = system_variables(variables, variable_groups) do
        default_variables(exprs, params)
    end
    return System(
        collect(Expression, exprs), params, vars, compile,
        variable_group_indices(variable_groups, vars),
    )
end

# `MP.RationalPoly` has no polynomial representation, so it routes through the
# expression front-end, keeping the MP variable order.
function System(
        polys::AbstractVector{<:MP.RationalPoly};
        parameters::AbstractVector = Expression[],
        variables::AbstractVector = Expression[],
        variable_groups::AbstractVector = Vector{Expression}[],
        compile::CompileMode.T = CompileMode.INTERPRETED,
    )::System
    vars = system_variables(variables, variable_groups) do
        rational_variables(polys, parameters)
    end
    return System(
        as_expressions(polys), as_variables(parameters), vars, compile,
        variable_group_indices(variable_groups, vars),
    )
end

function system_variables(
        infer::F, variables::AbstractVector, variable_groups::AbstractVector,
    )::Vector{Expression} where {F}
    isempty(variables) || return as_variables(variables)
    isempty(variable_groups) || return as_variables(reduce(vcat, variable_groups))
    return as_variables(infer())
end

Base.size(F::System)::Tuple{Int, Int} = size(F.kernels)

"""
    degrees(F) -> Vector{Int}

The total degree of each equation of `F` in its variables.
"""
degrees(F::System)::Vector{Int} = F.degrees
compile_mode(F::System)::CompileMode.T = compile_mode(F.kernels)

"""
    system_evaluator(F::System) -> E

A new evaluator of `F` with its own mutable tapes, for one worker; build one per
worker or task. `E` supports

- `evaluate!(u, E, x, p)`: the values of `F` at `x` into `u`;
- `evaluate_and_jacobian!(u, U, E, x, p)`: the values into `u` and the Jacobian in `x`
  into `U`;
- `taylor!(u, Val(K), E, tx, p)` for `K = 1, 2, 3`: the coefficient of `s^K` of
  `F(x(s), p)` into `u`, where `tx` is a [`TaylorVector`](@ref) of the `K + 1`
  coefficients `x₀ … x_K` of `x(s)`. `p` may be a `TaylorVector` of `K + 1`
  coefficients for a parameter that moves with `s`.

Arguments are [`FSVec`](@ref) and [`FSMat`](@ref) of `ComplexF64`; `x` may hold
`ComplexDF64` in `evaluate!`, and then `u` may too. `p` is the parameter vector, and
[`EMPTY_PARAMS`](@ref) for a parameter-free `F`. Use [`taylor_prefix!`](@ref) to pass a
longer `TaylorVector` to a lower order. `system_evaluator(E)` returns an independent
copy of `E`, for `clone_homotopy` of a custom homotopy built from systems.
"""
system_evaluator(F::System)::SystemEvaluator = SystemEvaluator(F.kernels)

"""
    equation_scales(F) -> Vector{Float64}

Factor each equation given to `F` was divided by at construction, one entry per
equation and `1.0` where nothing was divided. An equation whose coefficients sit
far from unit scale is normalized for tracker conditioning; that leaves the
solution set alone but changes the value of the map, so multiplying
[`evaluate`](@ref) entrywise by these factors recovers the equations as given.

Defined for a [`System`](@ref) and a [`Homotopy`](@ref).
"""
equation_scales(F::System)::Vector{Float64} = F.equation_scales
nvariables(F::System)::Int = F.nvars
nparameters(F::System)::Int = F.nparams
"""
    expressions(F) -> AbstractVector{Expression}

The equations of `F` as [`Expression`](@ref)s, one per equation. An equation
whose coefficients sat far from unit scale is reported divided by that scale
(see [`equation_scales`](@ref)).

Defined for a [`System`](@ref) and a [`Homotopy`](@ref). A
[`CompositionSystem`](@ref) has its equations only after substitution, through
`expressions(System(C))`.
"""
expressions(F::System)::FSVec{Expression} = F.polys
variables(F::System) = F.variables
parameters(F::System) = F.parameters
variable_groups(F::System) = F.variable_groups

function Base.show(io::IO, F::System)
    print(
        io, "System of length ", length(F.polys), " in ",
        pluralize(nvariables(F), "variable"),
    )
    nparameters(F) > 0 && print(io, " with ", pluralize(nparameters(F), "parameter"))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", F::System)
    println(io, "System of length ", length(F.polys))
    print(io, " ", pluralize(nvariables(F), "variable"), ": ")
    join(io, F.variables, ", ")
    if nparameters(F) > 0
        print(io, "\n ", pluralize(nparameters(F), "parameter"), ": ")
        join(io, F.parameters, ", ")
    end
    print(io, "\n")
    for e in F.polys
        print(io, "\n ", e)
    end
    return nothing
end

"""
    instruction_sequences(F::System) -> (; evaluate, jacobian)

The straight-line programs of `F`, as two [`InstructionSequence`](@ref)s: `evaluate`
computes `F(x, p)` and `jacobian` computes `F(x, p)` together with its Jacobian in `x`.
An [`Interpreter`](@ref) runs either over any number type, which is how `F` is evaluated
in interval or arbitrary-precision arithmetic. The sequences are shared with `F` and
must not be mutated.
"""
instruction_sequences(
    F::System,
)::@NamedTuple{evaluate::InstructionSequence, jacobian::InstructionSequence} =
    instruction_sequences(F.kernels)

multi_degrees(F::System)::Matrix{Int} =
    isempty(F.variable_groups) ? reshape(F.degrees, 1, :) : F.group_degrees
"""
    is_homogeneous(F) -> Bool

Whether every equation of the system `F` is homogeneous in its variables, so that
its solutions are lines through the origin; for a system with variable groups,
homogeneous in every group separately. A [`SlicedSystem`](@ref) is not
homogeneous.
"""
is_homogeneous(F::System)::Bool = F.is_homogeneous
function support_coefficients(F::System)::SupportCoefficients
    nparameters(F) == 0 ||
        throw(ArgumentError("support_coefficients(::System) is only defined for parameter-free systems"))
    cache = F._support_coefficients
    if !is_installed(cache)
        install!(cache, support_coefficients(F.polys, F.variables))
    end
    return cache[]
end

polyhedral_support_cache(
    F::System, only_torus::Bool,
)::LazyRef{PolyhedralSupportCache} =
    only_torus ? F._polyhedral_torus : F._polyhedral_affine

# Linear scan: a `Set` costs more to compile than the scan costs to run, as long
# as callers keep the scan off the innermost loop.
function contains_variable(variables::AbstractVector, var)::Bool
    Base.@nospecialize variables var
    for v in variables
        v == var && return true
    end
    return false
end

# Matched by name, so either front-end's variable type is accepted. No groups is
# one group of all variables, which the field stores as empty.
@noinline function variable_group_indices(
        groups::AbstractVector, variables::AbstractVector,
    )::Vector{Vector{Int}}
    Base.@nospecialize groups variables
    isempty(groups) && return Vector{Int}[]
    index = Dict{Symbol, Int}(Symbol(v) => i for (i, v) in enumerate(variables))
    assigned = fill(0, length(variables))
    out = Vector{Vector{Int}}(undef, length(groups))
    for (j, group) in enumerate(groups)
        idx = Vector{Int}(undef, length(group))
        for (l, v) in enumerate(group)
            i = get(index, Symbol(v), 0)
            i == 0 && throw(
                ArgumentError("`$v` is in a variable group but not a variable of the system."),
            )
            assigned[i] == 0 || throw(
                ArgumentError("`$v` is in variable group $(assigned[i]) and in group $j."),
            )
            assigned[i] = j
            idx[l] = i
        end
        out[j] = idx
    end
    missing_var = findfirst(iszero, assigned)
    missing_var === nothing || throw(
        ArgumentError(
            "`$(variables[missing_var])` is a variable of the system but is in no " *
                "variable group; the groups must cover every variable.",
        ),
    )
    return out
end

# Dividing an equation by a constant leaves `V(F)` unchanged, so scales outside this band
# are brought towards unity; a zero or non-finite scale is left alone. The scale is a
# power of two, so that the division is exact barring underflow and the stored system
# is a multiple of the input, which a certificate is about.
const MIN_NORM_SCALE = 1.0e-6
const MAX_NORM_SCALE = 1.0e8

function normalization_scale(nrm::Float64)::Float64
    (iszero(nrm) || !isfinite(nrm)) && return 1.0
    MIN_NORM_SCALE <= nrm <= MAX_NORM_SCALE && return 1.0
    return exp2(exponent(nrm))
end

function normalize_expressions(
        exprs::AbstractVector{Expression},
    )::Tuple{Vector{Expression}, Vector{Float64}}
    scales = Vector{Float64}(undef, length(exprs))
    normalized = map(enumerate(exprs)) do (i, e)
        scale = normalization_scale(expression_scale(e))
        scales[i] = scale
        return divide_coefficients(e, scale)
    end
    return normalized, scales
end

function build_system(
        kernels::EvaluatorKernels, polys::Vector{Expression},
        parameters::Vector{Expression}, variables::Vector{Expression},
        degrees::Vector{Int}, scales::Vector{Float64},
        variable_groups::Vector{Vector{Int}}, group_degrees::Matrix{Int},
        is_homogeneous::Bool,
    )::System
    return System(
        FSVec{Expression}(copy(polys)),
        FSVec{Expression}(copy(parameters)),
        FSVec{Expression}(copy(variables)),
        kernels, degrees, scales, length(variables), length(parameters),
        variable_groups, group_degrees, is_homogeneous,
        LazyRef{SupportCoefficients}(),
        LazyRef{PolyhedralSupportCache}(),
        LazyRef{PolyhedralSupportCache}(),
    )
end
