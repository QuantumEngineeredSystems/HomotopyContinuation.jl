# Taylor orders come from the interpreter's parameter convolution against the
# series `(t, 1, 0, …)`, which is exact for arbitrary dependence on `t`.

"""
    Homotopy(h, t; variables = [], parameters = [], compile = CompileMode.INTERPRETED)

The homotopy `H(x, t)` given by the expressions `h` and the path parameter `t`.
Track it with `solve(H, Continuation(starts))`; a homotopy with parameters needs
[`fix_parameters`](@ref) first.

`h` may hold [`Expression`](@ref)s or MultivariatePolynomials polynomials. The
keywords mean what they mean for a [`System`](@ref): empty `variables`, the
default, are inferred as every variable of `h` other than `t` and the
`parameters`, and `compile` selects the evaluation backend. Equations are
normalized the same way too: one whose coefficients are far from unit scale is
divided by that scale, [`expressions`](@ref) reports the normalized equations
and [`equation_scales`](@ref) records the factors.

```julia
@var x y z t
H = Homotopy([x^2 + y + z + 2t, 4x^2 * z^2 * y + 4z - 6x * y * z^2], t; variables = [x, y, z])
```
"""
struct Homotopy
    # in the variables, with parameters `[t; parameters]`
    system::System
    # relative to the equations `H` was built from, which `fix_parameters` can change
    equation_scales::Vector{Float64}
end

function Homotopy(
        h::AbstractVector, t::Expression;
        variables::AbstractVector = Expression[],
        parameters::AbstractVector = Expression[],
        compile::CompileMode.T = CompileMode.INTERPRETED,
    )::Homotopy
    exprs = as_expressions(h)
    is_variable(t) ||
        throw(ArgumentError("the path parameter must be a variable, got `$t`"))
    params = collect(Expression, as_variables(parameters))
    contains_variable(params, t) &&
        throw(ArgumentError("the path parameter `$t` is also listed as a parameter"))
    path_and_params = Expression[t; params]
    declared_vars = isempty(variables) ? default_variables(exprs, path_and_params) :
        collect(Expression, as_variables(variables))
    contains_variable(declared_vars, t) &&
        throw(ArgumentError("the path parameter `$t` is also listed as a variable"))

    declared = Expression[declared_vars; path_and_params]
    for v in default_variables(exprs, Expression[])
        contains_variable(declared, v) || throw(
            ArgumentError(
                "`$v` occurs in the homotopy but is neither a variable, the path " *
                    "parameter, nor a parameter",
            ),
        )
    end

    F = System(
        exprs; variables = declared_vars,
        parameters = path_and_params, compile = compile,
    )
    return Homotopy(F, equation_scales(F))
end

Homotopy(
    h::AbstractVector, t::MP.AbstractVariable;
    variables::AbstractVector = Expression[],
    parameters::AbstractVector = Expression[],
    compile::CompileMode.T = CompileMode.INTERPRETED,
)::Homotopy = Homotopy(
    h, convert(Expression, t);
    variables = variables, parameters = parameters, compile = compile,
)

Base.size(H::Homotopy)::Tuple{Int, Int} = size(H.system)
Base.size(H::Homotopy, i::Integer)::Int = size(H)[i]
Base.length(H::Homotopy)::Int = size(H)[1]
nvariables(H::Homotopy)::Int = nvariables(H.system)
nparameters(H::Homotopy)::Int = nparameters(H.system) - 1
variables(H::Homotopy)::Vector{Expression} = collect(Expression, variables(H.system))
parameters(H::Homotopy)::Vector{Expression} =
    collect(Expression, @view parameters(H.system)[2:end])
expressions(H::Homotopy)::Vector{Expression} = collect(Expression, expressions(H.system))
equation_scales(H::Homotopy)::Vector{Float64} = H.equation_scales
path_parameter(H::Homotopy)::Expression = parameters(H.system)[1]

Base.:(==)(H::Homotopy, G::Homotopy)::Bool =
    expressions(H.system) == expressions(G.system) &&
    variables(H.system) == variables(G.system) &&
    parameters(H.system) == parameters(G.system)

function Base.show(io::IO, H::Homotopy)
    exprs = expressions(H.system)
    if get(io, :compact, false) === true
        print(io, "[")
        join(io, exprs, ", ")
        print(io, "]")
        return
    end
    println(io, "Homotopy in ", path_parameter(H), " of length ", length(exprs))
    print(io, " ", nvariables(H), " variables: ")
    join(io, variables(H.system), ", ")
    if nparameters(H) > 0
        print(io, "\n ", nparameters(H), " parameters: ")
        join(io, parameters(H), ", ")
    end
    print(io, "\n\n")
    for (i, e) in enumerate(exprs)
        print(io, " ", e)
        i < length(exprs) && print(io, "\n")
    end
    return
end

"""
    fix_parameters(H::Homotopy, p::AbstractVector{<:Number}) -> Homotopy

`H` with its parameters substituted by the values `p`, ready to be tracked.
Substituting can push an equation back off unit scale, so
[`equation_scales`](@ref) of the result is the total factor relative to the
equations `H` was built from, not just the one applied here.

```julia
@var x y t a
H = Homotopy([x^2 - a * t - 1, y - t], t; variables = [x, y], parameters = [a])
solve(fix_parameters(H, [3]), Continuation([[2.0 + 0im, 1]]))
```
"""
function fix_parameters(H::Homotopy, p::AbstractVector{<:Number})::Homotopy
    values = parameter_values(H, p)
    params = parameters(H)
    G = Homotopy(
        [subs(e, params => values) for e in expressions(H.system)],
        path_parameter(H); variables = variables(H), compile = compile_mode(H.system),
    )
    return Homotopy(G.system, H.equation_scales .* G.equation_scales)
end

function path_parameters(
        H::Homotopy, t::Number, p::AbstractVector{<:Number},
    )::Vector{ComplexF64}
    np = nparameters(H)
    length(p) == np || throw(
        ArgumentError(
            string(
                "the homotopy has ", np, " parameter(s) but got ", length(p), " value(s)",
            ),
        ),
    )
    q = Vector{ComplexF64}(undef, np + 1)
    q[1] = t
    for i in 1:np
        q[i + 1] = p[i]
    end
    return q
end

"""
    evaluate(H::Homotopy, x, t, p = ComplexF64[])

Value of `H` at the point `x` and path parameter `t`, on the normalized equations
[`expressions`](@ref) reports (see [`equation_scales`](@ref)). Always complex; call
`real.` on the result when a real answer is wanted.
"""
evaluate(
    H::Homotopy, x::AbstractVector{<:Number}, t::Number,
    p::AbstractVector{<:Number} = ComplexF64[],
) = evaluate(H.system, x, path_parameters(H, t, p))

"""
    jacobian(H::Homotopy, x, t, p = ComplexF64[])

Jacobian of `H` in its variables at the point `x` and path parameter `t`. Always
complex; call `real.` on the result when a real answer is wanted.
"""
jacobian(
    H::Homotopy, x::AbstractVector{<:Number}, t::Number,
    p::AbstractVector{<:Number} = ComplexF64[],
) = jacobian(H.system, x, path_parameters(H, t, p))

(H::Homotopy)(x::AbstractVector{<:Number}, t::Number) = evaluate(H, x, t)
(H::Homotopy)(x::AbstractVector{<:Number}, t::Number, p::AbstractVector{<:Number}) =
    evaluate(H, x, t, p)

as_homotopy(H::AbstractHomotopy) = H

const HomotopyLike = Union{AbstractHomotopy, Homotopy}

# The system that `H` is tracked as: its one parameter, the path parameter `t`,
# moves from `1` to `0`.
function path_system(H::Homotopy)::System
    np = nparameters(H)
    np == 0 || throw(
        ArgumentError(
            "tracking requires a parameter-free homotopy, but this one has $np " *
                "parameter(s). Fix them first with `fix_parameters(H, p)`.",
        ),
    )
    return H.system
end

as_homotopy(H::Homotopy)::ParameterHomotopy =
    ParameterHomotopy(system_evaluator(path_system(H)), ComplexF64[1] => ComplexF64[0])
