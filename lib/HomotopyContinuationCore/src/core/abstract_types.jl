abstract type AbstractSystem end

"""
    AbstractHomotopy

Interface for a user-defined homotopy `H(x, t)`. A subtype must implement
`size(H) == (nequations, nvariables)` and the mutating evaluation methods

    evaluate!(u, H, x, t)
    evaluate_and_jacobian!(u, U, H, x, t)
    taylor!(u, Val(k), H, tx, t)

for Taylor orders `k = 1, 2, 3`. User-defined subtypes should accept ordinary
`AbstractVector` / `AbstractMatrix` arguments rather than HomotopyContinuation's
private fixed-size storage types (internal and companion subtypes wrapping
`StraightLinePrograms.Evaluator` receive `StraightLinePrograms.FSVec` / `FSMat`
buffers directly from `HomotopyEvaluator`). During residual refinement, `x` may
carry extended-precision scalar values, so implementations should not
unnecessarily restrict its element type.

A subtype may name its variables by defining `variables(H)`; the default is an
empty vector. For a parameterized custom homotopy, define `parameters(H)` (or
`nparameters(H)` directly) and the corresponding methods with a final parameter vector `p`, then
bind values with [`fix_parameters`](@ref) before tracking.

[`set_solution!`](@ref) and [`get_solution!`](@ref) are optional coordinate
transforms and default to copying their input. Parallel solves rebuild custom
homotopies per task with [`clone_homotopy`](@ref), which defaults to `deepcopy`;
subtypes holding shared immutable kernels or non-deepcopyable state should define
a [`clone_homotopy`](@ref) method, or track with `executor = SerialExecutor()`.
"""
abstract type AbstractHomotopy end

function Base.size(::AbstractSystem)::Tuple{Int, Int}
    error("size(::AbstractSystem) must be implemented by subtypes")
end

function Base.size(::AbstractHomotopy)::Tuple{Int, Int}
    error("size(::AbstractHomotopy) must be implemented by subtypes")
end

"""
    nparameters(F::AbstractSystem) -> Int

Number of parameters. Default: 0.
"""
nparameters(::AbstractSystem)::Int = 0

"""
    evaluate!(u, H, x, t) -> nothing
    evaluate!(u, H, x, t, p) -> nothing

Write the value `H(x, t)` of the homotopy `H` into the complex vector `u`, one
entry per equation. The second form takes the parameter values `p` of a
parameterized homotopy. `x` may hold extended-precision complex entries during
residual refinement; `u` holds `ComplexF64` entries.

This is the in-place kernel a user-defined [`AbstractHomotopy`](@ref) implements;
[`evaluate`](@ref) is the allocating call for systems and homotopies.
"""
function evaluate! end

"""
    evaluate_and_jacobian!(u, U, H, x, t) -> nothing
    evaluate_and_jacobian!(u, U, H, x, t, p) -> nothing

Write the value `H(x, t)` into the complex vector `u` and the Jacobian of `H` in
`x` into the complex matrix `U`, both in one call because they share most of the
work. The second form takes the parameter values `p` of a parameterized
homotopy.

This is the in-place kernel a user-defined [`AbstractHomotopy`](@ref) implements;
[`jacobian`](@ref) is the allocating call for systems and homotopies.
"""
function evaluate_and_jacobian! end

"""
    taylor!(u, Val(K), H, tx, t) -> nothing
    taylor!(u, Val(K), H, tx, t, p) -> nothing

Write into the complex vector `u` the coefficient of `s^K` of
`s ↦ H(x(s), t + s)`, for `K = 1, 2, 3`, where `x(s)` is the series given by `tx`.

- `K = 1`: `tx` is the point `x` itself, a plain vector, and `u` is the
  derivative `∂H/∂t(x, t)`.
- `K = 2, 3`: `tx` is a [`TaylorVector`](@ref) holding the coefficients
  `x₀, …, x_K` of `x(s)`. The predictor passes `x_K = 0` and solves for it.

The second form takes the parameter values `p` of a parameterized homotopy.
This is the in-place kernel a user-defined [`AbstractHomotopy`](@ref) implements
for the predictor.
"""
function taylor! end

# Rebuild `F` with its own mutable state; read-only data may be shared.
function clone_system end

# `deepcopy` is safe since the `SystemEvaluator` hook rebuilds tapes; a method that
# shares the read-only data is faster.
clone_system(F::AbstractSystem) = deepcopy(F)

Base.size(H::AbstractHomotopy, i::Integer)::Int = size(H)[i]
Base.length(H::AbstractHomotopy)::Int = size(H, 1)

"""Number of variables tracked by `H`, inferred from `size(H)`."""
nvariables(H::AbstractHomotopy)::Int = size(H, 2)

"""Symbolic variables of `H`. A homotopy that does not name its variables returns none."""
variables(::AbstractHomotopy)::Vector{Expression} = Expression[]

"""Symbolic external parameters of `H`. Parameter-free homotopies return none."""
parameters(::AbstractHomotopy)::Vector{Expression} = Expression[]

"""Number of external parameters of `H`, inferred from `parameters(H)`."""
nparameters(H::AbstractHomotopy)::Int = length(parameters(H))

"""Variable groups of `H`. The default is no grouping metadata."""
variable_groups(::AbstractHomotopy)::Vector{Vector{Int}} = Vector{Int}[]

"""
    set_solution!(x, H::AbstractHomotopy, y, t) -> nothing

Map an external representative `y` to `H`'s internal coordinates at `t`.
The default is an identity copy.
"""
set_solution!(
    x::AbstractVector, ::AbstractHomotopy, y::AbstractVector, ::ComplexF64,
)::Nothing = (copyto!(x, y); nothing)

"""
    get_solution!(out, H::AbstractHomotopy, x, t) -> nothing

Map `H`'s internal coordinates `x` back to the reported representative at `t`.
The default is an identity copy.
"""
get_solution!(
    out::AbstractVector, ::AbstractHomotopy, x::AbstractVector, ::ComplexF64,
)::Nothing = (copyto!(out, x); nothing)

"""
    clone_homotopy(H::AbstractHomotopy) -> AbstractHomotopy

Return a task-local copy of `H` with independent mutable scratch buffers and
evaluators while sharing read-only data such as lowered kernels. Parallel solves
call `clone_homotopy` to construct one homotopy per worker task; the default
falls back to `deepcopy(H)`.
"""
function clone_homotopy end

clone_homotopy(H::AbstractHomotopy) = deepcopy(H)

"""
    residual_in_double_double(H::AbstractHomotopy) -> Bool

Return `true` if `H` supports double-double residual output via
`evaluate!(u::AbstractVector{ComplexDF64}, H, x::AbstractVector{ComplexDF64}, t::ComplexF64)`
for high-precision endpoint classification. Defaults to `false`.
"""
residual_in_double_double(::AbstractHomotopy)::Bool = false

"""
    start_parameters!(H, p) -> nothing

Move the start (`t = 1`) end of `H` to `p`, keeping its target: parameter values
for a [`ParameterHomotopy`](@ref), an [`AffineSubspace`](@ref) for a subspace
homotopy. See [`set_parameters!`](@ref) for both ends at once. A user-defined [`AbstractHomotopy`](@ref) that a parameter sweep
retargets implements it; the default does nothing.
"""
start_parameters!(::AbstractHomotopy, ::AbstractVector)::Nothing = nothing

"""
    target_parameters!(H, q) -> nothing

Move the target (`t = 0`) end of `H` to `q`, keeping its start; otherwise as
[`start_parameters!`](@ref).
"""
target_parameters!(::AbstractHomotopy, ::AbstractVector)::Nothing = nothing
