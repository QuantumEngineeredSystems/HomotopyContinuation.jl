# The systems a witness set is computed for; each is rebuilt symbolically first.
const SystemInput = Union{System, CompositionSystem, FixedParameterSystem}

as_system(F::System)::System = F
as_system(F::Union{CompositionSystem, FixedParameterSystem})::System = System(F)

as_complex_subspace(L::AffineSubspace{ComplexF64})::AffineSubspace{ComplexF64} = L
as_complex_subspace(L::AffineSubspace)::AffineSubspace{ComplexF64} =
    convert(AffineSubspace{ComplexF64}, L)

check_option(ok::Bool, name::Symbol, value, requirement::String)::Nothing =
    ok ? nothing : throw(ArgumentError("`$name` must be $requirement, got $value."))

function check_no_variable_groups(F::System, route::String)::Nothing
    length(variable_groups(F)) <= 1 || throw(
        ArgumentError("$route does not support systems with variable groups."),
    )
    return nothing
end

function check_parameter_free(F::System, route::String)::Nothing
    check_no_variable_groups(F, route)
    np = nparameters(F)
    np == 0 || throw(
        ArgumentError(
            "$route requires a parameter-free system, but the system has $np " *
                "parameter(s). Fix them first with `fix_parameters(F, p)`, or track " *
                "from known start solutions with a parameter homotopy " *
                "(`solve(F, Continuation(starts, p₁ => p₀))`).",
        ),
    )
    return nothing
end


# Where a component is nearly flat at its points, a longer step makes the curvature a
# missing point leaves larger. Far from its points it can lose paths, and then the
# slice at the points' own step decides alone.
const LONG_STEP = 10.0

# The rows `A x - b` of the extrinsic description of `L`.
function slice_equations(L::AffineSubspace, vars::AbstractVector)
    E = extrinsic(L)
    return [
        sum(E.A[i, j] * vars[j] for j in eachindex(vars)) - E.b[i] for i in axes(E.A, 1)
    ]
end
