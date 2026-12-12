# The systems a witness set is computed for; each is rebuilt symbolically first.
const SystemInput = Union{System, CompositionSystem, FixedParameterSystem}

# Unannotated: `::System` would assert the UnionAll and lose the concrete parameters
# that `WitnessSet{S}` return types depend on.
as_system(F::System) = F
as_system(F::Union{CompositionSystem, FixedParameterSystem})::System = System(F)

check_option(ok::Bool, name::Symbol, value, requirement::String)::Nothing =
    ok ? nothing : throw(ArgumentError("`$name` must be $requirement, got $value."))

function check_no_variable_groups(F::System, route::String)::Nothing
    isempty(variable_groups(F)) || throw(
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

with_seed(run::RunSettings, s::UInt32)::RunSettings =
    RunSettings(executor(run), s, show_progress(run))

# A stage runs on the caller's executor, quietly under the caller's display.
without_progress(run::RunSettings)::RunSettings =
    RunSettings(executor(run), seed(run), false)

nested_run(run::RunSettings, s::UInt32)::RunSettings = RunSettings(executor(run), s, false)

# The rows `A x - b` of the extrinsic description of `L`.
function slice_equations(L::LinearSubspace, vars::AbstractVector)
    E = extrinsic(L)
    return [
        sum(E.A[i, j] * vars[j] for j in eachindex(vars)) - E.b[i] for i in axes(E.A, 1)
    ]
end
