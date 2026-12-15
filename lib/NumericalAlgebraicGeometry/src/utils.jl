# The systems a witness set is computed for; each is rebuilt symbolically first.
const SystemInput = Union{System, CompositionSystem, FixedParameterSystem}

function check_no_variable_groups(F::System, route::String)::Nothing
    length(variable_groups(F)) <= 1 || throw(
        ArgumentError("$route does not support systems with variable groups."),
    )
    return nothing
end

function check_witness_system(F::System, route::String)::Nothing
    check_no_variable_groups(F, route)
    check_parameter_free(F, route)
    return nothing
end

# Where a component is nearly flat at its points, a longer step makes the curvature a
# missing point leaves larger. Far from its points it can lose paths, and then the
# slice at the points' own step decides alone.
const LONG_STEP = 10.0
