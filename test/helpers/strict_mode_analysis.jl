# Shared StrictMode `:typestable` proof helper for root and subpackage
# `strict_mode.jl` scripts. Requires `Test`, `StrictMode`, `StrictModeTest`,
# `compiled_specializations`, and `unexempted_dispatch` (from
# `test/helpers/jet_analysis.jl`) to be in scope.
#
# A specialization that always throws infers `Union{}`, the exact type of a call
# that never returns. Runtime dispatch is accepted only when JET charges every
# site to `exemptions` (or `inherited` for owned upstream packages).
# Callable structs have no instance to analyse by; `jet.jl` covers them.
function typestable_failures(
        mi, targets, exemptions;
        inherited_owners = (), inherited = (),
    )
    f = mi.specTypes.parameters[1]
    isdefined(f, :instance) || return StrictMode.StrictFinding[]
    types = Tuple(mi.specTypes.parameters[2:end])
    findings = StrictModeTest.proof_findings(f.instance, types; guarantees = (:typestable,))
    owners = (targets..., inherited_owners...)
    all_exemptions = isempty(inherited) ? exemptions : merge(inherited, exemptions)
    return filter(findings) do finding
        finding.status === :fail || return false
        startswith(finding.reason, "return type Union{} ") && return false
        dispatch_only = startswith(finding.reason, "internal instability / runtime dispatch (") &&
            !occursin("unoptimized frame", finding.reason)
        return !(dispatch_only && isempty(unexempted_dispatch(mi.specTypes, owners, all_exemptions)))
    end
end

function test_strict_mode_workloads(
        run, workloads, targets, exemptions;
        label::AbstractString = "StrictMode",
        inherited_owners = (),
        inherited = (),
        ignore = Returns(false),
    )
    for workload in workloads
        @info "$label workload" workload
        run(Val(workload))
    end
    specializations = compiled_specializations(targets)
    @testset "every compiled specialization is typestable ($label)" begin
        @info "typestable checks $(length(specializations)) specialization(s)"
        @test !isempty(specializations)
        failures = filter(
            !ignore,
            mapreduce(
                mi -> typestable_failures(
                    mi, targets, exemptions;
                    inherited_owners, inherited,
                ),
                vcat,
                specializations,
            ),
        )
        isempty(failures) ||
            @info join(("$(f.func)$(f.signature) at $(f.file):$(f.line): $(f.reason)" for f in failures), "\n")
        @test isempty(failures)
    end
    return specializations
end
