module DistributedWorkloads

# Distributed workloads, kept separate from `workloads/workloads.jl` so the core
# workloads and `make ttfx` do not load the `Distributed` weakdep extension.

using Distributed: Distributed
using HomotopyContinuation
using HomotopyContinuation: CompileMode

const SEED = UInt32(0x1234)

function square_system(mode)
    @polyvar x y
    return System(
        [x^2 + y - 1, x * y - 0.5];
        variables = [x, y],
        compile = mode,
    )
end

const WORKLOADS = (
    :total_degree_interpreted_distributed,
    :polyhedral_interpreted_distributed,
)

workloads() = WORKLOADS

run(name::Symbol) = run(Val(name))

function run(::Val{:total_degree_interpreted_distributed})
    exec = DistributedExecutor([Distributed.myid()]; ntasks = 1)
    return solve(
        square_system(CompileMode.INTERPRETED),
        TotalDegree(); executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:polyhedral_interpreted_distributed})
    exec = DistributedExecutor([Distributed.myid()]; ntasks = 1)
    return solve(
        square_system(CompileMode.INTERPRETED),
        Polyhedral(); executor = exec, seed = SEED, show_progress = false,
    )
end

end
