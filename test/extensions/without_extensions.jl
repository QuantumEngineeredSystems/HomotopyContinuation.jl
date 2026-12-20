using Test

# A fresh process, because this test process may already have loaded the extensions'
# trigger packages.
@testset "loads and solves without its extensions" begin
    script = """
    using HomotopyContinuation
    using HomotopyContinuationCore: HomotopyContinuationCore
    Base.get_extension(HomotopyContinuationCore, :DistributedExt) === nothing || error("DistributedExt loaded")
    Base.get_extension(HomotopyContinuationCore, :KernelAbstractionsExt) === nothing || error("KernelAbstractionsExt loaded")
    Base.get_extension(HomotopyContinuation, :SemialgebraicSetsExt) === nothing || error("SemialgebraicSetsExt loaded")
    @var x y
    R = solve(System([x^2 + y^2 - 5, x - y + 1]); seed = UInt32(1), show_progress = false)
    nsolutions(R) == 2 || error("found \$(nsolutions(R)) solutions")
    err = try
        solve(
            System([x^2 - 1]);
            executor = DistributedExecutor(), seed = UInt32(1), show_progress = false,
        )
        nothing
    catch e
        e
    end
    err isa ArgumentError || error("expected ArgumentError, got \$err")
    occursin("Distributed", err.msg) || error("unexpected message: \$(err.msg)")
    gpu_err = try
        solve(
            System([x^2 - 1]);
            executor = GPUExecutor(:dummy), seed = UInt32(1), show_progress = false,
        )
        nothing
    catch e
        e
    end
    gpu_err isa ArgumentError || error("expected ArgumentError, got \$gpu_err")
    occursin("KernelAbstractions", gpu_err.msg) || error("unexpected message: \$(gpu_err.msg)")
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout = devnull, stderr = stderr))
end
