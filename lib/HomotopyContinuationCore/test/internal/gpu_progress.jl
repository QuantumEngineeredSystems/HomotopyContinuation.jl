using Test
using KernelAbstractions: KernelAbstractions
using HomotopyContinuationCore: HomotopyContinuationCore, @var, System, TotalDegree,
    GPUExecutor, ThreadedExecutor, init, npaths, make_progress, track_paths

@testset "device and fallback batches advance one progress bar" begin
    @var x y
    F = System([(x - 1)^2 * (x^2 + 3), x * y - 2 + y^3])
    exec = GPUExecutor(
        KernelAbstractions.CPU(); fallback = ThreadedExecutor(), min_gpu_paths = 1,
        batch_size = 2,
    )
    it = init(F, TotalDegree(); executor = exec, seed = UInt32(42), show_progress = false)
    n = npaths(it)
    progress = redirect_stdout(() -> make_progress(n), devnull)
    track_paths(it.cache, collect(1:n), progress)
    @test progress.counter == n
end
