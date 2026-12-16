module GPUWorkloads

# GPU executor workloads on `KernelAbstractions.CPU()`, kept separate from
# `workloads/workloads.jl` so the core workloads and `make ttfx` do not load
# `Adapt` or `KernelAbstractions`.

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using HomotopyContinuation
using HomotopyContinuation: SubspaceCoords, fix_parameters

const SEED = UInt32(0x1234)

function square_system()
    @polyvar x y
    return System([x^2 + y - 1, x * y - 0.5]; variables = [x, y])
end

function param_system()
    @polyvar x y a b
    return System([x^2 + y^2 - a, x * y - b]; variables = [x, y], parameters = [a, b])
end

const WORKLOADS = (
    :total_degree_gpu_fp64,
    :total_degree_gpu_mixed,
    :total_degree_gpu_fp32,
    :parameter_sweep_gpu_fp64,
    :parameter_sweep_gpu_mixed,
    :polyhedral_gpu_fp64,
    :polyhedral_gpu_fp32,
    :monodromy_gpu_fp64,
    :monodromy_gpu_fp32,
    :homotopy_gpu_fp64,
    :subspace_intrinsic_gpu_fp64,
    :subspace_extrinsic_gpu_fp64,
)

workloads() = WORKLOADS

run(name::Symbol) = run(Val(name))

function run(::Val{:total_degree_gpu_fp64})
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        square_system(), TotalDegree();
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:total_degree_gpu_mixed})
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.MIXED,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        square_system(), TotalDegree();
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:total_degree_gpu_fp32})
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT32,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        square_system(), TotalDegree();
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:parameter_sweep_gpu_fp64})
    F = param_system()
    p0 = [5.0 + 0im, 2.0 + 0im]
    starts = solutions(
        solve(
            fix_parameters(F, p0), TotalDegree();
            executor = SerialExecutor(), seed = SEED, show_progress = false,
        ),
    )
    targets = [[6.0 + 0im, 2.5 + 0im], [7.0 + 0im, 3.0 + 0im]]
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, ParameterSweep(starts, p0 => targets);
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:parameter_sweep_gpu_mixed})
    F = param_system()
    p0 = [5.0 + 0im, 2.0 + 0im]
    starts = solutions(
        solve(
            fix_parameters(F, p0), TotalDegree();
            executor = SerialExecutor(), seed = SEED, show_progress = false,
        ),
    )
    targets = [[6.0 + 0im, 2.5 + 0im], [7.0 + 0im, 3.0 + 0im]]
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.MIXED,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, ParameterSweep(starts, p0 => targets);
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:polyhedral_gpu_fp64})
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        square_system(), Polyhedral();
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:polyhedral_gpu_fp32})
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT32,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        square_system(), Polyhedral();
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:monodromy_gpu_fp64})
    F = param_system()
    p0 = [5.0 + 0im, 2.0 + 0im]
    starts = solutions(
        solve(
            fix_parameters(F, p0), TotalDegree();
            executor = SerialExecutor(), seed = SEED, show_progress = false,
        ),
    )
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, Monodromy([starts[1]], p0; max_loops_no_progress = 2);
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:monodromy_gpu_fp32})
    F = param_system()
    p0 = [5.0 + 0im, 2.0 + 0im]
    starts = solutions(
        solve(
            fix_parameters(F, p0), TotalDegree();
            executor = SerialExecutor(), seed = SEED, show_progress = false,
        ),
    )
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT32,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, Monodromy([starts[1]], p0; max_loops_no_progress = 2);
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:homotopy_gpu_fp64})
    @var x y t
    H = Homotopy([x^2 + (1 - t) * y - 1, y^2 + (1 - t) * x - 4], t; variables = [x, y])
    starts = [ComplexF64[1.0, 2.0], ComplexF64[-1.0, -2.0]]
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(H, Continuation(starts); executor = exec, seed = SEED, show_progress = false)
end

function subspace_problem()
    @polyvar x y z
    F = System([x^2 + y^2 + z^2 - 1, x * y - z + 0.25]; variables = [x, y, z])
    L1 = AffineSubspace(ComplexF64[1.0 0.3 -0.2], ComplexF64[0.1])
    L2 = AffineSubspace(ComplexF64[0.2 1.0 0.4], ComplexF64[-0.15])
    starts = solutions(
        solve(slice(F, L1), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false),
    )
    return F, starts, L1, L2
end

function run(::Val{:subspace_intrinsic_gpu_fp64})
    F, starts, L1, L2 = subspace_problem()
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, Continuation(starts, L1 => L2; coords = SubspaceCoords.INTRINSIC);
        executor = exec, seed = SEED, show_progress = false,
    )
end

function run(::Val{:subspace_extrinsic_gpu_fp64})
    F, starts, L1, L2 = subspace_problem()
    exec = GPUExecutor(
        KernelAbstractions.CPU();
        precision = GPUPrecision.FLOAT64,
        fallback = SerialExecutor(),
        min_gpu_paths = 1,
        workgroup_size = 64,
    )
    return solve(
        F, Continuation(starts, L1 => L2; coords = SubspaceCoords.EXTRINSIC);
        executor = exec, seed = SEED, show_progress = false,
    )
end

end
