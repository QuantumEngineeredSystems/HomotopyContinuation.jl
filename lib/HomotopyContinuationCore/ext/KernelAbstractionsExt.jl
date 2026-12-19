module KernelAbstractionsExt

using Adapt: Adapt, adapt
using DoubleDoubles: DoubleF64, DoubleF32
using KernelAbstractions: KernelAbstractions, Backend, allocate, synchronize,
    @kernel, @index, @Const, @localmem, @synchronize
using StraightLinePrograms: execute_runs_soa!, execute_runs_dual_soa!,
    execute_runs_alg_soa!, execute_runs_alg_dual_soa!, op_inv
using HomotopyContinuationCore: HomotopyContinuationCore as HCN

include("KernelAbstractionsExt/types.jl")
include("KernelAbstractionsExt/linalg.jl")
include("KernelAbstractionsExt/eval.jl")
include("KernelAbstractionsExt/step_helpers.jl")
include("KernelAbstractionsExt/kernels.jl")
include("KernelAbstractionsExt/mixed_extended_kernels.jl")
include("KernelAbstractionsExt/monodromy_kernels.jl")
include("KernelAbstractionsExt/endgame_kernels.jl")
include("KernelAbstractionsExt/driver.jl")
include("KernelAbstractionsExt/f32_endgame_driver.jl")
include("KernelAbstractionsExt/monodromy_driver.jl")

end
