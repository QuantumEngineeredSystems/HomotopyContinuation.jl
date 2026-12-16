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
include("KernelAbstractionsExt/kernels.jl")
include("KernelAbstractionsExt/monodromy_endgame.jl")
include("KernelAbstractionsExt/driver.jl")

end
