module KernelAbstractionsExt

using Adapt: Adapt, adapt
using KernelAbstractions: KernelAbstractions, Backend, allocate, synchronize,
    @kernel, @index, @Const
using StraightLinePrograms: execute_instruction_soa!, execute_instruction_dual_soa!,
    execute_instruction_alg_soa!, execute_instruction_alg_dual_soa!, op_inv
using HomotopyContinuationCore: HomotopyContinuationCore as HCN

include("KernelAbstractionsExt/types.jl")
include("KernelAbstractionsExt/linalg.jl")
include("KernelAbstractionsExt/eval.jl")
include("KernelAbstractionsExt/kernels.jl")
include("KernelAbstractionsExt/driver.jl")

end
