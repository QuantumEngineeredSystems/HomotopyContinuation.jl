"""
    DoubleDoubles

Double-double arithmetic: [`DoubleF64`](@ref), a number stored as the unevaluated sum of
two `Float64` values with about 31 significant decimal digits, and its complex
counterpart [`ComplexDF64`](@ref).
"""
module DoubleDoubles

using Printf: Printf

include("double_f64.jl")
include("double_f32.jl")

export DoubleF64, ComplexDF64
public DoubleF32, ComplexDF32
public quick_two_sum, two_sum, two_diff, two_prod

end
