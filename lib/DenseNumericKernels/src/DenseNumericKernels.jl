"""
    DenseNumericKernels

Allocation-free dense linear algebra and norm kernels for numerical homotopy
continuation: [`MatrixWorkspace`](@ref) (split LU and QR factorization,
Skeel row scaling, double-double iterative refinement, infinity-norm condition
estimation), [`Jacobian`](@ref), and [`InfNorm`](@ref) /
[`EuclideanNorm`](@ref) / [`WeightedNorm`](@ref).
"""
module DenseNumericKernels

using LinearAlgebra: LinearAlgebra
using FixedSizeArrays: FixedSizeArrays
using DoubleDoubles: ComplexDF64

"""
    FSVec{T}

Alias for `FixedSizeArrays.FixedSizeVectorDefault{T}`, the concrete fixed-size
vector type used across `DenseNumericKernels`.
"""
const FSVec{T} = FixedSizeArrays.FixedSizeVectorDefault{T}

"""
    FSMat{T}

Alias for `FixedSizeArrays.FixedSizeMatrixDefault{T}`, the concrete fixed-size
matrix type used across `DenseNumericKernels`.
"""
const FSMat{T} = FixedSizeArrays.FixedSizeMatrixDefault{T}

"""
    fast_abs(z)

Fast complex modulus via `sqrt(abs2(z))`, returning `NaN` for negative squared
modulus and delegating to `abs` for real arguments.
"""
@inline function fast_abs(z::Complex{T}) where {T <: AbstractFloat}
    d = abs2(z)
    return d < zero(T) ? T(NaN) : sqrt(d)
end
fast_abs(z::Complex) = sqrt(abs2(z))
fast_abs(x::Real) = abs(x)

"""
    nanmin(a, b)

Return the minimum of `a` and `b`, ignoring `NaN` when the other argument is not `NaN`.
"""
nanmin(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))

# Squared modulus window `[2^-996, 2^996)` where `z / |z|^2` cannot overflow,
# underflow to subnormals, or produce spurious NaN.
const FAST_WINDOW_LOW = reinterpret(UInt64, 0x1p-996)
const FAST_WINDOW_SPAN = reinterpret(UInt64, 0x1p996) - FAST_WINDOW_LOW

@inline in_fast_window(d::Float64)::Bool =
    reinterpret(UInt64, d) - FAST_WINDOW_LOW < FAST_WINDOW_SPAN

@inline function fast_inv(z::ComplexF64)::ComplexF64
    d = abs2(z)
    in_fast_window(d) || return inv(z)
    return Complex(real(z) / d, -imag(z) / d)
end

"""
    init!(obj, args...)

Reset mutable numerical state `obj` for a new computation.
"""
function init! end

"""
    update!(obj, args...)

Update mutable numerical state `obj` in place from a new observation.
"""
function update! end

include("norms.jl")
include("linear_algebra.jl")

"""
    satisfies_triangle_inequality(distance) -> Bool

Return `true` when `distance` is a metric satisfying the triangle inequality so
spatial-tree searches can prune subtrees safely. Defaults to `false`; `InfNorm`,
`EuclideanNorm`, and `WeightedNorm` return `true`.
"""
satisfies_triangle_inequality(_)::Bool = false
satisfies_triangle_inequality(::InfNorm)::Bool = true
satisfies_triangle_inequality(::EuclideanNorm)::Bool = true
satisfies_triangle_inequality(::WeightedNorm)::Bool = true

export InfNorm, EuclideanNorm, WeightedNorm, satisfies_triangle_inequality
export MatrixWorkspace, updated!, factorize!, iterative_refinement!
export skeel_row_scaling!, apply_row_scaling!

public FSVec, FSMat, fast_abs, nanmin, init!, update!
public Jacobian
public copy_df64!, residual!, refinement_step!, refinement_step_with_norm!
public reflector!, reflectorApply!, ldiv_adj_upper!
public frobenius_ldiv_diff_norm2!, inf_norm_matrix, scaled_inverse_inf_norm_est!
public ExtendedLinearWorkspace, extended_factorize!, extended_ldiv!
public dd_abs, dd_lu_factor!, dd_lu_solve!

end # module
