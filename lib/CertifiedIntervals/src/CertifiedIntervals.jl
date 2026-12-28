"""
    CertifiedIntervals

Pure-Julia, zero-Arblib outward-rounded IEEE-754 interval arithmetic (`Interval`,
`IntervalF64`, `IComplex`, `IComplexF64`), `StraightLinePrograms` interpreter hooks,
thread-safe Rump BLAS-3 midpoint-radius interval matrix multiplication, and sound
uniqueness-box Krawczyk primitives.
"""
module CertifiedIntervals

using EnumX: @enumx
using LinearAlgebra: LinearAlgebra, BLAS
using Printf: Printf
import StraightLinePrograms: op_sqr, op_cb, op_pow_int, tape_constant

include("interval_arithmetic.jl")
include("linalg.jl")
include("krawczyk.jl")

public Interval, IntervalF64, IComplex, IComplexF64
public round_up, round_down, mid, diam, rad, mag, mig, hull
public isinterior, isbounded, sqr, inf_norm_bound, inverse_norm_bound
public RUMP_MUL_MIN, RumpRealWorkspace, RumpComplexWorkspace
public sqr_mul!, sqr_mul_rump!
public SolutionRelation, KrawczykStatus
public box_contains, box_overlaps, box_contains_point, box_relation

end # module
