"""
    HomotopyContinuationCertification

A posteriori certification of the solutions HomotopyContinuationCore computes:
[`certify`](@ref) proves with interval arithmetic that a candidate approximates a
unique true solution, and decides whether that solution is real and whether two
candidates approximate the same one.
"""
module HomotopyContinuationCertification

# A separate package, so that the Arblib binary dependency stays out of the core
# package and its first-use latency.

using Printf: Printf
using Random: Random
using ProgressMeter: ProgressMeter
using LinearAlgebra: LinearAlgebra

using Arblib: Arblib, AcbMatrix, AcbRef, AcbRefVector, AcbRefMatrix, ArbRef, Mag
using CertifiedIntervals:
    Interval, IComplexF64,
    mid, rad, mag, isinterior, isbounded, sqr, inf_norm_bound,
    RumpComplexWorkspace, sqr_mul!, sqr_mul_rump!,
    SolutionRelation, box_contains_point, box_relation
using EnumX: @enumx
using IntervalTrees: IntervalTrees
using PrecompileTools: @compile_workload

using HomotopyContinuationCore:
    System, SlicedSystem, Expression, expressions, variables,
    subs,
    nparameters, parameters,
    instruction_sequences,
    newton, NewtonCache, accuracy, residual,
    PathResult, AbstractSolutionResult, TotalDegree, solve,
    ResultIterator, selection, restrict, is_success, is_singular, npaths,
    foreach_path, replay_ntasks,
    make_progress, NoProgress, next_progress!,
    AbstractExecutor, SerialExecutor, ThreadedExecutor, GPUExecutor, ntasks,
    PathWork, WorkerPool, map_paths

using StraightLinePrograms: InstructionSequence, Interpreter,
    AbstractTapeBackend, InPlaceInterpreter,
    execute!, execute_jacobian!, reset_tape!,
    check_tape_backend, op_sqr, has_real_coefficients, variable
import StraightLinePrograms: allocate_tape, allocate_element,
    tape_set!, tape_constant!, tape_apply!

import HomotopyContinuationCore: is_real, solution, solutions, real_solutions, nsolutions, clusters,
    statistics, return_code, path_worker

include("interval_arblib.jl")
include("acb_interpreter.jl")
include("certification.jl")
include("certification_arb.jl")
include("iterator_certification.jl")
include("statistics.jl")
include("membership.jl")
include("precompile.jl")

export certify, Certification, certificates, enclosure, CertifiedDuplicates,
    certify_membership, CertifiedMembershipCode, is_complex, is_positive

public IteratorCertification, krawczyk_enclosure, DistinctCertifiedSolutions,
    add_solution!, add_solutions!, AddSolutionCode, solution_candidate
public CertificationResult, IteratorCertificationResult, CertifiedMembershipResult
public SolutionCertificate, ExtendedSolutionCertificate, CertificationCache,
    BSPPartition, bsp, write_certificates, certificate_index

end
