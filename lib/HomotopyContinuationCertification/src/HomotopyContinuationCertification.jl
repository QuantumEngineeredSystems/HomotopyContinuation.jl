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

import MultivariatePolynomials as MP

using Arblib: Arblib, AcbMatrix, AcbRef, AcbRefVector, AcbRefMatrix, ArbRef, Mag
using EnumX: @enumx
using IntervalTrees: IntervalTrees
using Moshi.Match: @match
using PrecompileTools: @compile_workload

using HomotopyContinuationCore:
    System, Expression, AffineSubspace, SlicedSystem, AffineChart, chart, system, expressions, variables,
    subs, nvariables,
    nparameters, parameters,
    instruction_sequences,
    newton, NewtonCache, solution, accuracy, residual,
    PathResult, AbstractSolutionResult, TotalDegree, solve,
    ResultIterator, selection, restrict, is_success, is_singular, npaths,
    foreach_path, replay_ntasks,
    make_progress, make_progress_spinner, NoProgress, next_progress!,
    AbstractExecutor, SerialExecutor, ThreadedExecutor, ntasks,
    PathWork, WorkerPool, map_paths, StepReport, NoStop
using MonodromyHomotopy:
    MonodromyHomotopy,
    base_point, MonodromyResult, Monodromy,
    AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode,
    CertifiedDuplicates

# The arbitrary-precision interpreter mirrors the tape's operation vocabulary.
using StraightLinePrograms: InstructionSequence, Instruction, Interpreter, execute!,
    ExecRun, ExecRunT, OpType, op_call, generate_run_arms,
    compile_exec_runs, has_real_coefficients, variable
import StraightLinePrograms: tape_constant

import HomotopyContinuationCore: is_real, solution, solutions, real_solutions, nsolutions, clusters,
    statistics, return_code, path_worker

include("interval_arithmetic.jl")
include("interval_arblib.jl")
include("acb_interpreter.jl")
include("certification.jl")
include("certification_arb.jl")
include("iterator_certification.jl")
include("statistics.jl")
include("monodromy_certification.jl")
include("membership.jl")
include("precompile.jl")

export certify, Certification, IteratorCertification,
    CertificationResult, IteratorCertificationResult, DistinctCertifiedSolutions,
    certificates, clusters, solution_candidate, enclosure, krawczyk_enclosure,
    is_real, is_complex, is_positive, solution,
    solutions, real_solutions, nsolutions, statistics,
    add_solution!, add_solutions!, AddSolutionCode, CertifiedDuplicates,
    certify_membership, CertifiedMembershipCode, return_code

public CertifiedMembershipResult
public SolutionCertificate, ExtendedSolutionCertificate, CertificationCache,
    BSPPartition, bsp, write_certificates, certificate_index
public Interval, IComplex, IComplexF64, mid, diam, rad, mag, mig, hull, isinterior, sqr,
    inf_norm_bound
public AcbInterpreter, acb_execute!, acb_execute_jacobian!, setprecision!

end
