"""
    HomotopyContinuationCertification

A posteriori certification of the solutions HomotopyContinuation computes:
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

using Arblib: Arblib, AcbMatrix, AcbRefVector, AcbRefMatrix, Mag
using EnumX: @enumx
using IntervalTrees: IntervalTrees
using OhMyThreads: @tasks, @set, @local
using Moshi.Match: @match
using SciMLPublic: @public

using HomotopyContinuation:
    HomotopyContinuation,
    System, AffineSubspace, SlicedSystem, chart, system, expressions, variables,
    nparameters, parameters, base_point,
    InstructionSequence, Interpreter, execute!, instruction_sequences,
    newton, NewtonCache, solution, accuracy, residual,
    PathResult, MonodromyResult, AbstractSolutionResult,
    AbstractCertifiedSolutions, AbstractCertifiedCandidate, AddSolutionCode,
    CertifiedDuplicates, ResultIterator, selection, restrict, is_success, is_singular, npaths,
    foreach_path, replay_ntasks,
    make_progress, make_progress_spinner, NoProgress, next_progress!,
    AbstractExecutor, SerialExecutor, ThreadedExecutor, ntasks

# The arbitrary-precision interpreter mirrors the tape's operation vocabulary.
using StraightLinePrograms:
    ExecInstruction, ExecInstructionT, OpType, op_call, generate_execute_arms,
    compile_exec_instructions

import HomotopyContinuation: is_real, solution, solutions, real_solutions, nsolutions, clusters,
    statistics

include("interval_arithmetic.jl")
include("interval_arblib.jl")
include("acb_interpreter.jl")
include("certification.jl")
include("certification_arb.jl")
include("iterator_certification.jl")
include("statistics.jl")
include("monodromy_certification.jl")

export certify, Certification, IteratorCertification,
    CertificationResult, IteratorCertificationResult, DistinctCertifiedSolutions,
    certificates, clusters, solution_candidate, enclosure, krawczyk_enclosure,
    is_real, is_complex, is_positive, solution,
    solutions, real_solutions, nsolutions, statistics,
    add_solution!, add_solutions!, AddSolutionCode, CertifiedDuplicates

@public SolutionCertificate, ExtendedSolutionCertificate, CertificationCache,
    BSPPartition, bsp, show_straight_line_program, write_certificates, certificate_index

end
