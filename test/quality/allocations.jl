using Test
using AllocCheck: check_allocs
import HomotopyContinuation
import HomotopyContinuationCore as HC
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using DoubleDoubles: DoubleDoubles, ComplexDF64
using StraightLinePrograms: StraightLinePrograms, FSVec, FSMat, TaylorVector
using HomotopyContinuationCore: System, StraightLineHomotopy,
    Tracker, TrackerCode, TrackerOptions,
    NewtonCorrector, CorrectorCode, NewtonCorrectorResult,
    Predictor, PredictionMethod,
    Jacobian, MatrixWorkspace, WeightedNorm,
    EndgameTracker, EndgameCode, EndgameOptions,
    EndgameState, Valuation
using HomotopyContinuationCore: ParameterHomotopy, evaluate!,
    evaluate_and_jacobian!, taylor!, updated!
using DynamicPolynomials: @polyvar
using LinearAlgebra: cond, ldiv!
using Random: Random, MersenneTwister, randn
using FixedSizeArrays: FixedSizeVectorDefault, FixedSizeMatrixDefault

include(joinpath(@__DIR__, "exemptions.jl"))

const REPOSITORY = dirname(dirname(@__DIR__))
const PACKAGE = (
    HomotopyContinuation, HC, PolyhedralHomotopy, MonodromyHomotopy,
    StraightLinePrograms, DoubleDoubles,
)
const FUNCTION_WRAPPERS_DIR = dirname(pathof(parentmodule(HC.FunctionWrapper)))

# ---------------------------------------------------------------------------
# Structural filter for the FunctionWrappers type-erasure boundary
#
# Built-in interpreted evaluation and QR/LU linear algebra do not use
# FunctionWrappers, so pure kernels are asserted with raw `check_allocs`.
# Functions taking `HomotopyEvaluator` or `SystemEvaluator` traverse closed
# sum types whose `Custom` / `Kernels` arms invoke
# `FunctionWrappers`, whose cold `reinit_wrapper` branch and `do_ccall`
# trigger AllocCheck findings without allocating at runtime.
#
# Rather than matching substrings on `string(a)`, we inspect `a.backtrace`
# structurally: a finding is accepted only when it originates inside
# `FunctionWrappers` BEFORE any package frame, and any enclosing package
# frame belongs to `FUNCTION_WRAPPER_BOUNDARIES` (derived from `exemptions.jl`).
# ---------------------------------------------------------------------------

function _frame_method(sf::Base.StackTraces.StackFrame)
    li = sf.linfo
    return li isa Core.MethodInstance && li.def isa Method ? li.def : nothing
end

function _is_exempt_functionwrapper_boundary(a)::Bool
    hasproperty(a, :backtrace) || return false
    bt = a.backtrace
    fw_idx = findfirst(sf -> startswith(string(sf.file), FUNCTION_WRAPPERS_DIR), bt)
    fw_idx === nothing && return false
    hc_idx = findfirst(bt) do sf
        m = _frame_method(sf)
        return m !== nothing && m.module in PACKAGE
    end
    # If a package frame appears inside (before) the FunctionWrappers frame, the
    # allocation happened in our code, not inside FunctionWrappers.
    hc_idx !== nothing && hc_idx < fw_idx && return false
    if hc_idx === nothing
        m = _frame_method(bt[fw_idx])
        return m !== nothing && m.name === :reinit_wrapper
    end
    m = _frame_method(bt[hc_idx])
    path = relpath(string(m.file), REPOSITORY)
    return (m.name, path) in FUNCTION_WRAPPER_BOUNDARIES
end

function _unexempted_allocs(f, types; ignore_throw::Bool = true, quiet::Bool = false)
    allocs = check_allocs(f, types; ignore_throw)
    real = filter(!_is_exempt_functionwrapper_boundary, allocs)
    if !isempty(real) && !quiet
        println(
            "  Found $(length(real)) unexempted allocation site(s) " *
                "($(length(allocs) - length(real)) FunctionWrappers boundary filtered):",
        )
        for a in real
            println("    ", a)
            println()
        end
    end
    return real
end

# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------

module AllocCheckNegativeControl
    import HomotopyContinuationCore as HC

    allocating_vec(n::Int) = zeros(Float64, n)
    # Takes a FunctionWrapper argument so the old string-substring filter would
    # have hidden this allocation; the structural backtrace filter must catch it.
    allocating_with_fw_arg(::HC.HomEvalFW, n::Int) = zeros(Float64, n)
end

@testset "AllocCheck negative controls" begin
    @test !isempty(_unexempted_allocs(AllocCheckNegativeControl.allocating_vec, (Int,); quiet = true))
    @test !isempty(
        _unexempted_allocs(
            AllocCheckNegativeControl.allocating_with_fw_arg, (HC.HomEvalFW, Int); quiet = true,
        )
    )
end

# ---------------------------------------------------------------------------
# Tests: raw zero-allocation proofs (no FunctionWrappers on the call graph)
# ---------------------------------------------------------------------------

@testset "AllocCheck: zero-allocation pure kernels (unfiltered)" begin

    @testset "Norms" begin
        @test isempty(check_allocs(HC.InfNorm(), (FSVec{ComplexF64},); ignore_throw = true))
        @test isempty(check_allocs(HC.InfNorm(), (FSVec{Float64},); ignore_throw = true))
        @test isempty(check_allocs(HC.InfNorm(), (FSVec{ComplexF64}, FSVec{ComplexF64}); ignore_throw = true))
        @test isempty(check_allocs(WeightedNorm(1), (FSVec{ComplexF64},); ignore_throw = true))
        @test isempty(
            check_allocs(
                WeightedNorm(1), (FSVec{ComplexF64}, FSVec{ComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(check_allocs(HC.update!, (WeightedNorm, FSVec{ComplexF64}); ignore_throw = true))
        @test isempty(check_allocs(HC.init!, (WeightedNorm, FSVec{ComplexF64}); ignore_throw = true))
    end

    @testset "Linear algebra" begin
        @test isempty(check_allocs(HC.factorize!, (MatrixWorkspace,); ignore_throw = true))
        @test isempty(
            check_allocs(
                ldiv!, (FSVec{ComplexF64}, MatrixWorkspace, FSVec{ComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                ldiv!, (FSVec{ComplexF64}, Jacobian, FSVec{ComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                ldiv!, (FSVec{ComplexF64}, Jacobian, FSVec{ComplexF64}, WeightedNorm);
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                HC.skeel_row_scaling!, (MatrixWorkspace, FSVec{Float64});
                ignore_throw = true,
            )
        )
        @test isempty(check_allocs(HC.apply_row_scaling!, (MatrixWorkspace,); ignore_throw = true))
        @test isempty(
            check_allocs(
                HC.iterative_refinement!,
                (FSVec{ComplexF64}, MatrixWorkspace, FSVec{ComplexF64}, WeightedNorm, Float64, Int);
                ignore_throw = true,
            )
        )
        @test isempty(check_allocs(cond, (MatrixWorkspace,); ignore_throw = true))
        @test isempty(check_allocs(HC.extended_factorize!, (HC.ExtendedLinearWorkspace,); ignore_throw = true))
        @test isempty(check_allocs(HC.extended_ldiv!, (HC.ExtendedLinearWorkspace,); ignore_throw = true))
    end

    # The compiled arms reach the exempt `FunctionWrapper` boundaries.
    @testset "Evaluator" begin
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (FSVec{ComplexF64}, StraightLinePrograms.Evaluator, FSVec{ComplexF64}, FSVec{ComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (FSVec{ComplexF64}, StraightLinePrograms.Evaluator, FSVec{ComplexDF64}, FSVec{ComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexF64}, FSMat{ComplexF64}, StraightLinePrograms.Evaluator,
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                );
                ignore_throw = true,
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            @test isempty(
                _unexempted_allocs(
                    HC.taylor!,
                    (
                        FSVec{ComplexF64}, V, StraightLinePrograms.Evaluator,
                        TaylorVector{N, ComplexF64}, FSVec{ComplexF64},
                    );
                    ignore_throw = true,
                )
            )
        end
        @test isempty(
            check_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexDF64}, FSMat{ComplexDF64}, StraightLinePrograms.Evaluator,
                    FSVec{ComplexDF64}, FSVec{ComplexDF64},
                );
                ignore_throw = true,
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            @test isempty(
                check_allocs(
                    HC.taylor!,
                    (
                        FSVec{ComplexDF64}, V, StraightLinePrograms.Evaluator,
                        TaylorVector{N, ComplexDF64}, TaylorVector{N, ComplexDF64},
                    );
                    ignore_throw = true,
                )
            )
        end
        @test isempty(
            check_allocs(
                StraightLinePrograms.execute_batch!,
                (
                    Matrix{ComplexF64}, StraightLinePrograms.BatchInterpreter,
                    Matrix{ComplexF64},
                );
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                StraightLinePrograms.execute_batch!,
                (
                    Matrix{ComplexF64}, Array{ComplexF64, 3},
                    StraightLinePrograms.BatchInterpreter,
                    Matrix{ComplexF64}, Matrix{ComplexF64},
                );
                ignore_throw = true,
            )
        )
    end

    @testset "Predictor pure kernels" begin
        @test isempty(
            check_allocs(
                HC.predict!, (FSVec{ComplexF64}, Predictor, ComplexF64);
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                HC.compute_local_error!,
                (Predictor, FSVec{ComplexF64}, FSVec{ComplexF64}, WeightedNorm, Float64);
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                HC.cubic_hermite!,
                (
                    FSVec{ComplexF64}, TaylorVector{2, ComplexF64}, Float64, Float64,
                    TaylorVector{2, ComplexF64}, Float64, Float64, Float64,
                );
                ignore_throw = true,
            )
        )
    end

    @testset "Valuation" begin
        @test isempty(check_allocs(HC.update!, (Valuation, Predictor, Float64); ignore_throw = true))
        @test isempty(check_allocs(HC.estimate_winding_number, (Valuation, Int, Int); ignore_throw = true))
    end

    @testset "Endgame pure kernels" begin
        @test isempty(check_allocs(HC.check_finite!, (EndgameTracker,); ignore_throw = true))
        @test isempty(check_allocs(HC.add_sample!, (EndgameTracker, Int); ignore_throw = true))
        @test isempty(check_allocs(HC.predict_endpoint!, (EndgameTracker,); ignore_throw = true))
        @test isempty(check_allocs(HC.scaled_cond, (MatrixWorkspace, FSVec{Float64}); ignore_throw = true))
        @test isempty(
            check_allocs(
                HC.max_relative_residual, (FSVec{ComplexF64}, FSMat{ComplexF64}, FSVec{Float64});
                ignore_throw = true,
            )
        )
    end
end

# ---------------------------------------------------------------------------
# Tests: evaluator-crossing hot paths (only FunctionWrappers boundary frames
# listed in `FUNCTION_WRAPPER_BOUNDARIES` are accepted)
# ---------------------------------------------------------------------------

@testset "AllocCheck: zero-allocation evaluator-crossing hot paths" begin

    @testset "Predictor update!" begin
        @test isempty(
            _unexempted_allocs(
                HC.update!, (Predictor, HC.HomotopyEvaluator, FSVec{ComplexF64}, ComplexF64, Jacobian, WeightedNorm),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.update!,
                (Predictor, HC.HomotopyEvaluator, FSVec{ComplexF64}, ComplexF64, Jacobian, WeightedNorm, Bool, Bool),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.extended_predictor!,
                (Predictor, HC.HomotopyEvaluator, FSVec{ComplexF64}, ComplexF64, Int),
            )
        )
    end

    @testset "Newton corrector" begin
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_residual!,
                (NewtonCorrector, HC.HomotopyEvaluator, FSVec{ComplexF64}, ComplexF64, Bool),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.linearize!,
                (NewtonCorrector, HC.HomotopyEvaluator, FSVec{ComplexF64}, ComplexF64, Jacobian, Bool),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.extended_prec_refinement_step!,
                (
                    FSVec{ComplexF64}, NewtonCorrector, HC.HomotopyEvaluator,
                    FSVec{ComplexF64}, ComplexF64, Jacobian, WeightedNorm, Bool,
                ),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.newton!,
                (
                    FSVec{ComplexF64}, NewtonCorrector, HC.HomotopyEvaluator, FSVec{ComplexF64},
                    ComplexF64, Jacobian, WeightedNorm, Float64, Float64, Bool, Bool,
                ),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.init_newton!,
                (
                    FSVec{ComplexF64}, NewtonCorrector, HC.HomotopyEvaluator,
                    FSVec{ComplexF64}, ComplexF64, Jacobian, WeightedNorm, Bool,
                ),
            )
        )
    end

    @testset "RandomizedSystem" begin
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (FSVec{ComplexF64}, HC.RandomizedSystem{HC.SystemEvaluator}, FSVec{ComplexF64}, FSVec{ComplexF64}),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (FSVec{ComplexF64}, HC.RandomizedSystem{HC.SystemEvaluator}, FSVec{HC.ComplexDF64}, FSVec{ComplexF64}),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (FSVec{HC.ComplexDF64}, HC.RandomizedSystem{HC.SystemEvaluator}, FSVec{HC.ComplexDF64}, FSVec{ComplexF64}),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexF64}, FSMat{ComplexF64}, HC.RandomizedSystem{HC.SystemEvaluator},
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                ),
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            for P in (FSVec{ComplexF64}, TaylorVector{N, ComplexF64})
                @test isempty(
                    _unexempted_allocs(
                        HC.taylor!,
                        (
                            FSVec{ComplexF64}, V, HC.RandomizedSystem{HC.SystemEvaluator},
                            TaylorVector{N, ComplexF64}, P,
                        ),
                    )
                )
            end
        end
    end

    @testset "AffineChartSystem" begin
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (
                    FSVec{ComplexF64}, HC.AffineChartSystem{HC.SystemEvaluator},
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                ),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexF64}, FSMat{ComplexF64}, HC.AffineChartSystem{HC.SystemEvaluator},
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                ),
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            @test isempty(
                _unexempted_allocs(
                    HC.taylor!,
                    (
                        FSVec{ComplexF64}, V, HC.AffineChartSystem{HC.SystemEvaluator},
                        TaylorVector{N, ComplexF64}, FSVec{ComplexF64},
                    ),
                )
            )
        end
    end

    @testset "LinearRowsSystem" begin
        for X in (ComplexF64, HC.ComplexDF64)
            @test isempty(
                _unexempted_allocs(
                    HC.evaluate!,
                    (
                        FSVec{ComplexF64}, HC.LinearRowsSystem{HC.SystemEvaluator},
                        FSVec{X}, FSVec{ComplexF64},
                    ),
                )
            )
        end
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (
                    FSVec{HC.ComplexDF64}, HC.LinearRowsSystem{HC.SystemEvaluator},
                    FSVec{HC.ComplexDF64}, FSVec{ComplexF64},
                ),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexF64}, FSMat{ComplexF64}, HC.LinearRowsSystem{HC.SystemEvaluator},
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                ),
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            for P in (FSVec{ComplexF64}, TaylorVector{N, ComplexF64})
                @test isempty(
                    _unexempted_allocs(
                        HC.taylor!,
                        (
                            FSVec{ComplexF64}, V, HC.LinearRowsSystem{HC.SystemEvaluator},
                            TaylorVector{N, ComplexF64}, P,
                        ),
                    )
                )
            end
        end
    end

    @testset "BoundParameterSystem" begin
        for X in (ComplexF64, HC.ComplexDF64)
            @test isempty(
                _unexempted_allocs(
                    HC.evaluate!,
                    (
                        FSVec{ComplexF64}, HC.BoundParameterSystem{HC.SystemEvaluator},
                        FSVec{X}, FSVec{ComplexF64},
                    ),
                )
            )
        end
        @test isempty(
            _unexempted_allocs(
                HC.evaluate!,
                (
                    FSVec{HC.ComplexDF64}, HC.BoundParameterSystem{HC.SystemEvaluator},
                    FSVec{HC.ComplexDF64}, FSVec{ComplexF64},
                ),
            )
        )
        @test isempty(
            _unexempted_allocs(
                HC.evaluate_and_jacobian!,
                (
                    FSVec{ComplexF64}, FSMat{ComplexF64}, HC.BoundParameterSystem{HC.SystemEvaluator},
                    FSVec{ComplexF64}, FSVec{ComplexF64},
                ),
            )
        )
        for (V, N) in ((Val{1}, 2), (Val{2}, 3), (Val{3}, 4))
            for P in (FSVec{ComplexF64}, TaylorVector{N, ComplexF64})
                @test isempty(
                    _unexempted_allocs(
                        HC.taylor!,
                        (
                            FSVec{ComplexF64}, V, HC.BoundParameterSystem{HC.SystemEvaluator},
                            TaylorVector{N, ComplexF64}, P,
                        ),
                    )
                )
            end
        end
    end

    @testset "Tracker hot paths" begin
        @test isempty(_unexempted_allocs(HC.use_extended_precision!, (Tracker,)))
        @test isempty(_unexempted_allocs(HC.update_precision!, (Tracker, Float64)))
        @test isempty(_unexempted_allocs(HC.refine!, (Tracker, FSVec{ComplexF64}, ComplexF64, Float64, Float64, Int)))
        @test isempty(_unexempted_allocs(HC.step!, (Tracker,)))
    end

    @testset "Endgame tracker hot paths" begin
        @test isempty(_unexempted_allocs(HC.check_at_infinity!, (EndgameTracker,)))
        @test isempty(_unexempted_allocs(HC.verify_endpoint_residual!, (EndgameTracker,)))
        @test isempty(_unexempted_allocs(HC.accept_singular!, (EndgameTracker, Bool)))
        @test isempty(_unexempted_allocs(HC.predict_and_finalize!, (EndgameTracker,)))
        @test isempty(_unexempted_allocs(HC.give_up!, (EndgameTracker, EndgameCode.T)))
        @test isempty(_unexempted_allocs(HC.singular_endgame_step!, (EndgameTracker,)))
        @test isempty(_unexempted_allocs(HC.tracking_stopped!, (EndgameTracker,)))
        @test isempty(_unexempted_allocs(HC.step!, (EndgameTracker,)))
        @test isempty(
            _unexempted_allocs(
                HC.classify_in_double_double!,
                (
                    EndgameState, HC.PrecisionBuffers, HC.HomotopyEvaluator,
                    MatrixWorkspace, WeightedNorm,
                ),
            )
        )
    end

end

# ---------------------------------------------------------------------------
# Measured allocations of the mutating entry points
#
# AllocCheck proves the absence of allocation sites statically; these measure
# the shipped configuration at runtime.
# ---------------------------------------------------------------------------

buffer(v::AbstractVector{T}) where {T} = FixedSizeVectorDefault{T}(v)
buffer(M::AbstractMatrix{T}) where {T} = FixedSizeMatrixDefault{T}(M)

function taylor_vector(X::AbstractMatrix{ComplexF64})
    tv = TaylorVector{size(X, 1), ComplexF64}(size(X, 2))
    for i in axes(X, 2)
        tv[i] = Tuple(X[:, i])
    end
    return tv
end

# Measured inside a function, so that the global-scope `Val` construction and
# argument boxing of a testset are not charged to the call.
taylor_allocations(u, v::Val, H, x, t) = @allocated taylor!(u, v, H, x, t)
evaluate_allocations(u, H, x, t) = @allocated evaluate!(u, H, x, t)
jacobian_allocations(u, U, H, x, t) = @allocated evaluate_and_jacobian!(u, U, H, x, t)

@testset "zero allocations on the mutating homotopy entry points" begin
    @polyvar x y a
    F = System([x^2 + a * y - 1, x * y - a^2]; parameters = [a])
    H = ParameterHomotopy(F, [2.0] => [1.0])
    u = buffer(zeros(ComplexF64, 2))
    U = buffer(zeros(ComplexF64, 2, 2))
    xv = buffer(ComplexF64[2.0, 3.0])
    xd = buffer(ComplexDF64.(ComplexF64[2.0, 3.0]))
    t = complex(0.5)
    tx2 = taylor_vector(randn(MersenneTwister(1), ComplexF64, 3, 2))
    tx3 = taylor_vector(randn(MersenneTwister(2), ComplexF64, 4, 2))

    evaluate_allocations(u, H, xv, t)
    evaluate_allocations(u, H, xd, t)
    jacobian_allocations(u, U, H, xv, t)
    taylor_allocations(u, Val(1), H, xv, t)
    taylor_allocations(u, Val(2), H, tx2, t)
    taylor_allocations(u, Val(3), H, tx3, t)

    @test evaluate_allocations(u, H, xv, t) == 0
    @test evaluate_allocations(u, H, xd, t) == 0
    @test jacobian_allocations(u, U, H, xv, t) == 0
    @test taylor_allocations(u, Val(1), H, xv, t) == 0
    @test taylor_allocations(u, Val(2), H, tx2, t) == 0
    @test taylor_allocations(u, Val(3), H, tx3, t) == 0
end

function refactorize_and_solve!(x, WS, b)
    updated!(WS)
    ldiv!(x, WS, b)
    return x
end

@testset "ldiv! does not allocate" begin
    Random.seed!(0x1357)
    for (m, n) in ((3, 3), (13, 13), (8, 5))
        WS = MatrixWorkspace(m, n)
        copyto!(WS, randn(ComplexF64, m, n))
        updated!(WS)
        b = buffer(randn(ComplexF64, m))
        x = buffer(zeros(ComplexF64, n))
        refactorize_and_solve!(x, WS, b)
        ldiv!(x, WS, b)
        @test (@allocated refactorize_and_solve!(x, WS, b)) == 0
        @test (@allocated ldiv!(x, WS, b)) == 0
    end
end
