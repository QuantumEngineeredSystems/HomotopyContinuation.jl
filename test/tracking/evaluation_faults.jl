using Test
using HomotopyContinuation
using HomotopyContinuation: AbstractHomotopy, is_failed, rejected_steps
using LinearAlgebra: cond
import HomotopyContinuation: evaluate!, evaluate_and_jacobian!, taylor!

# Custom homotopies tracking x³ = 1 + 7t from x = 2 at t = 1 to x = 1 at t = 0,
# each with one evaluation fault injected along the path. A transient fault must
# cost the tracker a rejected step, not the path.

cube_taylor(tx, K) =
    sum(tx[1][i] * tx[1][j] * tx[1][K - i - j] for i in 0:K for j in 0:(K - i))

# The residual carries a deterministic perturbation of size 1e-9, so a corrected
# point is not accurate to machine precision and the corrector recomputes its
# accuracy from a fresh residual-only evaluation. The first such evaluation
# below t = 0.9 returns NaN.
mutable struct FreshResidualNaNOnce <: AbstractHomotopy
    fired::Int
end
Base.size(::FreshResidualNaNOnce) = (1, 1)
noisy_cube(x, t) = x^3 - (1 + 7t) + 1.0e-9 * sin(1.0e7 * real(x))
function evaluate!(u, H::FreshResidualNaNOnce, x, t)
    u[1] = noisy_cube(x[1], t)
    if real(t) < 0.9 && eltype(x) == ComplexF64 && H.fired == 0
        u[1] = complex(NaN)
        H.fired += 1
    end
    return nothing
end
function evaluate_and_jacobian!(u, U, ::FreshResidualNaNOnce, x, t)
    u[1] = noisy_cube(x[1], t)
    U[1, 1] = 3x[1]^2
    return nothing
end
function taylor!(u, ::Val{K}, ::FreshResidualNaNOnce, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

# The second Jacobian evaluation of the first Newton correction, which is at the
# first Newton iterate, returns a nearly vanishing Jacobian, so that iterate's
# Newton update overflows.
mutable struct NearSingularJacobianOnce <: AbstractHomotopy
    last_t::ComplexF64
    calls_at_t::Int
    fired::Int
end
Base.size(::NearSingularJacobianOnce) = (1, 1)
function evaluate!(u, ::NearSingularJacobianOnce, x, t)
    u[1] = x[1]^3 - (1 + 7t)
    return nothing
end
function evaluate_and_jacobian!(u, U, H::NearSingularJacobianOnce, x, t)
    u[1] = x[1]^3 - (1 + 7t)
    U[1, 1] = 3x[1]^2
    H.calls_at_t = t == H.last_t ? H.calls_at_t + 1 : 1
    H.last_t = t
    if H.calls_at_t == 2 && H.fired == 0 && real(t) < 1
        U[1, 1] = 1.0e-300
        H.fired += 1
    end
    return nothing
end
function taylor!(u, ::Val{K}, ::NearSingularJacobianOnce, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

# Tracks x³ = 1 + 7t cleanly for t > 0, but returns `val` at t = 0 with a finite Jacobian.
struct EndpointResidualFault <: AbstractHomotopy
    val::ComplexF64
end
Base.size(::EndpointResidualFault) = (1, 1)
function evaluate!(u, H::EndpointResidualFault, x, t)
    u[1] = iszero(t) ? H.val : x[1]^3 - (1 + 7t)
    return nothing
end
function evaluate_and_jacobian!(u, U, H::EndpointResidualFault, x, t)
    u[1] = iszero(t) ? H.val : x[1]^3 - (1 + 7t)
    U[1, 1] = 3x[1]^2
    return nothing
end
function taylor!(u, ::Val{K}, ::EndpointResidualFault, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

# Two-variable counterpart so the n == 1 singular acceptance clause does not fire
# and the path returns to regular tracking before hitting the endgame step budget.
struct EndpointResidualFault2D <: AbstractHomotopy
    val::ComplexF64
end
Base.size(::EndpointResidualFault2D) = (2, 2)
function evaluate!(u, H::EndpointResidualFault2D, x, t)
    u[1] = iszero(t) ? H.val : x[1]^3 - (1 + 7t)
    u[2] = x[2] - 1
    return nothing
end
function evaluate_and_jacobian!(u, U, H::EndpointResidualFault2D, x, t)
    u[1] = iszero(t) ? H.val : x[1]^3 - (1 + 7t)
    u[2] = x[2] - 1
    U[1, 1] = 3x[1]^2
    U[1, 2] = 0
    U[2, 1] = 0
    U[2, 2] = 1
    return nothing
end
function taylor!(u, ::Val{K}, ::EndpointResidualFault2D, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    u[2] = 0
    return nothing
end

# Counts double-double evaluations while tracking `noisy_cube`, whose endpoint
# accuracy exceeds 1e-14 so endpoint refinement runs unless disabled.
mutable struct CountExtendedPrecisionCalls <: AbstractHomotopy
    dd_calls::Int
end
Base.size(::CountExtendedPrecisionCalls) = (1, 1)
function evaluate!(u, H::CountExtendedPrecisionCalls, x, t)
    if eltype(x) != ComplexF64
        H.dd_calls += 1
    end
    u[1] = noisy_cube(x[1], t)
    return nothing
end
function evaluate_and_jacobian!(u, U, ::CountExtendedPrecisionCalls, x, t)
    u[1] = noisy_cube(x[1], t)
    U[1, 1] = 3x[1]^2
    return nothing
end
function taylor!(u, ::Val{K}, ::CountExtendedPrecisionCalls, tx, t) where {K}
    u[1] = K == 1 ? -7 : cube_taylor(tx, K)
    return nothing
end

# Near-double root (x - 1)² = t + 1e-22(1 - t) whose first double-double residual
# returns NaN during precision escalation.
mutable struct EscalationDDNaNOnce <: AbstractHomotopy
    dd_calls::Int
end
Base.size(::EscalationDDNaNOnce) = (1, 1)
function evaluate!(u, H::EscalationDDNaNOnce, x, t)
    if eltype(x) != ComplexF64
        H.dd_calls += 1
        if H.dd_calls == 1
            u[1] = complex(NaN)
            return nothing
        end
    end
    u[1] = (x[1] - 1)^2 - t - 1.0e-22 * (1 - t)
    return nothing
end
function evaluate_and_jacobian!(u, U, ::EscalationDDNaNOnce, x, t)
    u[1] = (x[1] - 1)^2 - t - 1.0e-22 * (1 - t)
    U[1, 1] = 2 * (x[1] - 1)
    return nothing
end
function taylor!(u, ::Val{K}, ::EscalationDDNaNOnce, tx, t) where {K}
    if K == 1
        u[1] = -1 + 1.0e-22
    else
        u[1] = sum(
            (i == 0 ? tx[1][0] - 1 : tx[1][i]) * (K - i == 0 ? tx[1][0] - 1 : tx[1][K - i])
                for i in 0:K
        )
    end
    return nothing
end

# Tracks x₁(t) = 1 + 0.01t + 1e-10/t, x₂(t) = 1 + √t. Near t = 0.05 the path looks
# finite and latches `best_singular` on its first t = 0 check (r = 0, J = I); later
# it diverges along the 1/t pole and hits `give_up!`, where the rejected salvage check
# evaluates J(x, 0) = I (κ = 1) while the tracker Jacobian at (x, t) has κ >> 1.
mutable struct RejectedSalvageThenAtInfinity <: AbstractHomotopy
    endpoint_evals::Int
end
Base.size(::RejectedSalvageThenAtInfinity) = (2, 2)
function evaluate!(u, ::RejectedSalvageThenAtInfinity, x, t)
    if iszero(t)
        u[1] = complex(1.0)
        u[2] = zero(ComplexF64)
    else
        u[1] = t * (x[1] - 1 - 0.01 * t) - 1.0e-10
        u[2] = (x[2] - 1)^2 - t
    end
    return nothing
end
function evaluate_and_jacobian!(u, U, H::RejectedSalvageThenAtInfinity, x, t)
    if iszero(t)
        H.endpoint_evals += 1
        u[1] = H.endpoint_evals == 1 ? zero(ComplexF64) : complex(1.0)
        u[2] = zero(ComplexF64)
        U[1, 1] = 1.0
        U[1, 2] = 0.0
        U[2, 1] = 0.0
        U[2, 2] = 1.0
    else
        u[1] = t * (x[1] - 1 - 0.01 * t) - 1.0e-10
        u[2] = (x[2] - 1)^2 - t
        U[1, 1] = t
        U[1, 2] = 0.0
        U[2, 1] = 0.0
        U[2, 2] = 2 * (x[2] - 1)
    end
    return nothing
end
function taylor!(u, ::Val{K}, ::RejectedSalvageThenAtInfinity, tx, t) where {K}
    if K == 1
        u[1] = (tx[1] - 1 - 0.01 * t) - 0.01 * t
        u[2] = -1
    else
        c1 = t * tx[1][K] + tx[1][K - 1]
        if K == 2
            c1 -= 0.01
        end
        u[1] = c1
        u[2] = sum(
            (i == 0 ? tx[2][0] - 1 : tx[2][i]) * (K - i == 0 ? tx[2][0] - 1 : tx[2][K - i])
                for i in 0:K
        )
    end
    return nothing
end

# QR of the finite endpoint Jacobian overflows on the fourth endpoint check.
# A NaN condition estimate must not be hidden by the unweighted Jacobian norm.
mutable struct NaNQRAtEndpoint <: AbstractHomotopy
    endpoint_evals::Int
end
Base.size(::NaNQRAtEndpoint) = (8, 2)
function evaluate!(u, ::NaNQRAtEndpoint, x, t)
    a = (x[1] - 1)^2 - t
    b = x[2] - 1
    for i in 1:4
        u[i] = a
        u[i + 4] = b
    end
    return nothing
end
function evaluate_and_jacobian!(u, U, H::NaNQRAtEndpoint, x, t)
    evaluate!(u, H, x, t)
    iszero(t) && (H.endpoint_evals += 1)
    a = iszero(t) && H.endpoint_evals >= 4 ? 1.0e154 : 2 * (x[1] - 1)
    b = iszero(t) && H.endpoint_evals >= 4 ? 1.0e154 : 1.0
    for i in 1:4
        U[i, 1] = a
        U[i, 2] = 0
        U[i + 4, 1] = 0
        U[i + 4, 2] = b
    end
    return nothing
end
function taylor!(u, ::Val{K}, ::NaNQRAtEndpoint, tx, t) where {K}
    a = K == 1 ? -1 : sum(
            (i == 0 ? tx[1][0] - 1 : tx[1][i]) *
            (K - i == 0 ? tx[1][0] - 1 : tx[1][K - i]) for i in 0:K
        )
    for i in 1:4
        u[i] = a
        u[i + 4] = 0
    end
    return nothing
end

track_cube(H, tracker_options = TrackerOptions()) = only(
    path_results(
        solve(
            H, Continuation([ComplexF64[2]]; tracker_options); executor = SerialExecutor(), show_progress = false,
        ),
    ),
)

@testset "Transient evaluation faults during tracking" begin
    @testset "a NaN fresh residual rejects the step instead of accepting NaN accuracy" begin
        H = FreshResidualNaNOnce(0)
        path = track_cube(H, TrackerOptions(; extended_precision = false))
        @test H.fired == 1
        @test is_success(path)
        @test !isnan(accuracy(path))
        @test only(solution(path)) ≈ 1 atol = 1.0e-8
    end

    @testset "an overflowing Newton update shrinks the step instead of ending the path" begin
        H = NearSingularJacobianOnce(NaN, 0, 0)
        path = track_cube(H)
        @test H.fired == 1
        @test is_success(path)
        @test rejected_steps(path) >= 1
        @test only(solution(path)) ≈ 1 atol = 1.0e-12
    end

    @testset "a NaN, Inf, or large residual at t = 0 is never accepted as singular success" begin
        for val in (complex(NaN), complex(Inf), complex(1.0))
            path = track(EndgameTracker(EndpointResidualFault(val)), [2.0])
            @test is_failed(path)
            @test !is_success(path)
            @test !is_singular(path)
        end

        eg = EndgameTracker(
            EndpointResidualFault2D(complex(NaN));
            options = EndgameOptions(; max_endgame_steps = 25),
        )
        path = track(eg, [2.0, 1.0])
        @test is_failed(path)
        @test !is_success(path)
        @test !is_singular(path)
        @test return_code(path) == PathCode.TERMINATED_MAX_STEPS
    end

    @testset "a NaN double-double residual during precision escalation does not corrupt the state" begin
        H = EscalationDDNaNOnce(0)
        path = track(Tracker(H), [2.0], 1.0 => 0.0)
        @test H.dd_calls >= 2
        @test is_success(path)
        @test only(solution(path)) ≈ 1.0 + 1.0e-11 atol = 1.0e-10
    end

    @testset "extended_precision = false skips extended-precision endpoint refinement" begin
        H = CountExtendedPrecisionCalls(0)
        path = track(
            EndgameTracker(H; tracker_options = TrackerOptions(; extended_precision = false)),
            [2.0],
        )
        @test is_success(path)
        @test H.dd_calls == 0
    end

    @testset "rejected singular salvage at give-up does not clobber the at-infinity check" begin
        H = RejectedSalvageThenAtInfinity(0)
        eg = EndgameTracker(
            H;
            options = EndgameOptions(;
                max_endgame_steps = 55,
                max_coord_growth = 1.0e12,
                min_cond_growth = 2.0,
            ),
        )
        path = track(eg, [1.01 + 1.0e-10, 2.0])
        @test H.endpoint_evals == 3
        @test is_at_infinity(path)
        @test cond(path) > 1.0e6
    end

    @testset "a NaN QR condition cannot make singular salvage succeed" begin
        H = NaNQRAtEndpoint(0)
        eg = EndgameTracker(
            H;
            options = EndgameOptions(; endgame_start = 1.0, max_endgame_steps = 8),
        )
        path = track(eg, [2.0, 1.0])
        @test H.endpoint_evals >= 4
        @test !is_success(path)
    end
end
