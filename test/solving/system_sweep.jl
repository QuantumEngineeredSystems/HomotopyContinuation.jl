using Test, Random
using HomotopyContinuation
using DoubleDoubles: ComplexDF64
using HomotopyContinuation: CompileMode, TaylorVector, equation_scales, evaluate!,
    evaluate_and_jacobian!, nparameters, nvariables, taylor!
using DynamicPolynomials: @polyvar
using MultivariatePolynomials: MultivariatePolynomials as MP
using FixedSizeArrays: FixedSizeVectorDefault, FixedSizeMatrixDefault

include("../helpers/test_systems.jl")
include("../helpers/minors_polys.jl")
include("../helpers/cauchy_oracle.jl")

const MODES = (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)

# The mutating entry points take the fixed-size buffers the package tracks with.
buffer(v::AbstractVector{T}) where {T} = FixedSizeVectorDefault{T}(v)
buffer(M::AbstractMatrix{T}) where {T} = FixedSizeMatrixDefault{T}(M)

function taylor_vector(X::AbstractMatrix{ComplexF64})
    tv = TaylorVector{size(X, 1), ComplexF64}(size(X, 2))
    for i in axes(X, 2)
        tv[i] = Tuple(X[:, i])
    end
    return tv
end

_at(f, vars, x, params, p) = isempty(params) ? f(vars => x) : f(vars => x, params => p)

mp_eval(polys, vars, x, params, p) =
    ComplexF64[_at(f, vars, x, params, p) for f in polys]

function mp_jacobian(polys, vars, x, params, p)
    J = zeros(ComplexF64, length(polys), length(vars))
    for j in eachindex(vars), i in eachindex(polys)
        J[i, j] = _at(MP.differentiate(polys[i], vars[j]), vars, x, params, p)
    end
    return J
end

# Series variable of the exact Taylor ground truth.
@polyvar λ

# Order-K coefficient of λ ↦ F(x(λ); p + λ·dp) with x(λ) = Σₖ X[k+1, :] λᵏ.
function mp_taylor(polys, vars, X, params, p, dp, K::Int)
    xs = [sum(X[k + 1, i] * λ^k for k in 0:(size(X, 1) - 1)) for i in eachindex(vars)]
    ps = [p[i] + dp[i] * λ for i in eachindex(params)]
    return [ComplexF64(MP.coefficient(_at(f, vars, xs, params, ps), λ^K)) for f in polys]
end

_public_evaluate(F, x, p) = isempty(p) ? evaluate(F, x) : evaluate(F, x, p)
_public_jacobian(F, x, p) = isempty(p) ? jacobian(F, x) : jacobian(F, x, p)

# Start and target parameters placing p(t) = t·p₁ + (1 - t)·p₀ at `p` with p₁ - p₀ = dp.
endpoints(p, dp, t) = (p .+ (1 - t) .* dp, p .- t .* dp)

const TEST_SYSTEMS = [(name, build()...) for (name, build) in TEST_SYSTEM_COLLECTION]

# The mutating evaluation of a `System` is `ParameterHomotopy(F, p₁ => p₀)` at a
# path parameter `t`. Its order-1 Taylor coefficient holds x fixed, and orders 2
# and 3 expand λ ↦ F(x(λ); p(t + λ)), so a system with parameters exercises
# Taylor-valued parameters in every order.
@testset "System sweep: $name" for (name, polys, vars, params) in TEST_SYSTEMS
    rng = MersenneTwister(0x00051ee7 + length(name))
    m, n, r = length(polys), length(vars), length(params)
    xvals = randn(rng, ComplexF64, n)
    pvals = randn(rng, ComplexF64, r)
    dp = randn(rng, ComplexF64, r)
    X = randn(rng, ComplexF64, 4, n)
    X[1, :] = xvals
    t = 0.37 + 0.21im
    p1, p0 = endpoints(pvals, dp, t)

    truth_u = mp_eval(polys, vars, xvals, params, pvals)
    truth_J = mp_jacobian(polys, vars, xvals, params, pvals)
    truth_taylor = [mp_taylor(polys, vars, X[1:(K + 1), :], params, pvals, dp, K) for K in 1:3]

    @testset "$mode" for mode in MODES
        F = System(polys; variables = vars, parameters = params, compile = mode)
        @test size(F) == (m, n)
        @test nvariables(F) == n
        @test nparameters(F) == r
        @test collect(variables(F)) == Expression.(vars)
        @test collect(parameters(F)) == Expression.(params)
        scales = equation_scales(F)
        @test _public_evaluate(F, xvals, pvals) .* scales ≈ truth_u rtol = 1.0e-10
        @test _public_jacobian(F, xvals, pvals) .* scales ≈ truth_J rtol = 1.0e-10

        H = ParameterHomotopy(F, p1 => p0)
        @test size(H) == (m, n)
        u = buffer(zeros(ComplexF64, m))
        U = buffer(zeros(ComplexF64, m, n))

        evaluate!(u, H, buffer(xvals), t)
        @test u .* scales ≈ truth_u rtol = 1.0e-10

        fill!(u, 0)
        evaluate_and_jacobian!(u, U, H, buffer(xvals), t)
        @test u .* scales ≈ truth_u rtol = 1.0e-10
        @test U .* scales ≈ truth_J rtol = 1.0e-10

        fill!(u, 0)
        evaluate!(u, H, buffer(ComplexDF64.(xvals)), t)
        @test u .* scales ≈ truth_u rtol = 1.0e-10

        fill!(u, 0)
        taylor!(u, Val(1), H, buffer(xvals), t)
        @test u .* scales ≈ mp_taylor(polys, vars, X[1:1, :], params, pvals, dp, 1) rtol = 1.0e-9

        @testset "taylor! K=$K" for K in 2:3
            fill!(u, 0)
            taylor!(u, Val(K), H, taylor_vector(X[1:(K + 1), :]), t)
            @test u .* scales ≈ truth_taylor[K] rtol = 1.0e-9
        end
    end
end
