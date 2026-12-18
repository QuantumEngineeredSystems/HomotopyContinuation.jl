module NumericalAlgebraicGeometryExt

using LinearAlgebra: LinearAlgebra
using Random: Random
using Arblib: Arblib
using PrecompileTools: @compile_workload
using HomotopyContinuationCore: System, SlicedSystem, AffineChart,
    SerialExecutor, degrees, nsolutions, nvariables,
    instruction_sequences, system, subspace, solutions, dim, codim, expressions,
    variables, differentiate, solve
using NumericalAlgebraicGeometry: Witness, WitnessSet
using StraightLinePrograms: CompileMode, Expression, InstructionSequence, Interpreter,
    SystemSpec, execute!, lower, variable
using HomotopyContinuationCertification:
    HomotopyContinuationCertification as Cert,
    CertifiedMembershipCode, CertifiedMembershipResult, certify
import HomotopyContinuationCertification: certify_membership

# The sample circle of the Taylor coefficients; its radius only balances the
# interval widths, since the discrete Fourier transform below is exact.
const SAMPLE_RADIUS = 2.0^-13
const ARB_PRECISION = 256

certify_membership(W::WitnessSet, x::AbstractVector{<:Number}; kwargs...)::CertifiedMembershipResult =
    only(certify_membership(W, [x]; kwargs...))

function certify_membership(
        W::WitnessSet, xs::AbstractVector{<:AbstractVector{<:Number}};
        atol::Real = 1.0e-14, rtol::Real = sqrt(eps()),
        seed::Integer = rand(Random.RandomDevice(), UInt32),
    )::Vector{CertifiedMembershipResult}
    0 <= atol < Inf || throw(ArgumentError("`atol` must be non-negative and finite, got $atol"))
    0 <= rtol < Inf || throw(ArgumentError("`rtol` must be non-negative and finite, got $rtol"))
    0 <= seed <= typemax(UInt32) ||
        throw(ArgumentError("`seed` must fit in a `UInt32`, got $seed"))
    F = system(W)
    n = nvariables(F)
    dim(W) + codim(W) == n ||
        throw(ArgumentError("a projective witness set has no certified membership test"))
    for x in xs
        length(x) == n ||
            throw(ArgumentError("a point has length $(length(x)), expected $n"))
        all(isfinite, x) || throw(ArgumentError("a point has a non-finite coordinate"))
    end
    codes = membership_codes(W, [Vector{ComplexF64}(x) for x in xs], Float64(atol), Float64(rtol), UInt32(seed))
    return [CertifiedMembershipResult(code, UInt32(seed)) for code in codes]
end

# The evaluators of the system, built once: Arb's interpreter compiles its tape. The
# gradient expressions come from `expressions(F)` directly without re-scaling, so the
# Jacobian of the lowered gradient system is the exact Hessian of `expressions(F)` with
# row `(i - 1) n + j` holding `∇(∂ⱼfᵢ)`.
mutable struct SystemEvaluator
    const system::System
    const degrees::Vector{Int}
    const seq_eval::InstructionSequence
    const seq_jac::InstructionSequence
    const interval::Interpreter{Vector{Cert.IComplexF64}}
    const interval_jacobian::Interpreter{Vector{Cert.IComplexF64}}
    const p_ic64::Vector{Cert.IComplexF64}
    const x_ic64::Vector{Cert.IComplexF64}
    const u_ic64::Vector{Cert.IComplexF64}
    const U_ic64::Matrix{Cert.IComplexF64}
    const g_ic64::Vector{Cert.IComplexF64}
    const H_ic64::Matrix{Cert.IComplexF64}
    # Lazily constructed Hessian and Arb evaluators + scratch buffers.
    seq_hessian::InstructionSequence
    interval_hessian::Interpreter{Vector{Cert.IComplexF64}}
    arb::Cert.AcbInterpreter
    arb_jacobian::Cert.AcbInterpreter
    arb_hessian::Cert.AcbInterpreter
    arb_z::Arblib.AcbRefVector
    arb_p::Arblib.AcbRefVector
    arb_u::Arblib.AcbRefMatrix
    arb_U::Arblib.AcbRefMatrix
    arb_H::Arblib.AcbRefMatrix
    arf_a::Arblib.Arf
    arf_b::Arblib.Arf
    unit_roots_arb::Vector{Arblib.Acb}
    unit_roots_ic64::Vector{Cert.IComplexF64}

    function SystemEvaluator(
            system, degrees, seq_eval, seq_jac, interval, interval_jacobian,
            p_ic64, x_ic64, u_ic64, U_ic64, g_ic64, H_ic64,
        )
        return new(
            system, degrees, seq_eval, seq_jac, interval, interval_jacobian,
            p_ic64, x_ic64, u_ic64, U_ic64, g_ic64, H_ic64,
        )
    end
end

function SystemEvaluator(F::System)
    seqs = instruction_sequences(F)
    degs = degrees(F)
    m = length(degs)
    n = nvariables(F)
    return SystemEvaluator(
        F, degs, seqs.evaluate, seqs.jacobian,
        Interpreter(Vector{Cert.IComplexF64}, seqs.evaluate),
        Interpreter(Vector{Cert.IComplexF64}, seqs.jacobian),
        Cert.IComplexF64[],
        Vector{Cert.IComplexF64}(undef, n),
        Vector{Cert.IComplexF64}(undef, m),
        Matrix{Cert.IComplexF64}(undef, m, n),
        Vector{Cert.IComplexF64}(undef, m * n),
        Matrix{Cert.IComplexF64}(undef, m * n, n),
    )
end

function ensure_hessian!(ev::SystemEvaluator)::Nothing
    isdefined(ev, :interval_hessian) && return nothing
    F = ev.system
    z = collect(variables(F))
    f = expressions(F)
    grad_exprs = vec(Expression[differentiate(fi, zj) for zj in z, fi in f])
    grad_kernels = lower(SystemSpec(grad_exprs, z, Expression[]), CompileMode.INTERPRETED)
    hessian = instruction_sequences(grad_kernels).jacobian
    ev.seq_hessian = hessian
    ev.interval_hessian = Interpreter(Vector{Cert.IComplexF64}, hessian)
    return nothing
end

function ensure_arb_scratch!(ev::SystemEvaluator)::Nothing
    isdefined(ev, :arb_z) && return nothing
    m = length(ev.degrees)
    n = length(ev.x_ic64)
    prec = ARB_PRECISION
    ev.arb_z = Arblib.AcbRefVector(n; prec)
    ev.arb_p = Arblib.AcbRefVector(0; prec)
    ev.arb_u = Arblib.AcbRefMatrix(m, 1; prec)
    ev.arb_U = Arblib.AcbRefMatrix(m, n; prec)
    ev.arb_H = Arblib.AcbRefMatrix(m * n, n; prec)
    ev.arf_a = Arblib.Arf(; prec = 53)
    ev.arf_b = Arblib.Arf(; prec = 53)
    return nothing
end

function cached_unit_roots(ev::SystemEvaluator)::Tuple{Vector{Arblib.Acb}, Vector{Cert.IComplexF64}}
    if !isdefined(ev, :unit_roots_arb)
        N = only(ev.degrees) + 1
        ωs = unit_roots(N)
        ev.unit_roots_arb = ωs
        ev.unit_roots_ic64 = Cert.IComplexF64[Cert.IComplexF64(w) for w in ωs]
    end
    return ev.unit_roots_arb, ev.unit_roots_ic64
end

arb_eval(ev::SystemEvaluator)::Cert.AcbInterpreter =
    isdefined(ev, :arb) ? ev.arb : (ev.arb = Cert.AcbInterpreter(ev.seq_eval; prec = ARB_PRECISION))
arb_jac(ev::SystemEvaluator)::Cert.AcbInterpreter =
    isdefined(ev, :arb_jacobian) ? ev.arb_jacobian : (ev.arb_jacobian = Cert.AcbInterpreter(ev.seq_jac; prec = ARB_PRECISION))
function arb_hess(ev::SystemEvaluator)::Cert.AcbInterpreter
    ensure_hessian!(ev)
    return isdefined(ev, :arb_hessian) ? ev.arb_hessian :
        (ev.arb_hessian = Cert.AcbInterpreter(ev.seq_hessian; prec = ARB_PRECISION))
end

function membership_codes(
        W::WitnessSet, xs::Vector{Vector{ComplexF64}}, atol::Float64, rtol::Float64,
        seed::UInt32,
    )::Vector{CertifiedMembershipCode.T}
    ev = SystemEvaluator(system(W))
    rads = [max(atol, rtol * LinearAlgebra.norm(x, Inf)) for x in xs]
    codes = map(xs, rads) do x, rad
        return excludes_zeros(ev, x, rad) ? CertifiedMembershipCode.NOT_MEMBER :
            CertifiedMembershipCode.INCONCLUSIVE
    end
    any(==(CertifiedMembershipCode.INCONCLUSIVE), codes) && is_hypersurface(W) ||
        return codes
    for (j, x) in enumerate(xs)
        codes[j] == CertifiedMembershipCode.INCONCLUSIVE || continue
        reaches_zero(ev, x, rads[j], Random.MersenneTwister(seed)) && (codes[j] = CertifiedMembershipCode.MEMBER)
    end
    return codes
end

# Whether some equation `fᵢ` has no zero `z` with `|Re(zⱼ - xⱼ)|, |Im(zⱼ - xⱼ)| ≤ rad`.
# With `δ = z - x`, `fᵢ(z) = fᵢ(x) + ∇fᵢ(x) δ + ∫₀¹ (1 - t) δᵀ Hᵢ(x + t δ) δ dt`. The
# box `B` of such `z` is convex, so the integrand lies in the rectangle
# `Σⱼₗ Hᵢⱼₗ(B) Δ Δ` with `Δ = [-rad, rad] + i [-rad, rad]`, and the integral in half
# of it. Unlike `∇fᵢ(B)`, the enclosure `Hᵢ(B)` enters multiplied by `rad²`, so its
# overestimate at a nearly singular `x` does not swamp `fᵢ(x)`.
# When for every equation `i`, the exact linear term `∑ ∇fᵢⱼ(x) Δ` strictly covers `fᵢ(x)`
# even using lower bounds on `|Re ∇fᵢⱼ| + |Im ∇fᵢⱼ|`, infinite-precision `second_order` is
# guaranteed to contain zero, so escalating to 256-bit Arb cannot exclude zero.
function linear_box_contains_zero(
        u::Vector{Cert.IComplexF64}, U::Matrix{Cert.IComplexF64}, rad::Float64,
    )::Bool
    rad > 0.0 || return false
    m, n = size(U)
    irad = Cert.Interval(rad)
    @inbounds for i in 1:m
        ui = u[i]
        re_mag = Cert.mag(real(ui))
        im_mag = Cert.mag(imag(ui))
        (isfinite(re_mag) && isfinite(im_mag)) || return false
        lin_lo = Cert.Interval(0.0)
        for j in 1:n
            g = U[i, j]
            lin_lo += Cert.Interval(Cert.mig(real(g))) + Cert.Interval(Cert.mig(imag(g)))
        end
        width_lo = (irad * lin_lo).lo
        (isfinite(width_lo) && re_mag < width_lo && im_mag < width_lo) || return false
    end
    return true
end

function excludes_zeros(ev::SystemEvaluator, x::Vector{ComplexF64}, rad::Float64)::Bool
    Δ = Cert.IComplexF64(Cert.Interval(-rad, rad), Cert.Interval(-rad, rad))
    xI = ev.x_ic64
    @inbounds for j in eachindex(xI, x)
        xI[j] = Cert.IComplexF64(x[j]) + Δ
    end
    # Cheap 0th-order Float64 box check excludes off-variety points without building the Hessian.
    execute!(ev.u_ic64, ev.interval, xI, ev.p_ic64)
    excludes_zero(ev.u_ic64) && return true
    excludes_zero(enclosures(Cert.IComplexF64, ev, x, rad)) && return true
    linear_box_contains_zero(ev.u_ic64, ev.U_ic64, rad) && return false
    return excludes_zero(enclosures(Arblib.Acb, ev, x, rad))
end

function excludes_zero(E::Vector{Cert.IComplexF64})::Bool
    return any(E) do e
        all(isfinite, (real(e).lo, real(e).hi, imag(e).lo, imag(e).hi)) || return false
        return real(e).lo > 0 || real(e).hi < 0 || imag(e).lo > 0 || imag(e).hi < 0
    end
end

function enclosures(
        ::Type{Cert.IComplexF64}, ev::SystemEvaluator, x::Vector{ComplexF64}, rad::Float64,
    )::Vector{Cert.IComplexF64}
    ensure_hessian!(ev)
    m = length(ev.degrees)
    n = length(x)
    Δ = Cert.IComplexF64(Cert.Interval(-rad, rad), Cert.Interval(-rad, rad))
    xI = ev.x_ic64
    @inbounds for j in 1:n
        xI[j] = Cert.IComplexF64(x[j])
    end
    u = ev.u_ic64
    U = ev.U_ic64
    execute!(u, U, ev.interval_jacobian, xI, ev.p_ic64)
    @inbounds for j in 1:n
        xI[j] = Cert.IComplexF64(x[j]) + Δ
    end
    g = ev.g_ic64
    H = ev.H_ic64
    execute!(g, H, ev.interval_hessian, xI, ev.p_ic64)
    return map(1:m) do i
        rows = ((i - 1) * n + 1):(i * n)
        return second_order(u[i], view(U, i, :), view(H, rows, :), Δ)
    end
end

function enclosures(
        ::Type{Arblib.Acb}, ev::SystemEvaluator, x::Vector{ComplexF64}, rad::Float64,
    )::Vector{Cert.IComplexF64}
    ensure_hessian!(ev)
    ensure_arb_scratch!(ev)
    m = length(ev.degrees)
    n = length(x)
    Δ = Cert.IComplexF64(Cert.Interval(-rad, rad), Cert.Interval(-rad, rad))
    z = ev.arb_z
    p = ev.arb_p
    u = ev.arb_u
    U = ev.arb_U
    H = ev.arb_H
    a = ev.arf_a
    b = ev.arf_b
    for j in 1:n
        z[j] = x[j]
    end
    Cert.acb_execute!(u, arb_eval(ev), z, p)
    Cert.acb_execute_jacobian!(U, arb_jac(ev), z, p)
    for j in 1:n
        zj = z[j]
        zj[] = Cert.IComplexF64(x[j]) + Δ
    end
    Cert.acb_execute_jacobian!(H, arb_hess(ev), z, p)
    return map(1:m) do i
        ∇f = [Cert.IComplexF64(U[i, j], a, b) for j in 1:n]
        rows = ((i - 1) * n + 1):(i * n)
        Hi = [Cert.IComplexF64(H[k, l], a, b) for k in rows, l in 1:n]
        return second_order(Cert.IComplexF64(u[i, 1], a, b), ∇f, Hi, Δ)
    end
end

function second_order(
        f::Cert.IComplexF64, ∇f::AbstractVector{Cert.IComplexF64}, H::AbstractMatrix{Cert.IComplexF64},
        Δ::Cert.IComplexF64,
    )::Cert.IComplexF64
    Δ² = Δ * Δ
    q = zero(Cert.IComplexF64)
    for l in axes(H, 2), j in axes(H, 1)
        q = muladd(H[j, l], Δ², q)
    end
    e = muladd(q, complex(0.5), f)
    for g in ∇f
        e = muladd(g, Δ, e)
    end
    return e
end

# Whether `F = [f]` with `f` of degree `D` has `D` distinct certified zeros on the line
# `L = {A z = b}` of `W`, each within the Krawczyk enclosure of a witness point. A
# certified zero is regular, so `f|_L` is not identically zero, has degree at most
# `D` and then exactly `D` simple zeros. Hence the top-degree part of every
# irreducible factor `g` of `f` is nonzero in the direction of `L`, so `g` meets
# `L`, and only at simple zeros of `f`: `f` is squarefree, and every irreducible
# component of `V(f)` passes through a witness point. The set `W` encodes is `V(f)`.
function is_hypersurface(W::WitnessSet)::Bool
    F = system(W)
    n = nvariables(F)
    (length(expressions(F)) == 1 && n >= 2 && dim(W) == n - 1) || return false
    D = only(degrees(F))
    (D >= 1 && length(solutions(W)) == D) || return false
    R = certify(
        SlicedSystem(F, subspace(W), AffineChart()), solutions(W);
        executor = SerialExecutor(), show_progress = false,
    )
    return nsolutions(R) == D
end

# Whether `f(x + s v)` has `k ≥ 1` zeros in `|s| < ρ`, for `v` the conjugate gradient
# of `f` at `x`, along which the nearest zero is close to the distance of `x` from
# `V(f)`, or a random direction where the gradient vanishes. With `ρ max|vⱼ| ≤ rad`
# such a zero lies within `rad` of `x` in the infinity norm.
function reaches_zero(
        ev::SystemEvaluator, x::Vector{ComplexF64}, rad::Float64, rng::Random.AbstractRNG,
    )::Bool
    random = LinearAlgebra.normalize!(randn(rng, ComplexF64, length(x)))
    for v in (gradient_direction(ev, x), random)
        all(isfinite, v) || continue
        ρ = (Cert.Interval(rad) / Cert.Interval(maximum(modulus_bound, v))).lo
        (isfinite(ρ) && ρ > 0) || continue
        holds(A) = any(k -> pellet_holds(A, k, ρ), 1:(length(A) - 1))
        holds(line_moduli(Cert.IComplexF64, ev, x, v)) && return true
        holds(line_moduli(Arblib.Acb, ev, x, v)) && return true
    end
    return false
end

# Use the Float64 interval gradient when well-resolved; fall back to 256-bit Arb near
# singular points where double-precision evaluation is dominated by cancellation.
function gradient_direction(ev::SystemEvaluator, x::Vector{ComplexF64})::Vector{ComplexF64}
    n = length(x)
    xI = ev.x_ic64
    @inbounds for j in 1:n
        xI[j] = Cert.IComplexF64(x[j])
    end
    execute!(ev.u_ic64, ev.U_ic64, ev.interval_jacobian, xI, ev.p_ic64)
    v = Vector{ComplexF64}(undef, n)
    norm_sq = 0.0
    max_r = 0.0
    @inbounds for j in 1:n
        g = ev.U_ic64[1, j]
        mj = Cert.mid(g)
        v[j] = conj(mj)
        norm_sq += abs2(mj)
        rj = Cert.rad(g)
        if isnan(rj) || rj > max_r
            max_r = rj
        end
    end
    norm_mid = sqrt(norm_sq)
    if isfinite(norm_mid) && norm_mid > 0.0 && isfinite(max_r) && max_r < 1.0e-4 * norm_mid
        return LinearAlgebra.normalize!(v)
    end
    ensure_arb_scratch!(ev)
    z = ev.arb_z
    for j in 1:n
        z[j] = x[j]
    end
    U = ev.arb_U
    Cert.acb_execute_jacobian!(U, arb_jac(ev), z, ev.arb_p)
    return LinearAlgebra.normalize!([conj(ComplexF64(U[1, j])) for j in 1:n])
end

modulus_bound(z::ComplexF64)::Float64 =
    sqrt(Cert.sqr(Cert.Interval(real(z))) + Cert.sqr(Cert.Interval(imag(z)))).hi

# Rouché: if `|aₖ| rᵏ > Σ_{j≠k} |aⱼ| rʲ`, the polynomial `Σ aⱼ sʲ` has exactly `k`
# zeros in `|s| < r` and none on `|s| = r`; both sides are divided by `rᵏ`.
function pellet_holds(A::Vector{Cert.Interval{Float64}}, k::Int, r::Float64)::Bool
    all(a -> isfinite(a.lo) && isfinite(a.hi), A) || return false
    S = Cert.Interval(0.0)
    for j in 0:(length(A) - 1)
        j == k && continue
        S = muladd(Cert.Interval(A[j + 1].hi), Cert.Interval(r)^(j - k), S)
    end
    return (Cert.Interval(A[k + 1].lo) - S).lo > 0
end

modulus(z::Cert.IComplexF64)::Cert.Interval{Float64} =
    sqrt(Cert.sqr(real(z)) + Cert.sqr(imag(z)))

# Enclosures of `|aₖ|` for the Taylor coefficients `aₖ` of `s ↦ f(x + s v)`.
line_moduli(::Type{T}, ev::SystemEvaluator, x::Vector{ComplexF64}, v::Vector{ComplexF64}) where {T} =
    modulus.(taylor_coefficients(T, ev, x, v, SAMPLE_RADIUS))

# The Taylor coefficients in `s` of `f(x + s v)` for the single equation `f`. The
# transform of `N` samples on the circle of radius `r` is exact for degree below `N`;
# `a₀` is evaluated directly, which encloses it tighter.
function taylor_coefficients(
        ::Type{T}, ev::SystemEvaluator, x::Vector{ComplexF64}, v::Vector{ComplexF64}, r::Float64,
    )::Vector{Cert.IComplexF64} where {T}
    D = only(ev.degrees)
    N = D + 1
    ωs, ω = cached_unit_roots(ev)
    samples = line_samples(T, ev, x, v, r, ωs, ω)
    return map(0:D) do k
        k == 0 && return samples[1]
        a = zero(Cert.IComplexF64)
        for j in 0:(N - 1)
            a = muladd(samples[j + 2], ω[mod(-j * k, N) + 1], a)
        end
        return a / (Cert.Interval(Float64(N)) * Cert.Interval(r)^k)
    end
end

function unit_roots(N::Int)::Vector{Arblib.Acb}
    return map(0:(N - 1)) do m
        z = Arblib.Acb(Arblib.Arb(2m; prec = ARB_PRECISION) / N; prec = ARB_PRECISION)
        return Arblib.exp_pi_i!(z, z)
    end
end

# Entry 1 holds the value at `x`, entry `j + 2` at `x + r ωʲ v`.
function line_samples(
        ::Type{Cert.IComplexF64}, ev::SystemEvaluator, x::Vector{ComplexF64},
        v::Vector{ComplexF64}, r::Float64, ::Vector{Arblib.Acb}, ω::Vector{Cert.IComplexF64},
    )::Vector{Cert.IComplexF64}
    n = length(x)
    xI = ev.x_ic64
    u = ev.u_ic64
    p = ev.p_ic64
    samples = Vector{Cert.IComplexF64}(undef, length(ω) + 1)
    @inbounds for i in 1:n
        xI[i] = Cert.IComplexF64(x[i])
    end
    execute!(u, ev.interval, xI, p)
    samples[1] = u[1]
    @inbounds for j in eachindex(ω)
        s = r * ω[j]
        for i in 1:n
            xI[i] = muladd(s, Cert.IComplexF64(v[i]), Cert.IComplexF64(x[i]))
        end
        execute!(u, ev.interval, xI, p)
        samples[j + 1] = u[1]
    end
    return samples
end

function line_samples(
        ::Type{Arblib.Acb}, ev::SystemEvaluator, x::Vector{ComplexF64},
        v::Vector{ComplexF64}, r::Float64, ωs::Vector{Arblib.Acb}, ::Vector{Cert.IComplexF64},
    )::Vector{Cert.IComplexF64}
    ensure_arb_scratch!(ev)
    n = length(x)
    prec = ARB_PRECISION
    xA = [Arblib.Acb(xi; prec) for xi in x]
    vA = [Arblib.Acb(vi; prec) for vi in v]
    u = ev.arb_u
    z = ev.arb_z
    p = ev.arb_p
    a = ev.arf_a
    b = ev.arf_b
    return map(0:length(ωs)) do j
        s = j == 0 ? Arblib.Acb(0; prec) : r * ωs[j]
        for i in 1:n
            z[i] = xA[i] + s * vA[i]
        end
        Cert.acb_execute!(u, arb_eval(ev), z, p)
        return Cert.IComplexF64(u[1, 1], a, b)
    end
end

@compile_workload begin
    let seed = UInt32(0x1234)
        certify_membership_route = () -> begin
            x = variable(:x)
            y = variable(:y)
            F = System([(y - 1)^2 - (x - 1)^3]; variables = [x, y])
            W = solve(F, Witness(; dim = 1); executor = SerialExecutor(), seed, show_progress = false)
            certify_membership(W, [[1.0, 1.0], [1.0, 2.0]]; seed)
        end
        precompile(certify_membership_route, ()) || @warn "cannot precompile $certify_membership_route"
    end
end

end
