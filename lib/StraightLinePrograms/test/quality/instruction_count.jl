## Instruction count regression + correctness test
#
# For every system:
# 1. Numerical correctness: eval and Jacobian match direct monomial evaluation
# 2. Instruction count: must not regress beyond recorded maximum

using Test
using Random: MersenneTwister
import StraightLinePrograms as SLP

# ── Polynomial system generators ─────────────────────────────────────────────

SLP.@var _nx[1:8]

function expression_term(vars, coeff, exps)
    c = iszero(imag(coeff)) ? real(coeff) : coeff
    t = nothing
    for i in eachindex(exps)
        e = exps[i]
        e == 0 && continue
        f = e == 1 ? vars[i] : vars[i]^e
        t = t === nothing ? f : t * f
    end
    t === nothing && return SLP.Expression(c)
    isone(c) && return t
    return c * t
end
_poly(vars, spec) = reduce(+, (expression_term(vars, c, exps) for (c, exps) in spec))

function _eval_specs(specs, x::Vector{ComplexF64})
    m = length(specs)
    n = length(x)
    u = zeros(ComplexF64, m)
    J = zeros(ComplexF64, m, n)
    for i in 1:m
        for (c, exps) in specs[i]
            val = c
            for j in 1:n
                e = exps[j]
                e > 0 && (val *= x[j]^e)
            end
            u[i] += val
            for k in 1:n
                ek = exps[k]
                ek == 0 && continue
                dval = c * ek * (ek > 1 ? x[k]^(ek - 1) : one(ComplexF64))
                for j in 1:n
                    j == k && continue
                    e = exps[j]
                    e > 0 && (dval *= x[j]^e)
                end
                J[i, k] += dval
            end
        end
    end
    return u, J
end

function _cyclic_specs(n)
    specs = Vector{Vector{Tuple{ComplexF64, Vector{Int}}}}()
    for k in 1:(n - 1)
        poly = Tuple{ComplexF64, Vector{Int}}[]
        for start in 1:n
            exps = zeros(Int, n)
            for off in 0:(k - 1)
                exps[mod1(start + off, n)] += 1
            end
            push!(poly, (1.0 + 0im, exps))
        end
        push!(specs, poly)
    end
    push!(specs, [(1.0 + 0im, ones(Int, n)), (-1.0 + 0im, zeros(Int, n))])
    return specs
end

function _chain_specs(n)
    specs = Vector{Vector{Tuple{ComplexF64, Vector{Int}}}}(undef, n)
    for j in 1:n
        jp = mod1(j + 1, n)
        jm = mod1(j - 1, n)
        poly = Tuple{ComplexF64, Vector{Int}}[]
        e = zeros(Int, n); e[j] = 2; push!(poly, (1.0 + 0im, copy(e)))
        fill!(e, 0); e[jp] = 2; push!(poly, (1.0 + 0im, copy(e)))
        fill!(e, 0); e[j] = 1; e[jp] = 1; push!(poly, (2.0 + 0im, copy(e)))
        fill!(e, 0); e[j] = 1; e[jm] = 1; push!(poly, (-1.0 + 0im, copy(e)))
        fill!(e, 0); e[j] = 1; push!(poly, (1.0 + 0im, copy(e)))
        push!(poly, (-1.0 + 0im, zeros(Int, n)))
        specs[j] = poly
    end
    return specs
end

function _dense_quadratic_specs(n)
    specs = Vector{Vector{Tuple{ComplexF64, Vector{Int}}}}(undef, n)
    for j in 1:n
        poly = Tuple{ComplexF64, Vector{Int}}[]
        for i in 1:n
            e = zeros(Int, n); e[i] = 1
            c = ComplexF64(((i + 2j) % 5) - 2, ((j - i) % 3) - 1)
            c == 0 && continue
            push!(poly, (c, e))
        end
        for i in 1:n, k in i:n
            e = zeros(Int, n); e[i] += 1; e[k] += 1
            c = ComplexF64(((i + 3k + j) % 7) - 3, ((2i + k + j) % 3) - 1)
            c == 0 && continue
            push!(poly, (c, e))
        end
        push!(poly, (ComplexF64((j % 5) - 2, (j % 3) - 1), zeros(Int, n)))
        specs[j] = poly
    end
    return specs
end

function _random_sparse_specs(rng, n, m; terms_per_poly = 10)
    specs = Vector{Vector{Tuple{ComplexF64, Vector{Int}}}}(undef, m)
    for j in 1:m
        poly = Tuple{ComplexF64, Vector{Int}}[]
        for _ in 1:terms_per_poly
            deg = rand(rng, 2:4)
            exps = zeros(Int, n)
            for _ in 1:deg
                exps[rand(rng, 1:n)] += 1
            end
            push!(poly, (ComplexF64(rand(rng, [-2, -1, 1, 2]), rand(rng, [-1, 0, 1])), exps))
        end
        push!(poly, (ComplexF64(rand(rng, -2:2), rand(rng, [-1, 0, 1])), zeros(Int, n)))
        specs[j] = poly
    end
    return specs
end

# ── Test infrastructure ──────────────────────────────────────────────────────

function _test_system(name::String, specs; max_eval_instrs::Int)
    n = length(first(first(specs))[2])
    nv = SLP.Expression[_nx[i] for i in 1:n]
    exprs = SLP.Expression[_poly(nv, s) for s in specs]
    m = length(specs)

    spec = SLP.SystemSpec(exprs, nv, SLP.Expression[])
    I_eval = SLP.Interpreter(Vector{ComplexF64}, spec.eval_sequence)
    I_jac = SLP.Interpreter(Vector{ComplexF64}, spec.jacobian_sequence)

    x = ComplexF64.(randn(MersenneTwister(hash(name)), n))
    u = zeros(ComplexF64, m)
    U = zeros(ComplexF64, m, n)

    u_ref, J_ref = _eval_specs(specs, x)

    # ── Eval correctness vs ground truth ─────────────────────────────────
    SLP.execute!(u, I_eval, x)
    @test maximum(abs.(u .- u_ref)) < 1.0e-10

    # ── Jacobian correctness vs ground truth ─────────────────────────────
    SLP.execute!(u, U, I_jac, x)
    @test maximum(abs.(u .- u_ref)) < 1.0e-10
    @test maximum(abs.(U .- J_ref)) < 1.0e-10

    # ── Instruction count regression check ───────────────────────────────
    ne = length(I_eval.sequence.instructions)
    return @test ne <= max_eval_instrs
end

# ── Recorded instruction counts ──────────────────────────────────────────────
# These are the current eval instruction counts. Tests fail if we regress.
# If you improve the pipeline, lower these numbers.
#
# `eadd`, `emul`, and `sort_by_hash!` order terms and factors by StraightLinePrograms'
# package-owned 64-bit structural hash, so these counts are independent of `Base.hash`
# and Julia version.

const _MAX_EVAL_INSTRS = Dict(
    # Cyclic (real integer coefficients)
    "cyclic_3" => 6,
    "cyclic_4" => 10,
    "cyclic_5" => 18,
    "cyclic_6" => 26,
    "cyclic_7" => 37,
    # Chain (real integer coefficients, shared structure)
    "chain_3" => 17,
    "chain_4" => 23,
    "chain_5" => 28,
    "chain_6" => 32,
    "chain_7" => 38,
    # Dense quadratic (complex coefficients)
    "dense_quad_3" => 27,
    "dense_quad_4" => 49,
    "dense_quad_5" => 85,
    "dense_quad_6" => 130,
    # Random sparse 6×6 (complex coefficients, degree 2–4)
    "sparse6_1" => 84,
    "sparse6_2" => 94,
    "sparse6_3" => 92,
    "sparse6_4" => 78,
    "sparse6_5" => 87,
    "sparse6_6" => 93,
    "sparse6_7" => 89,
    "sparse6_8" => 89,
    # Random sparse 8×8 (complex coefficients, degree 2–4)
    "sparse8_1" => 160,
    "sparse8_2" => 167,
    "sparse8_3" => 166,
    "sparse8_4" => 163,
)

# ── Test suite ───────────────────────────────────────────────────────────────

@testset "Instruction count + correctness" begin
    @testset "Cyclic systems" begin
        for n in 3:7
            @testset "cyclic-$n" begin
                name = "cyclic_$n"
                _test_system(
                    name, _cyclic_specs(n);
                    max_eval_instrs = _MAX_EVAL_INSTRS[name]
                )
            end
        end
    end

    @testset "Chain systems" begin
        for n in 3:7
            @testset "chain-$n" begin
                name = "chain_$n"
                _test_system(
                    name, _chain_specs(n);
                    max_eval_instrs = _MAX_EVAL_INSTRS[name]
                )
            end
        end
    end

    @testset "Dense quadratic systems" begin
        for n in 3:6
            @testset "dense_quad-$n" begin
                name = "dense_quad_$n"
                _test_system(
                    name, _dense_quadratic_specs(n);
                    max_eval_instrs = _MAX_EVAL_INSTRS[name]
                )
            end
        end
    end

    @testset "Random sparse 6×6" begin
        for seed in 1:8
            @testset "sparse6_$seed" begin
                name = "sparse6_$seed"
                _test_system(
                    name,
                    _random_sparse_specs(MersenneTwister(seed), 6, 6; terms_per_poly = 10);
                    max_eval_instrs = _MAX_EVAL_INSTRS[name]
                )
            end
        end
    end

    @testset "Random sparse 8×8" begin
        for seed in 1:4
            @testset "sparse8_$seed" begin
                name = "sparse8_$seed"
                _test_system(
                    name,
                    _random_sparse_specs(MersenneTwister(100 + seed), 8, 8; terms_per_poly = 15);
                    max_eval_instrs = _MAX_EVAL_INSTRS[name]
                )
            end
        end
    end
end
