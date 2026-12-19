using Test
using Random: MersenneTwister
using DoubleDoubles: ComplexDF64
using DynamicPolynomials: @polyvar
using StraightLinePrograms: @var, Expression, CompileMode, Interpreter, execute!, SystemSpec,
    instruction_sequences, lower, default_variables,
    AbstractTapeBackend, InPlaceInterpreter, execute_jacobian!,
    reset_tape!, check_tape_backend, op_sqr,
    Evaluator, BatchInterpreter, FSVec, FSMat,
    evaluate!, evaluate_and_jacobian!, execute_batch!,
    constant_exact, compile_mode, variable, EMPTY_PARAMS,
    is_algebraic_op, execute_instruction_soa!, execute_instruction_dual_soa!,
    execute_instruction_alg_soa!, execute_instruction_alg_dual_soa!
import StraightLinePrograms: allocate_tape, tape_set!, tape_apply!

struct RefBackend <: AbstractTapeBackend
    short::Bool
end
RefBackend() = RefBackend(false)
struct IncompleteBackend <: AbstractTapeBackend end

allocate_tape(b::RefBackend, n::Int) =
    [Ref(0.0 + 0.0im) for _ in 1:(b.short ? 0 : n)]

tape_set!(::RefBackend, dst::Base.RefValue{ComplexF64}, src::Base.RefValue{ComplexF64}) =
    (dst[] = src[]; dst)
tape_set!(::RefBackend, dst::Base.RefValue{ComplexF64}, src::Number) =
    (dst[] = ComplexF64(src); dst)

for f in (-, inv, sqrt, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, exp, log)
    @eval tape_apply!(
        ::RefBackend, ::typeof($f), dst::Base.RefValue{ComplexF64}, x::Base.RefValue{ComplexF64},
    ) = (dst[] = ($f)(x[]); dst)
end
for f in (+, -, *, ^)
    @eval tape_apply!(
        ::RefBackend, ::typeof($f), dst::Base.RefValue{ComplexF64},
        x::Base.RefValue{ComplexF64}, y::Base.RefValue{ComplexF64},
    ) = (dst[] = ($f)(x[], y[]); dst)
end
tape_apply!(
    ::RefBackend, ::typeof(^), dst::Base.RefValue{ComplexF64},
    x::Base.RefValue{ComplexF64}, k::Int,
) = (dst[] = x[]^k; dst)

@testset "execute! rejects arguments of the wrong size" begin
    @var x y p
    kernels = lower(
        SystemSpec([x^2 + p * y, x * y - p], [x, y], [p]),
        CompileMode.INTERPRETED,
    )
    sequences = instruction_sequences(kernels)
    I = Interpreter(Vector{ComplexF64}, sequences.evaluate)
    J = Interpreter(Vector{ComplexF64}, sequences.jacobian)
    xv, pv = ComplexF64[1, 2], ComplexF64[3]
    u = zeros(ComplexF64, 2)
    U = zeros(ComplexF64, 2, 2)

    @test execute!(u, I, xv, pv) == ComplexF64[7, -1]
    execute!(u, U, J, xv, pv)
    @test U == ComplexF64[2 3; 2 1]

    @test_throws DimensionMismatch execute!(u, I, xv, ComplexF64[])
    @test_throws DimensionMismatch execute!(u, I, xv)
    @test_throws DimensionMismatch execute!(u, I, ComplexF64[1], pv)
    @test_throws DimensionMismatch execute!(zeros(ComplexF64, 1), I, xv, pv)
    @test_throws DimensionMismatch execute!(u, zeros(ComplexF64, 1, 2), J, xv, pv)
    @test_throws DimensionMismatch execute!(u, zeros(ComplexF64, 2, 1), J, xv, pv)
end

@testset "InPlaceInterpreter and AbstractTapeBackend" begin
    @test check_tape_backend(RefBackend, Base.RefValue{ComplexF64}) === nothing
    @test_throws ErrorException check_tape_backend(IncompleteBackend, Base.RefValue{ComplexF64})

    @var x y z a b
    exprs = [
        x^3 * y - x * y^2 + a * x^2 - 3 * b,
        (x + y + z + a)^2 - x^5 + x * y * z + x * y * z * a,
        x * y + z * a - b * x * y,
        exp(x / 4) + sin(y) + cos(z) + tan(x / 5) + sinh(x / 4) + cosh(y / 4) + tanh(z / 4),
        sqrt(x + 4) + log(y + 4) + asin(x / 6) + acos(y / 6) + atan(z / 6) + (x + 4)^(3 // 2),
        Expression(0),
    ]
    kernels = lower(SystemSpec(exprs, [x, y, z], [a, b]), CompileMode.INTERPRETED)
    seqs = instruction_sequences(kernels)

    ref_eval = Interpreter(Vector{ComplexF64}, seqs.evaluate)
    ref_jac = Interpreter(Vector{ComplexF64}, seqs.jacobian)

    make_cells(n) = [Ref(0.0 + 0.0im) for _ in 1:n]
    make_cell_mat(m, n) = [Ref(0.0 + 0.0im) for _ in 1:m, _ in 1:n]
    ip_eval = InPlaceInterpreter(RefBackend(), seqs.evaluate)
    ip_jac = InPlaceInterpreter(RefBackend(), seqs.jacobian)

    @test length(ip_eval) == length(seqs.evaluate)
    @test occursin("InPlaceInterpreter", sprint(show, ip_eval))

    xv = ComplexF64[0.4 + 0.2im, -0.3 + 0.5im, 0.6 - 0.1im]
    pv = ComplexF64[1.2 - 0.3im, -0.7 + 0.4im]

    u_ref = zeros(ComplexF64, length(exprs))
    U_ref = zeros(ComplexF64, length(exprs), 3)
    execute!(u_ref, ref_eval, xv, pv)
    execute!(u_ref, U_ref, ref_jac, xv, pv)

    u_ip = make_cells(length(exprs))
    U_ip = make_cell_mat(length(exprs), 3)
    @test execute!(u_ip, ip_eval, xv, pv) === u_ip
    @test getindex.(u_ip) ≈ u_ref rtol = 1.0e-12

    @test execute_jacobian!(U_ip, ip_jac, xv, pv) === U_ip
    @test getindex.(U_ip) ≈ U_ref rtol = 1.0e-12

    u_ip2 = make_cells(length(exprs))
    U_ip2 = make_cell_mat(length(exprs), 3)
    @test execute!(u_ip2, U_ip2, ip_jac, xv, pv) === u_ip2
    @test getindex.(u_ip2) ≈ u_ref rtol = 1.0e-12
    @test getindex.(U_ip2) ≈ U_ref rtol = 1.0e-12

    @test reset_tape!(ip_eval, RefBackend()) === ip_eval
    execute!(u_ip, ip_eval, xv, pv)
    @test getindex.(u_ip) ≈ u_ref rtol = 1.0e-12

    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv)
    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv, ComplexF64[])
    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv[1:2], pv)
    @test_throws DimensionMismatch execute!(make_cells(1), ip_eval, xv, pv)
    @test_throws DimensionMismatch execute_jacobian!(make_cell_mat(1, 3), ip_jac, xv, pv)
    @test_throws DimensionMismatch execute_jacobian!(make_cell_mat(length(exprs), 2), ip_jac, xv, pv)
    @test_throws DimensionMismatch reset_tape!(ip_eval, RefBackend(true))
    @test_throws DimensionMismatch InPlaceInterpreter(RefBackend(true), seqs.evaluate)

    pf_kernels = lower(SystemSpec([x^2 + 1], [x], Expression[]), CompileMode.INTERPRETED)
    pf_seqs = instruction_sequences(pf_kernels)
    pf_eval = InPlaceInterpreter(RefBackend(), pf_seqs.evaluate)
    pf_jac = InPlaceInterpreter(RefBackend(), pf_seqs.jacobian)
    u_pf = make_cells(1)
    U_pf = make_cell_mat(1, 1)
    execute!(u_pf, pf_eval, ComplexF64[3.0])
    @test u_pf[1][] ≈ 10.0
    execute_jacobian!(U_pf, pf_jac, ComplexF64[3.0])
    @test U_pf[1, 1][] ≈ 6.0
    execute!(u_pf, U_pf, pf_jac, ComplexF64[4.0])
    @test u_pf[1][] ≈ 17.0
    @test U_pf[1, 1][] ≈ 8.0
end

@testset "default_variables handles empty inputs and Expression parameters" begin
    @polyvar x y a
    @test default_variables(typeof(x^2)[], Expression[]) == Expression[]
    @test default_variables(typeof(x / y)[], Expression[]) == Expression[]
    @test default_variables([x^2 + a * y], [a]) == Expression[Expression(x), Expression(y)]
    @test default_variables([x^2 + a * y], [Expression(a)]) == Expression[Expression(x), Expression(y)]
    @test default_variables([x / (y + a)], [Expression(a)]) == Expression[Expression(x), Expression(y)]
end

@testset "structural zeros, exact_constant, and oversized compiled fallback" begin
    n = 20
    vars = [variable(:x, i) for i in 1:n]
    tri = [
        begin
            e = vars[i]^2 - Expression(1)
            i > 1 && (e += vars[i - 1] * vars[i])
            i < n && (e += vars[i] * vars[i + 1])
            e
        end for i in 1:n
    ]
    spec_tri = SystemSpec(tri, vars, Expression[])
    for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED)
        k = lower(spec_tri, mode)
        E = Evaluator(k)
        x = FSVec{ComplexF64}(randn(MersenneTwister(11), ComplexF64, n))
        u = FSVec{ComplexF64}(zeros(ComplexF64, n))
        U = FSMat{ComplexF64}(fill(ComplexF64(99.0, -99.0), n, n))
        evaluate_and_jacobian!(u, U, E, x, EMPTY_PARAMS)
        # Off-tridiagonal entries must be zeroed even when pre-filled with garbage.
        @test iszero(U[1, n])
        @test iszero(U[n, 1])
        @test U[1, 1] ≈ 2 * x[1] + x[2]
        @test U[1, 2] ≈ x[1]
        # DF64 path matches F64.
        xd = FSVec{ComplexDF64}(ComplexDF64.(collect(x)))
        ud = FSVec{ComplexDF64}(zeros(ComplexDF64, n))
        Ud = FSMat{ComplexDF64}(zeros(ComplexDF64, n, n))
        evaluate_and_jacobian!(ud, Ud, E, xd, EMPTY_PARAMS)
        @test ComplexF64.(collect(ud)) ≈ collect(u)
        @test ComplexF64.(collect(Ud)) ≈ collect(U)
    end
    @test constant_exact(instruction_sequences(lower(spec_tri, CompileMode.INTERPRETED)).evaluate, 1) isa
        Complex{Rational{BigInt}}

    # Dense quadratic with n=16 exceeds CODEGEN_MAX_INSTRUCTIONS in its Jacobian;
    # COMPILED and COMPILED_ALL must evaluate identically to INTERPRETED.
    rng = MersenneTwister(7)
    m = 16
    v16 = [variable(:y, i) for i in 1:m]
    dq = [
        sum(
            vcat(
                [Expression(randn(rng))],
                [Expression(randn(rng)) * v16[i] for i in 1:m],
                [Expression(randn(rng)) * v16[i] * v16[j] for i in 1:m for j in i:m],
            ),
        ) for _ in 1:m
    ]
    spec_dq = SystemSpec(dq, v16, Expression[])
    x16 = FSVec{ComplexF64}(randn(rng, ComplexF64, m))
    Ei = Evaluator(lower(spec_dq, CompileMode.INTERPRETED))
    ui = FSVec{ComplexF64}(zeros(ComplexF64, m))
    Ui = FSMat{ComplexF64}(zeros(ComplexF64, m, m))
    evaluate_and_jacobian!(ui, Ui, Ei, x16, EMPTY_PARAMS)
    for mode in (CompileMode.COMPILED, CompileMode.COMPILED_ALL)
        kc = lower(spec_dq, mode)
        @test compile_mode(kc) == mode
        Ec = Evaluator(kc)
        uc = FSVec{ComplexF64}(zeros(ComplexF64, m))
        Uc = FSMat{ComplexF64}(zeros(ComplexF64, m, m))
        evaluate_and_jacobian!(uc, Uc, Ec, x16, EMPTY_PARAMS)
        @test collect(uc) ≈ collect(ui)
        @test collect(Uc) ≈ collect(Ui)
    end

    # Oversized output buffers must preserve extra rows/columns in INTERPRETED mode
    # even when structural zero outputs are stripped (!all_u_assigned / !all_U_assigned).
    @var a b
    spec_zero = SystemSpec([Expression(0), a^2 + Expression(1)], [a, b], Expression[])
    seqs_zero = instruction_sequences(lower(spec_zero, CompileMode.INTERPRETED))
    I_z = Interpreter(Vector{ComplexF64}, seqs_zero.evaluate)
    J_z = Interpreter(Vector{ComplexF64}, seqs_zero.jacobian)
    u_over = fill(ComplexF64(7.0, -3.0), 4)
    U_over = fill(ComplexF64(11.0, -5.0), 4, 3)
    execute!(u_over, I_z, ComplexF64[2.0, 3.0])
    @test u_over[1] == 0.0 + 0.0im
    @test u_over[2] == 5.0 + 0.0im
    @test u_over[3] == ComplexF64(7.0, -3.0)
    @test u_over[4] == ComplexF64(7.0, -3.0)
    execute!(u_over, U_over, J_z, ComplexF64[2.0, 3.0])
    @test U_over[1, 1] == 0.0 && U_over[1, 2] == 0.0 && U_over[2, 2] == 0.0
    @test U_over[2, 1] == 4.0 + 0.0im
    @test all(==(ComplexF64(11.0, -5.0)), U_over[3:4, :])
    @test all(==(ComplexF64(11.0, -5.0)), U_over[:, 3])

    ip_z = InPlaceInterpreter(RefBackend(), seqs_zero.evaluate)
    ip_jz = InPlaceInterpreter(RefBackend(), seqs_zero.jacobian)
    u_ip_over = [Ref(ComplexF64(7.0, -3.0)) for _ in 1:4]
    U_ip_over = [Ref(ComplexF64(11.0, -5.0)) for _ in 1:4, _ in 1:3]
    execute!(u_ip_over, ip_z, ComplexF64[2.0, 3.0])
    @test u_ip_over[1][] == 0.0 + 0.0im
    @test u_ip_over[2][] == 5.0 + 0.0im
    @test u_ip_over[3][] == ComplexF64(7.0, -3.0)
    @test u_ip_over[4][] == ComplexF64(7.0, -3.0)
    execute!(u_ip_over, U_ip_over, ip_jz, ComplexF64[2.0, 3.0])
    @test U_ip_over[1, 1][] == 0.0 && U_ip_over[1, 2][] == 0.0 && U_ip_over[2, 2][] == 0.0
    @test U_ip_over[2, 1][] == 4.0 + 0.0im
    @test all(r -> r[] == ComplexF64(11.0, -5.0), U_ip_over[3:4, :])
    @test all(r -> r[] == ComplexF64(11.0, -5.0), U_ip_over[:, 3])
end

@testset "BatchInterpreter matches scalar Interpreter across lanes and ops" begin
    @var x y p q
    exprs = [
        x^3 + p * x * y - q * y^2 + sin(x) + 1 / y + x^(-2) + p^(-3),
        (x - y)^4 + p * exp(y) - x * q + (x + y + p + q) + x * y * p * q,
        Expression(0),
    ]
    spec = SystemSpec(exprs, [x, y], [p, q])
    seqs = instruction_sequences(lower(spec, CompileMode.INTERPRETED))
    I_eval = Interpreter(Vector{ComplexF64}, seqs.evaluate)
    I_jac = Interpreter(Vector{ComplexF64}, seqs.jacobian)
    BI_eval = BatchInterpreter(seqs.evaluate)
    BI_jac = BatchInterpreter(seqs.jacobian)
    @test startswith(sprint(show, BI_eval), "BatchInterpreter(")

    rng = MersenneTwister(19)
    for k in 1:4
        X = randn(rng, ComplexF64, 2, k)
        # Put an out-of-window small denominator in lane 1 to exercise exact fallback.
        X[2, 1] = ComplexF64(1.0e-180, -2.0e-180)
        pv = randn(rng, ComplexF64, 2)
        PM = randn(rng, ComplexF64, 2, k)
        ub = fill(ComplexF64(99.0, -99.0), 3, k)
        Ub = fill(ComplexF64(99.0, -99.0), 3, 2, k)

        execute_batch!(ub, BI_eval, X, pv)
        for l in 1:k
            us = zeros(ComplexF64, 3)
            execute!(us, I_eval, X[:, l], pv)
            @test ub[:, l] ≈ us
            @test iszero(ub[3, l])
        end

        execute_batch!(ub, Ub, BI_jac, X, PM)
        for l in 1:k
            us = zeros(ComplexF64, 3)
            Us = zeros(ComplexF64, 3, 2)
            execute!(us, Us, I_jac, X[:, l], PM[:, l])
            @test ub[:, l] ≈ us
            @test Ub[:, :, l] ≈ Us
            @test iszero(Ub[3, 1, l]) && iszero(Ub[3, 2, l])
        end
    end

    # Parameter-free batch evaluation + negative power at zero matches scalar op_pow_int.
    spec_pf = SystemSpec([x^(-2), y^2 + Expression(1)], [x, y], Expression[])
    seqs_pf = instruction_sequences(lower(spec_pf, CompileMode.INTERPRETED))
    BI_pf = BatchInterpreter(seqs_pf.evaluate)
    I_pf = Interpreter(Vector{ComplexF64}, seqs_pf.evaluate)
    X_pf = ComplexF64[0.0 2.0; 1.0 3.0]
    u_pf = zeros(ComplexF64, 2, 2)
    execute_batch!(u_pf, BI_pf, X_pf)
    u_s0 = zeros(ComplexF64, 2)
    execute!(u_s0, I_pf, X_pf[:, 1])
    @test isinf(real(u_pf[1, 1])) == isinf(real(u_s0[1]))
    @test isnan(imag(u_pf[1, 1])) == isnan(imag(u_s0[1]))
    u_s1 = zeros(ComplexF64, 2)
    execute!(u_s1, I_pf, X_pf[:, 2])
    @test u_pf[:, 2] ≈ u_s1

    @test_throws DimensionMismatch execute_batch!(
        zeros(ComplexF64, 3, 5), BI_eval, zeros(ComplexF64, 2, 5), zeros(ComplexF64, 2),
    )
end

@testset "execute_instruction_dual_soa! matches directional derivative" begin
    @var x y a b
    exprs = [
        x^3 * a + b * y^2 + sin(a * x) + atan(b * y) - exp(b) + inv(x + b),
        x * y * a * b - a * x^2,
    ]
    seq = instruction_sequences(lower(SystemSpec(exprs, [x, y], [a, b]), CompileMode.INTERPRETED)).evaluate
    xv = ComplexF64[1.3 + 0.2im, -0.7 + 0.4im]
    pv = ComplexF64[0.5 - 0.1im, 0.8 + 0.3im]
    dp = ComplexF64[0.4 + 0.2im, -0.3 + 0.1im]

    tape_v = zeros(ComplexF64, 2, seq.tape_space_needed)
    tape_d = zeros(ComplexF64, 2, seq.tape_space_needed)
    coff = first(seq.constants_range) - 1
    poff = first(seq.parameters_range) - 1
    voff = first(seq.variables_range) - 1
    for row in (Int32(1), Int32(2))
        for (i, c) in enumerate(seq.constants)
            tape_v[row, coff + i] = c
        end
        for i in 1:2
            tape_v[row, voff + i] = xv[i]
            tape_v[row, poff + i] = pv[i]
            tape_d[row, poff + i] = dp[i]
        end
        for instr in seq.instructions
            execute_instruction_dual_soa!(tape_v, tape_d, row, instr) || break
        end
    end

    I = Interpreter(Vector{ComplexF64}, seq)
    u0 = zeros(ComplexF64, 2)
    u_plus = zeros(ComplexF64, 2)
    u_minus = zeros(ComplexF64, 2)
    δ = 1.0e-7
    execute!(u0, I, xv, pv)
    execute!(u_plus, I, xv, pv .+ δ .* dp)
    execute!(u_minus, I, xv, pv .- δ .* dp)
    fd = (u_plus .- u_minus) ./ (2 * δ)

    got_v = zeros(ComplexF64, 2)
    got_d = zeros(ComplexF64, 2)
    for (r, s) in seq.u_assignments
        got_v[r] = tape_v[2, s]
        got_d[r] = tape_d[2, s]
    end
    @test isapprox(got_v, u0; rtol = 1.0e-14, atol = 1.0e-14)
    @test isapprox(got_d, fd; rtol = 1.0e-8, atol = 1.0e-8)
end

@testset "algebraic SoA SLP dispatch matches full dispatch" begin
    @var x y a b
    exprs = [x^3 * a + b * y^2 - a * b * x * y + inv(x + b), x^2 - y^2 + a * y - b]
    seq = instruction_sequences(lower(SystemSpec(exprs, [x, y], [a, b]), CompileMode.INTERPRETED)).evaluate
    @test all(instr -> is_algebraic_op(instr.op), seq.instructions)

    xv = ComplexF64[1.1 - 0.3im, -0.5 + 0.8im]
    pv = ComplexF64[0.7 + 0.2im, -0.4 + 0.6im]
    dp = ComplexF64[-0.2 + 0.5im, 0.3 - 0.1im]
    coff = first(seq.constants_range) - 1
    poff = first(seq.parameters_range) - 1
    voff = first(seq.variables_range) - 1

    tape_full = zeros(ComplexF64, 1, seq.tape_space_needed)
    tape_alg = zeros(ComplexF64, 1, seq.tape_space_needed)
    tape_dv = zeros(ComplexF64, 1, seq.tape_space_needed)
    tape_dd = zeros(ComplexF64, 1, seq.tape_space_needed)
    tape_av = zeros(ComplexF64, 1, seq.tape_space_needed)
    tape_ad = zeros(ComplexF64, 1, seq.tape_space_needed)

    for (i, c) in enumerate(seq.constants)
        tape_full[1, coff + i] = c
        tape_alg[1, coff + i] = c
        tape_dv[1, coff + i] = c
        tape_av[1, coff + i] = c
    end
    for i in 1:2
        tape_full[1, voff + i] = xv[i]
        tape_alg[1, voff + i] = xv[i]
        tape_dv[1, voff + i] = xv[i]
        tape_av[1, voff + i] = xv[i]
        tape_full[1, poff + i] = pv[i]
        tape_alg[1, poff + i] = pv[i]
        tape_dv[1, poff + i] = pv[i]
        tape_av[1, poff + i] = pv[i]
        tape_dd[1, poff + i] = dp[i]
        tape_ad[1, poff + i] = dp[i]
    end
    for instr in seq.instructions
        execute_instruction_soa!(tape_full, Int32(1), instr) || break
    end
    for instr in seq.instructions
        execute_instruction_alg_soa!(tape_alg, Int32(1), instr) || break
    end
    for instr in seq.instructions
        execute_instruction_dual_soa!(tape_dv, tape_dd, Int32(1), instr) || break
    end
    for instr in seq.instructions
        execute_instruction_alg_dual_soa!(tape_av, tape_ad, Int32(1), instr) || break
    end
    @test tape_alg == tape_full
    @test tape_av == tape_dv
    @test tape_ad == tape_dd
end
