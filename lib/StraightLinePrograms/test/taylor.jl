using Test
using Random: MersenneTwister
using DoubleDoubles: DoubleF64, ComplexDF64
using StraightLinePrograms: @var, Expression, TaylorVector, CompileMode
using StraightLinePrograms: SystemSpec, Evaluator, lower, EMPTY_PARAMS
using StraightLinePrograms: evaluate!, evaluate_and_jacobian!, taylor!, taylor_pair!
using StraightLinePrograms: evaluate_once!, evaluate_and_jacobian_once!, taylor_op_pow_int
using StraightLinePrograms: constant_param_derivative, FSVec, FSMat

@testset "incremental taylor! and taylor_pair! across modes" begin
    @var x y z a b
    exprs = Expression[
        x^3 * y - a * x * y^2 + x^2 - 3b + (x + y)^4 - inv(z + a),
        sqrt(x + 2a) * exp(y - b) + sin(x * z) - cos(y) + z^5 + Expression(0),
        (x * y + y * z + z * x) * (x + y + z + a) - (x * b - y * a),
        Expression(0),
    ]
    vars = Expression[x, y, z]
    params = Expression[a, b]
    spec = SystemSpec(exprs, vars, params)

    eval_i = Evaluator(lower(spec, CompileMode.INTERPRETED))
    eval_c = Evaluator(lower(spec, CompileMode.COMPILED))
    eval_ca = Evaluator(lower(spec, CompileMode.COMPILED_ALL))

    rng = MersenneTwister(0x5170)
    c0 = randn(rng, ComplexF64, 3) .+ (2.0 + 0.5im)
    c1 = randn(rng, ComplexF64, 3)
    c2 = randn(rng, ComplexF64, 3)
    c3 = randn(rng, ComplexF64, 3)
    p0 = ComplexF64[0.7 - 0.2im, -0.4 + 0.6im]
    p1 = ComplexF64[0.2 + 0.1im, -0.3 - 0.1im]
    p2 = ComplexF64[-0.05 + 0.04im, 0.08 - 0.02im]
    p3 = ComplexF64[0.01 - 0.03im, -0.02 + 0.05im]

    p_vec = FSVec{ComplexF64}(p0)
    tx1_zero = TaylorVector{2, ComplexF64}(3)
    tx1 = TaylorVector{2, ComplexF64}(3)
    tx2_zero = TaylorVector{3, ComplexF64}(3)
    tx2 = TaylorVector{3, ComplexF64}(3)
    tx3_zero = TaylorVector{4, ComplexF64}(3)
    tx3 = TaylorVector{4, ComplexF64}(3)
    for i in 1:3
        tx1_zero[i] = (c0[i], zero(ComplexF64))
        tx1[i] = (c0[i], c1[i])
        tx2_zero[i] = (c0[i], c1[i], zero(ComplexF64))
        tx2[i] = (c0[i], c1[i], c2[i])
        tx3_zero[i] = (c0[i], c1[i], c2[i], zero(ComplexF64))
        tx3[i] = (c0[i], c1[i], c2[i], c3[i])
    end

    tp1 = TaylorVector{2, ComplexF64}(2)
    tp2 = TaylorVector{3, ComplexF64}(2)
    tp3 = TaylorVector{4, ComplexF64}(2)
    for i in 1:2
        tp1[i] = (p0[i], p1[i])
        tp2[i] = (p0[i], p1[i], p2[i])
        tp3[i] = (p0[i], p1[i], p2[i], p3[i])
    end

    m = length(exprs)
    ui = FSVec{ComplexF64}(zeros(ComplexF64, m))
    uc = FSVec{ComplexF64}(zeros(ComplexF64, m))
    uca = FSVec{ComplexF64}(zeros(ComplexF64, m))

    # 1. Standard predictor sequence: (c0, 0) -> (c0, c1, 0) -> (c0, c1, c2, 0) with tp
    for (vK, tx, tp) in ((Val(1), tx1_zero, tp1), (Val(2), tx2_zero, tp2), (Val(3), tx3_zero, tp3))
        taylor!(ui, vK, eval_i, tx, tp)
        taylor!(uc, vK, eval_c, tx, tp)
        taylor!(uca, vK, eval_ca, tx, tp)
        @test ui ≈ uca rtol = 1.0e-13 atol = 1.0e-14
        @test uc == ui
        # Fresh cold evaluator must produce identical values to incremental reuse
        fresh = Evaluator(lower(spec, CompileMode.INTERPRETED))
        uf = FSVec{ComplexF64}(zeros(ComplexF64, m))
        taylor!(uf, vK, fresh, tx, tp)
        @test ui == uf
    end

    # 2. StraightLineHomotopy sequence: Val(1)(c0,c1) -> Val(2)(c0,c1,0) -> Val(2)(c0,c1,c2) -> Val(3)(c0,c1,c2,0)
    for (vK, tx) in (
            (Val(1), tx1), (Val(2), tx2_zero), (Val(2), tx2), (Val(3), tx3_zero), (Val(3), tx3),
        )
        taylor!(ui, vK, eval_i, tx, p_vec)
        taylor!(uca, vK, eval_ca, tx, p_vec)
        @test ui ≈ uca rtol = 1.0e-13 atol = 1.0e-14
        fresh = Evaluator(lower(spec, CompileMode.INTERPRETED))
        uf = FSVec{ComplexF64}(zeros(ComplexF64, m))
        taylor!(uf, vK, fresh, tx, p_vec)
        @test ui == uf
    end

    # 3. `taylor_pair!` extracts orders K-1 and K in one pass across all modes & param forms
    for E in (eval_i, eval_c, eval_ca)
        u_prev = FSVec{ComplexF64}(ones(ComplexF64, m))
        u_curr = FSVec{ComplexF64}(ones(ComplexF64, m))
        ref_prev = FSVec{ComplexF64}(zeros(ComplexF64, m))
        ref_curr = FSVec{ComplexF64}(zeros(ComplexF64, m))

        taylor!(ref_prev, Val(1), E, tx1, p_vec)
        taylor!(ref_curr, Val(2), E, tx2, p_vec)
        taylor_pair!(u_prev, u_curr, Val(2), E, tx2, p_vec)
        @test u_prev == ref_prev
        @test u_curr == ref_curr

        taylor!(ref_prev, Val(2), E, tx2, p_vec)
        taylor!(ref_curr, Val(3), E, tx3, p_vec)
        taylor_pair!(u_prev, u_curr, Val(3), E, tx3, p_vec)
        @test u_prev == ref_prev
        @test u_curr == ref_curr

        taylor!(ref_prev, Val(1), E, tx1, tp1)
        taylor!(ref_curr, Val(2), E, tx2, tp2)
        taylor_pair!(u_prev, u_curr, Val(2), E, tx2, tp2)
        @test u_prev == ref_prev
        @test u_curr == ref_curr

        taylor!(ref_prev, Val(2), E, tx2, tp2)
        taylor!(ref_curr, Val(3), E, tx3, tp3)
        taylor_pair!(u_prev, u_curr, Val(3), E, tx3, tp3)
        @test u_prev == ref_prev
        @test u_curr == ref_curr
    end

    # 4. NaN propagation across incremental calls
    tx1_nan = TaylorVector{2, ComplexF64}(3)
    tx2_nan = TaylorVector{3, ComplexF64}(3)
    tx1_nan[1] = (ComplexF64(NaN, 0.0), c1[1])
    tx2_nan[1] = (ComplexF64(NaN, 0.0), c1[1], c2[1])
    for i in 2:3
        tx1_nan[i] = (c0[i], c1[i])
        tx2_nan[i] = (c0[i], c1[i], c2[i])
    end
    taylor!(ui, Val(1), eval_i, tx1_nan, p_vec)
    @test isnan(ui[1])
    taylor!(ui, Val(2), eval_i, tx2_nan, p_vec)
    @test isnan(ui[1])
    @test iszero(ui[4])

    # 5. Affine parameter fast path (`tp::TaylorVector{2}`) at orders 1, 2, 3 across modes,
    #    including nonlinear parameter combinations, pure-parameter equations, and mixed reuse
    exprs_aff = Expression[
        exprs...;
        a + 2b - 1;
        a^2 * b - (a * b) * (a - b);
        (a * x) * (b * y) + (2a) * (3b) * z;
    ]
    spec_aff = SystemSpec(exprs_aff, vars, params)
    ev_i = Evaluator(lower(spec_aff, CompileMode.INTERPRETED))
    ev_c = Evaluator(lower(spec_aff, CompileMode.COMPILED))
    ev_ca = Evaluator(lower(spec_aff, CompileMode.COMPILED_ALL))

    tp2_zero = TaylorVector{3, ComplexF64}(2)
    tp3_zero = TaylorVector{4, ComplexF64}(2)
    for i in 1:2
        tp2_zero[i] = (p0[i], p1[i], zero(ComplexF64))
        tp3_zero[i] = (p0[i], p1[i], zero(ComplexF64), zero(ComplexF64))
    end
    ma = length(exprs_aff)
    u_ref = FSVec{ComplexF64}(zeros(ComplexF64, ma))
    u_i = FSVec{ComplexF64}(zeros(ComplexF64, ma))
    u_c = FSVec{ComplexF64}(zeros(ComplexF64, ma))
    u_ca = FSVec{ComplexF64}(zeros(ComplexF64, ma))

    for (vK, tx, tp_pad) in (
            (Val(1), tx1_zero, tp1),
            (Val(2), tx2_zero, tp2_zero),
            (Val(3), tx3_zero, tp3_zero),
            (Val(2), tx2, tp2_zero),
            (Val(3), tx3, tp3_zero),
        )
        fresh_ref = Evaluator(lower(spec_aff, CompileMode.INTERPRETED))
        taylor!(u_ref, vK, fresh_ref, tx, tp_pad)
        taylor!(u_i, vK, ev_i, tx, tp1)
        taylor!(u_c, vK, ev_c, tx, tp1)
        taylor!(u_ca, vK, ev_ca, tx, tp1)
        @test u_i == u_ref
        @test u_c == u_ref
        @test u_ca ≈ u_ref rtol = 1.0e-13 atol = 1.0e-14
    end

    # Changing only parameter 2 while parameter 1 and `tx` stay fixed must still invalidate
    tp1_mod = TaylorVector{2, ComplexF64}(2)
    tp1_mod[1] = (p0[1], p1[1])
    tp1_mod[2] = (p0[2], p1[2] + (0.5 - 0.25im))
    tp3_mod = TaylorVector{4, ComplexF64}(2)
    tp3_mod[1] = (p0[1], p1[1], zero(ComplexF64), zero(ComplexF64))
    tp3_mod[2] = (p0[2], p1[2] + (0.5 - 0.25im), zero(ComplexF64), zero(ComplexF64))
    taylor!(u_i, Val(3), ev_i, tx3, tp1_mod)
    taylor!(u_ca, Val(3), ev_ca, tx3, tp1_mod)
    taylor!(u_ref, Val(3), Evaluator(lower(spec_aff, CompileMode.INTERPRETED)), tx3, tp3_mod)
    @test u_i == u_ref
    @test u_ca ≈ u_ref rtol = 1.0e-13 atol = 1.0e-14

    # Switching from non-affine `tp3` back to affine `tp1` with identical `(p0, p1)`
    tp3_nonaff = TaylorVector{4, ComplexF64}(2)
    for i in 1:2
        tp3_nonaff[i] = (p0[i], p1[i], p2[i], p3[i])
    end
    taylor!(u_i, Val(3), ev_i, tx3, tp3_nonaff)
    taylor!(u_i, Val(3), ev_i, tx3, tp1)
    taylor!(u_ref, Val(3), Evaluator(lower(spec_aff, CompileMode.INTERPRETED)), tx3, tp3_zero)
    @test u_i == u_ref

    # 6. Parameter-free `COMPILED_ALL` skips parametric RGFs and handles 0-length `tp`
    exprs_np = Expression[x^3 * y - x * y^2 + z^2 - 1, sin(x * z) + exp(y) - 2]
    spec_np = SystemSpec(exprs_np, vars, Expression[])
    ev_np_i = Evaluator(lower(spec_np, CompileMode.INTERPRETED))
    ev_np_ca = Evaluator(lower(spec_np, CompileMode.COMPILED_ALL))
    unp_i = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    unp_ca = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    tp_empty2 = TaylorVector{2, ComplexF64}(0)
    tp_empty3 = TaylorVector{3, ComplexF64}(0)
    tp_empty4 = TaylorVector{4, ComplexF64}(0)
    for (vK, tx, tp_e) in (
            (Val(1), tx1, tp_empty2),
            (Val(2), tx2, tp_empty3),
            (Val(3), tx3, tp_empty4),
            (Val(2), tx2, tp_empty2),
            (Val(3), tx3, tp_empty2),
        )
        taylor!(unp_i, vK, ev_np_i, tx, EMPTY_PARAMS)
        taylor!(unp_ca, vK, ev_np_ca, tx, EMPTY_PARAMS)
        @test unp_ca ≈ unp_i rtol = 1.0e-13 atol = 1.0e-14
        taylor!(unp_ca, vK, ev_np_ca, tx, tp_e)
        @test unp_ca ≈ unp_i rtol = 1.0e-13 atol = 1.0e-14
    end
    x_np = FSVec{ComplexF64}(c0)
    taylor!(unp_i, Val(1), ev_np_i, x_np, tp_empty2)
    taylor!(unp_ca, Val(1), ev_np_ca, x_np, tp_empty2)
    @test iszero(unp_i)
    @test iszero(unp_ca)
end

@testset "scalar-x Val(1), Taylor DCE edge cases, prefix views, and BigFloat tape" begin
    @var x y z a b c
    exprs_dce = Expression[
        # Pure additive & subtractive reductions: SUB(dead, live), SUB(live, dead), ADD3, ADD4
        (x^2 + y^3) - a,
        a - (x^2 + y^3),
        x + y + z + a + 2.0,
        a + b + c + 3.0,
        # Muladd / mulsub / submul / mulmuladd / mulmulsub with one dead branch
        x * y + a,
        x * y - a,
        a - x * y,
        a * x + y * z,
        y * z - a * x,
        (a + 1.0) * (b - 2.0) + x * z,
        # Rational, negative powers, trig, exp/log/sqrt with mixed scalar-x and affine-p
        inv(x + a) + inv(y * z + 2.0) - b,
        sin(x + a) - cos(y) + tan(b + 0.5) + (x + y + a)^(-2),
        sqrt(x + 3.0) * exp(a - y) + log(z + b) - 7.0,
        # Purely constant and purely variable equations (zero derivative wrt p or higher p)
        x^3 - 2 * y * z + 5.0,
        Expression(4.0 - 1.5im),
    ]
    vars = Expression[x, y, z]
    params = Expression[a, b, c]
    spec = SystemSpec(exprs_dce, vars, params)

    ev_i = Evaluator(lower(spec, CompileMode.INTERPRETED))
    ev_c = Evaluator(lower(spec, CompileMode.COMPILED))
    ev_ca = Evaluator(lower(spec, CompileMode.COMPILED_ALL))

    rng = MersenneTwister(0x94d2)
    x0 = ComplexF64[1.4 + 0.3im, -0.8 + 1.1im, 2.1 - 0.4im]
    x1 = randn(rng, ComplexF64, 3)
    x2 = randn(rng, ComplexF64, 3)
    x3 = randn(rng, ComplexF64, 3)
    p0 = ComplexF64[0.6 - 0.2im, 0.9 + 0.3im, -0.5 + 0.4im]
    p1 = ComplexF64[-0.3 + 0.7im, 0.4 - 0.1im, 0.2 + 0.5im]
    p2 = randn(rng, ComplexF64, 3)
    p3 = randn(rng, ComplexF64, 3)

    xv = FSVec{ComplexF64}(x0)
    pv = FSVec{ComplexF64}(p0)

    # Backing matrix has 4 rows while TaylorVector views have N = 2 or 3 (stride > N).
    mat_x = FSMat{ComplexF64}(zeros(ComplexF64, 4, 3))
    tx4 = TaylorVector{4, ComplexF64}(mat_x)
    for i in 1:3
        tx4[i] = (x0[i], x1[i], x2[i], x3[i])
    end
    tx2_view = TaylorVector{2, ComplexF64}(mat_x)
    tx3_view = TaylorVector{3, ComplexF64}(mat_x)

    tx1_zero = TaylorVector{2, ComplexF64}(3)
    for i in 1:3
        tx1_zero[i] = (x0[i], zero(ComplexF64))
    end

    mat_p = FSMat{ComplexF64}(zeros(ComplexF64, 4, 3))
    mat_p_aff = FSMat{ComplexF64}(zeros(ComplexF64, 4, 3))
    tp4 = TaylorVector{4, ComplexF64}(mat_p)
    tp4_aff = TaylorVector{4, ComplexF64}(mat_p_aff)
    for i in 1:3
        tp4[i] = (p0[i], p1[i], p2[i], p3[i])
        tp4_aff[i] = (p0[i], p1[i], zero(ComplexF64), zero(ComplexF64))
    end
    tp1_view = TaylorVector{2, ComplexF64}(mat_p_aff)
    tp2_view = TaylorVector{3, ComplexF64}(mat_p)
    tp2_aff = TaylorVector{3, ComplexF64}(mat_p_aff)

    m = length(exprs_dce)
    u_ref = FSVec{ComplexF64}(zeros(ComplexF64, m))
    u_i = FSVec{ComplexF64}(zeros(ComplexF64, m))
    u_c = FSVec{ComplexF64}(zeros(ComplexF64, m))
    u_ca = FSVec{ComplexF64}(zeros(ComplexF64, m))

    # eval and jacobian consistency across modes
    U_i = FSMat{ComplexF64}(zeros(ComplexF64, m + 2, 3))
    U_ca = FSMat{ComplexF64}(zeros(ComplexF64, m + 2, 3))
    evaluate!(u_i, ev_i, xv, pv)
    evaluate!(u_ca, ev_ca, xv, pv)
    @test u_ca ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    evaluate_and_jacobian!(u_i, U_i, ev_i, xv, pv)
    evaluate_and_jacobian!(u_ca, U_ca, ev_ca, xv, pv)
    @test u_ca ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    @test U_ca ≈ U_i rtol = 1.0e-13 atol = 1.0e-14

    # Scalar-x Val(1) followed by incremental Val(2) and Val(3) with stride-4 prefix views
    taylor!(u_ref, Val(1), Evaluator(lower(spec, CompileMode.INTERPRETED)), tx1_zero, tp1_view)
    taylor!(u_i, Val(1), ev_i, xv, tp1_view)
    taylor!(u_c, Val(1), ev_c, xv, tp1_view)
    taylor!(u_ca, Val(1), ev_ca, xv, tp1_view)
    @test u_i == u_ref
    @test u_c == u_ref
    @test u_ca ≈ u_ref rtol = 1.0e-13 atol = 1.0e-14
    @test iszero(u_ca[m - 1])
    @test iszero(u_ca[m])

    taylor!(u_ref, Val(2), Evaluator(lower(spec, CompileMode.INTERPRETED)), tx3_view, tp2_aff)
    taylor!(u_i, Val(2), ev_i, tx3_view, tp1_view)
    taylor!(u_ca, Val(2), ev_ca, tx3_view, tp1_view)
    @test u_i == u_ref
    @test u_ca ≈ u_ref rtol = 1.0e-13 atol = 1.0e-14
    @test iszero(u_ca[4])
    @test iszero(u_ca[m])

    taylor!(u_ref, Val(3), Evaluator(lower(spec, CompileMode.INTERPRETED)), tx4, tp4_aff)
    taylor!(u_i, Val(3), ev_i, tx4, tp1_view)
    taylor!(u_ca, Val(3), ev_ca, tx4, tp1_view)
    @test u_i == u_ref
    @test u_ca ≈ u_ref rtol = 1.0e-13 atol = 1.0e-14
    @test iszero(u_ca[4])
    @test iszero(u_ca[m])

    # Full parametric Taylor & taylor_pair with stride-4 prefix views
    for (vK, tx_v, tp_v) in ((Val(1), tx2_view, tp1_view), (Val(2), tx3_view, tp2_view), (Val(3), tx4, tp4))
        taylor!(u_i, vK, Evaluator(lower(spec, CompileMode.INTERPRETED)), tx_v, tp_v)
        taylor!(u_ca, vK, ev_ca, tx_v, tp_v)
        @test u_ca ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    end

    up_i = FSVec{ComplexF64}(zeros(ComplexF64, m))
    uc_i = FSVec{ComplexF64}(zeros(ComplexF64, m))
    up_ca = FSVec{ComplexF64}(zeros(ComplexF64, m))
    uc_ca = FSVec{ComplexF64}(zeros(ComplexF64, m))
    for (vK, tx_v, tp_v) in ((Val(2), tx3_view, tp2_view), (Val(3), tx4, tp4))
        taylor_pair!(up_i, uc_i, vK, ev_i, tx_v, tp_v)
        taylor_pair!(up_ca, uc_ca, vK, ev_ca, tx_v, tp_v)
        @test up_ca ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
        @test uc_ca ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14
    end

    # Non-isbitstype (`Complex{BigFloat}`) Interpreter fallback (`execute_instructions_mem!`)
    using StraightLinePrograms: Interpreter, execute!, instruction_sequences
    seqs = instruction_sequences(lower(spec, CompileMode.INTERPRETED))
    I_bf = Interpreter(Vector{Complex{BigFloat}}, seqs.jacobian)
    x_bf = Complex{BigFloat}.(x0)
    p_bf = Complex{BigFloat}.(p0)
    u_bf = zeros(Complex{BigFloat}, m)
    U_bf = zeros(Complex{BigFloat}, m, 3)
    execute!(u_bf, U_bf, I_bf, x_bf, p_bf)
    evaluate!(u_i, ev_i, xv, pv)
    @test ComplexF64.(u_bf) ≈ collect(u_i) rtol = 1.0e-13
    @test ComplexF64.(U_bf) ≈ collect(U_i)[1:m, 1:3] rtol = 1.0e-13
end

@testset "COMPILED_ALL incremental (Val(2), Val(3)) tape hit, miss, and NaN" begin
    @var x y z a b
    exprs_p = Expression[
        (x^2 + y * z)^3 - a * (x * y)^2 + inv(z + a) + sqrt(x + 2b) * exp(y - a),
        (x * y * z) * (x + y + a) + (x + b)^4 - sin(x * z) + cos(y + b),
    ]
    spec_p = SystemSpec(exprs_p, Expression[x, y, z], Expression[a, b])
    kernels_p_i = lower(spec_p, CompileMode.INTERPRETED)
    kernels_p_ca = lower(spec_p, CompileMode.COMPILED_ALL)

    exprs_np = Expression[
        (x^2 + y * z)^3 - (x * y)^2 + inv(z + 1.5) + sqrt(x + 2.0) * exp(y),
        (x * y * z) * (x + y + 1.0) + (x - 0.5)^4 - sin(x * z) + cos(y),
    ]
    spec_np = SystemSpec(exprs_np, Expression[x, y, z], Expression[])
    kernels_np_i = lower(spec_np, CompileMode.INTERPRETED)
    kernels_np_ca = lower(spec_np, CompileMode.COMPILED_ALL)

    ev1 = Evaluator(kernels_p_ca)
    ev2 = Evaluator(kernels_p_ca)

    rng = MersenneTwister(0x4b02)
    x0 = ComplexF64[1.3 + 0.2im, -0.7 + 0.9im, 1.8 - 0.3im]
    x1 = randn(rng, ComplexF64, 3)
    x2 = randn(rng, ComplexF64, 3)
    x3 = randn(rng, ComplexF64, 3)
    p0 = ComplexF64[0.5 - 0.2im, 1.1 + 0.4im]
    p1 = ComplexF64[-0.2 + 0.3im, 0.4 - 0.1im]
    p2 = randn(rng, ComplexF64, 2)
    p3 = randn(rng, ComplexF64, 2)

    tx2_z = TaylorVector{3, ComplexF64}(3)
    tx3_hit = TaylorVector{4, ComplexF64}(3)
    for i in 1:3
        tx2_z[i] = (x0[i], x1[i], zero(ComplexF64))
        tx3_hit[i] = (x0[i], x1[i], x2[i], x3[i])
    end

    tp1 = TaylorVector{2, ComplexF64}(2)
    tp2 = TaylorVector{3, ComplexF64}(2)
    tp3 = TaylorVector{4, ComplexF64}(2)
    for j in 1:2
        tp1[j] = (p0[j], p1[j])
        tp2[j] = (p0[j], p1[j], p2[j])
        tp3[j] = (p0[j], p1[j], p2[j], p3[j])
    end

    u_i = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    u_cold = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    u_hit = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    up_i = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    uc_i = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    up_cold = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    uc_cold = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    up_hit = FSVec{ComplexF64}(zeros(ComplexF64, 2))
    uc_hit = FSVec{ComplexF64}(zeros(ComplexF64, 2))

    # 1. Non-parametric: standalone Val(3) miss vs Val(2)->Val(3) hit (`taylor!` & `taylor_pair!`)
    taylor!(u_i, Val(3), Evaluator(kernels_np_i), tx3_hit, EMPTY_PARAMS)
    taylor!(u_cold, Val(3), Evaluator(kernels_np_ca), tx3_hit, EMPTY_PARAMS)
    ev_np = Evaluator(kernels_np_ca)
    taylor!(u_hit, Val(2), ev_np, tx2_z, EMPTY_PARAMS)
    taylor!(u_hit, Val(3), ev_np, tx3_hit, EMPTY_PARAMS)
    @test u_cold ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

    taylor_pair!(up_i, uc_i, Val(3), Evaluator(kernels_np_i), tx3_hit, EMPTY_PARAMS)
    taylor_pair!(up_cold, uc_cold, Val(3), Evaluator(kernels_np_ca), tx3_hit, EMPTY_PARAMS)
    ev_npp = Evaluator(kernels_np_ca)
    taylor_pair!(up_hit, uc_hit, Val(2), ev_npp, tx2_z, EMPTY_PARAMS)
    taylor_pair!(up_hit, uc_hit, Val(3), ev_npp, tx3_hit, EMPTY_PARAMS)
    @test up_cold ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
    @test uc_cold ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14
    @test up_hit ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
    @test uc_hit ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14

    # 2. Affine-param & full-param: standalone Val(3) miss vs Val(2)->Val(3) hit
    taylor!(u_i, Val(3), Evaluator(kernels_p_i), tx3_hit, tp1)
    taylor!(u_cold, Val(3), Evaluator(kernels_p_ca), tx3_hit, tp1)
    ev_ap = Evaluator(kernels_p_ca)
    taylor!(u_hit, Val(2), ev_ap, tx2_z, tp1)
    taylor!(u_hit, Val(3), ev_ap, tx3_hit, tp1)
    @test u_cold ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

    taylor!(u_i, Val(3), Evaluator(kernels_p_i), tx3_hit, tp3)
    taylor!(u_cold, Val(3), Evaluator(kernels_p_ca), tx3_hit, tp3)
    ev_fp = Evaluator(kernels_p_ca)
    taylor!(u_hit, Val(2), ev_fp, tx2_z, tp2)
    taylor!(u_hit, Val(3), ev_fp, tx3_hit, tp3)
    @test u_cold ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

    # Cross-tag switch (Val(2) affine-param -> Val(3) full-param with nonzero p2/p3) must miss
    taylor!(u_hit, Val(2), ev_fp, tx2_z, tp1)
    taylor!(u_hit, Val(3), ev_fp, tx3_hit, tp3)
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

    taylor_pair!(up_i, uc_i, Val(3), Evaluator(kernels_p_i), tx3_hit, tp3)
    taylor_pair!(up_cold, uc_cold, Val(3), Evaluator(kernels_p_ca), tx3_hit, tp3)
    ev_fpp = Evaluator(kernels_p_ca)
    taylor_pair!(up_hit, uc_hit, Val(2), ev_fpp, tx2_z, tp2)
    taylor_pair!(up_hit, uc_hit, Val(3), ev_fpp, tx3_hit, tp3)
    @test up_cold ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
    @test uc_cold ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14
    @test up_hit ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
    @test uc_hit ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14

    # 3. Mutating x1, x0, p1, or p0 after Val(2) must miss cache and match INTERPRETED
    tx3_mut_x1 = TaylorVector{4, ComplexF64}(3)
    tx3_mut_x0 = TaylorVector{4, ComplexF64}(3)
    for i in 1:3
        tx3_mut_x1[i] = (x0[i], i == 2 ? x1[i] + 0.25 : x1[i], x2[i], x3[i])
        tx3_mut_x0[i] = (i == 3 ? x0[i] - 0.15im : x0[i], x1[i], x2[i], x3[i])
    end
    for tx_m in (tx3_mut_x1, tx3_mut_x0)
        taylor!(u_hit, Val(2), ev_ap, tx2_z, tp1)
        taylor!(u_hit, Val(3), ev_ap, tx_m, tp1)
        taylor!(u_i, Val(3), Evaluator(kernels_p_i), tx_m, tp1)
        @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

        taylor_pair!(up_hit, uc_hit, Val(2), ev_npp, tx2_z, EMPTY_PARAMS)
        taylor_pair!(up_hit, uc_hit, Val(3), ev_npp, tx_m, EMPTY_PARAMS)
        taylor_pair!(up_i, uc_i, Val(3), Evaluator(kernels_np_i), tx_m, EMPTY_PARAMS)
        @test up_hit ≈ up_i rtol = 1.0e-13 atol = 1.0e-14
        @test uc_hit ≈ uc_i rtol = 1.0e-13 atol = 1.0e-14
    end

    tp1_mut_p1 = TaylorVector{2, ComplexF64}(2)
    tp1_mut_p1[1] = (p0[1], p1[1])
    tp1_mut_p1[2] = (p0[2], p1[2] - 0.35 + 0.1im)
    tp1_mut_p0 = TaylorVector{2, ComplexF64}(2)
    tp1_mut_p0[1] = (p0[1] + 0.2, p1[1])
    tp1_mut_p0[2] = (p0[2], p1[2])
    for tp_m in (tp1_mut_p1, tp1_mut_p0)
        taylor!(u_hit, Val(2), ev_ap, tx2_z, tp1)
        taylor!(u_hit, Val(3), ev_ap, tx3_hit, tp_m)
        taylor!(u_i, Val(3), Evaluator(kernels_p_i), tx3_hit, tp_m)
        @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
    end

    # 4. NaN propagation through Val(2) -> Val(3) in COMPILED_ALL
    tx2_nan = TaylorVector{3, ComplexF64}(3)
    tx3_nan = TaylorVector{4, ComplexF64}(3)
    tx2_nan[1] = (ComplexF64(NaN, 0.0), x1[1], zero(ComplexF64))
    tx3_nan[1] = (ComplexF64(NaN, 0.0), x1[1], x2[1], x3[1])
    for i in 2:3
        tx2_nan[i] = (x0[i], x1[i], zero(ComplexF64))
        tx3_nan[i] = (x0[i], x1[i], x2[i], x3[i])
    end
    taylor!(u_hit, Val(2), ev_ap, tx2_nan, tp1)
    @test all(isnan, u_hit)
    taylor!(u_hit, Val(3), ev_ap, tx3_nan, tp1)
    @test all(isnan, u_hit)
    # Recover cleanly after NaN when finite inputs return
    taylor!(u_hit, Val(3), ev_ap, tx3_hit, tp1)
    taylor!(u_i, Val(3), Evaluator(kernels_p_i), tx3_hit, tp1)
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14

    # 5. Evaluator instances built from shared kernels do not clobber each other's state
    taylor!(u_hit, Val(2), ev1, tx2_z, tp1)
    taylor!(u_cold, Val(2), ev2, tx2_nan, tp1)
    @test all(isnan, u_cold)
    taylor!(u_hit, Val(3), ev1, tx3_hit, tp1)
    @test u_hit ≈ u_i rtol = 1.0e-13 atol = 1.0e-14
end

@testset "taylor_op_pow_int zero exponent and boundary dimension checks" begin
    tv0 = TaylorVector{4, ComplexF64}(1)
    tv0[1] = (zero(ComplexF64), 2.0 - 1.0im, -0.5 + 0.25im, 1.25 + 0.0im)
    p0 = taylor_op_pow_int(tv0[1], 0)
    @test p0[0] == one(ComplexF64)
    @test iszero(p0[1]) && iszero(p0[2]) && iszero(p0[3])

    tv_nan = TaylorVector{3, ComplexF64}(1)
    tv_nan[1] = (zero(ComplexF64), ComplexF64(NaN, 0.0), one(ComplexF64))
    p_nan = taylor_op_pow_int(tv_nan[1], 0)
    @test p_nan[0] == one(ComplexF64)
    @test isnan(p_nan[1])

    tv_nan0 = TaylorVector{3, ComplexF64}(1)
    tv_nan0[1] = (ComplexF64(NaN, 0.0), one(ComplexF64), one(ComplexF64))
    p_nan0 = taylor_op_pow_int(tv_nan0[1], 0)
    @test isnan(p_nan0[0]) && isnan(p_nan0[1]) && isnan(p_nan0[2])

    # Positive integer powers must stay finite and accurate on subnormal and small bases
    # where `a[0]^r` underflows or `inv(a[0])` overflows.
    tv_sub2 = TaylorVector{2, ComplexF64}(1)
    tv_sub2[1] = (1.0e-310 + 1.0e-311im, zero(ComplexF64))
    for r in (1, 2, 3, 4, 5, 7)
        p_sub = taylor_op_pow_int(tv_sub2[1], r)
        @test isfinite(p_sub[0]) && isfinite(p_sub[1])
        @test iszero(p_sub[1])
    end

    tv_sub4 = TaylorVector{4, ComplexF64}(1)
    tv_sub4[1] = (1.0e-310 + 1.0e-311im, one(ComplexF64), zero(ComplexF64), zero(ComplexF64))
    p4_sub = taylor_op_pow_int(tv_sub4[1], 4)
    @test iszero(p4_sub[0]) && iszero(p4_sub[1]) && iszero(p4_sub[2])
    @test p4_sub[3] == 4 * (1.0e-310 + 1.0e-311im)

    tv_tiny4 = TaylorVector{4, ComplexF64}(1)
    tv_tiny4[1] = (1.0e-80 + 0.0im, one(ComplexF64), zero(ComplexF64), zero(ComplexF64))
    p4_tiny = taylor_op_pow_int(tv_tiny4[1], 4)
    @test p4_tiny[1] ≈ 4.0e-240 rtol = 1.0e-15
    @test p4_tiny[2] ≈ 6.0e-160 rtol = 1.0e-15
    @test p4_tiny[3] ≈ 4.0e-80 rtol = 1.0e-15
    p5_tiny = taylor_op_pow_int(tv_tiny4[1], 5)
    @test p5_tiny[2] ≈ 1.0e-239 rtol = 1.0e-15
    @test p5_tiny[3] ≈ 1.0e-159 rtol = 1.0e-15

    # Large exponent boundary (`r <= 2_000_000` vs float fallback), higher order `N = 5`
    # squaring path, and `ComplexDF64` with `Int32` exponent.
    tv_unit4 = TaylorVector{4, ComplexF64}(1)
    tv_unit4[1] = (one(ComplexF64), 1.0e-9 + 0.0im, zero(ComplexF64), zero(ComplexF64))
    for r_big in (2_000_000, 2_000_001)
        p_big = taylor_op_pow_int(tv_unit4[1], r_big)
        rf = Float64(r_big)
        @test p_big[1] ≈ rf * 1.0e-9 rtol = 1.0e-14
        @test p_big[2] ≈ (rf * (rf - 1) / 2) * 1.0e-18 rtol = 1.0e-14
        @test p_big[3] ≈ (rf * (rf - 1) * (rf - 2) / 6) * 1.0e-27 rtol = 1.0e-14
    end

    tv_ord5 = TaylorVector{5, ComplexF64}(1)
    tv_ord5[1] = (1.0e-310 + 0.0im, one(ComplexF64), zero(ComplexF64), zero(ComplexF64), zero(ComplexF64))
    p4_ord5 = taylor_op_pow_int(tv_ord5[1], 4)
    @test iszero(p4_ord5[0]) && iszero(p4_ord5[1]) && iszero(p4_ord5[2])
    @test p4_ord5[3] == 4 * (1.0e-310 + 0.0im)
    @test p4_ord5[4] == one(ComplexF64)

    tv_df4 = TaylorVector{4, ComplexDF64}(1)
    tv_df4[1] = (ComplexDF64(DoubleF64(1.0e-80), zero(DoubleF64)), one(ComplexDF64), zero(ComplexDF64), zero(ComplexDF64))
    p4_df = taylor_op_pow_int(tv_df4[1], Int32(4))
    @test abs(ComplexF64(p4_df[3] - ComplexDF64(DoubleF64(4.0e-80), zero(DoubleF64)))) < 1.0e-110

    # Incremental `taylor!` across all modes on `x^4 + y^5 + p` with subnormal `x, y`
    @var sx sy sp
    spec_sub = SystemSpec(
        Expression[sx^4 - sy^4 + sp * sx + sy^5 + sp],
        Expression[sx, sy],
        Expression[sp],
    )
    tx1_sub = TaylorVector{2, ComplexF64}(2)
    tx2_sub = TaylorVector{3, ComplexF64}(2)
    tx3_sub = TaylorVector{4, ComplexF64}(2)
    tx1_sub[1] = (1.0e-310 + 1.0e-311im, zero(ComplexF64))
    tx1_sub[2] = (-2.0e-312 + 3.0e-313im, zero(ComplexF64))
    tx2_sub[1] = (1.0e-310 + 1.0e-311im, one(ComplexF64), zero(ComplexF64))
    tx2_sub[2] = (-2.0e-312 + 3.0e-313im, one(ComplexF64), zero(ComplexF64))
    tx3_sub[1] = (1.0e-310 + 1.0e-311im, one(ComplexF64), zero(ComplexF64), zero(ComplexF64))
    tx3_sub[2] = (-2.0e-312 + 3.0e-313im, one(ComplexF64), zero(ComplexF64), zero(ComplexF64))
    tp1_sub = TaylorVector{2, ComplexF64}(1)
    tp1_sub[1] = (0.5 + 0.1im, 0.25 - 0.5im)
    u_sub = FSVec{ComplexF64}(zeros(ComplexF64, 1))
    for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
        ev_sub = Evaluator(lower(spec_sub, mode))
        taylor!(u_sub, Val(1), ev_sub, tx1_sub, tp1_sub)
        @test isfinite(u_sub[1]) && u_sub[1] ≈ 0.25 - 0.5im
        taylor!(u_sub, Val(2), ev_sub, tx2_sub, tp1_sub)
        @test isfinite(u_sub[1]) && u_sub[1] ≈ 0.25 - 0.5im
        taylor!(u_sub, Val(3), ev_sub, tx3_sub, tp1_sub)
        @test isfinite(u_sub[1])
        @test u_sub[1] ≈ 4 * (1.0e-310 + 1.0e-311im) - 4 * (-2.0e-312 + 3.0e-313im)
    end

    @test_throws DimensionMismatch TaylorVector{3, ComplexF64}(
        FSMat{ComplexF64}(zeros(ComplexF64, 2, 4)),
    )

    @var x y a
    spec = SystemSpec(Expression[x * y + a, x^2 - a], Expression[x, y], Expression[a])
    for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED_ALL)
        kernels = lower(spec, mode)
        ev = Evaluator(kernels)
        u_ok = FSVec{ComplexF64}(zeros(ComplexF64, 2))
        u_short = FSVec{ComplexF64}(zeros(ComplexF64, 1))
        U_ok = FSMat{ComplexF64}(zeros(ComplexF64, 2, 2))
        U_short_r = FSMat{ComplexF64}(zeros(ComplexF64, 1, 2))
        U_short_c = FSMat{ComplexF64}(zeros(ComplexF64, 2, 1))
        x_ok = FSVec{ComplexF64}(ones(ComplexF64, 2))
        x_short = FSVec{ComplexF64}(ones(ComplexF64, 1))
        p_ok = FSVec{ComplexF64}(ones(ComplexF64, 1))
        p_short = EMPTY_PARAMS
        tx2_ok = TaylorVector{3, ComplexF64}(2)
        tx2_short = TaylorVector{3, ComplexF64}(1)
        tp2_ok = TaylorVector{3, ComplexF64}(1)
        tp2_short = TaylorVector{3, ComplexF64}(0)

        @test_throws DimensionMismatch evaluate!(u_short, ev, x_ok, p_ok)
        @test_throws DimensionMismatch evaluate!(u_ok, ev, x_short, p_ok)
        @test_throws DimensionMismatch evaluate!(u_ok, ev, x_ok, p_short)
        @test_throws DimensionMismatch evaluate_once!(u_short, kernels, x_ok, p_ok)
        @test_throws DimensionMismatch evaluate_and_jacobian!(u_short, U_ok, ev, x_ok, p_ok)
        @test_throws DimensionMismatch evaluate_and_jacobian!(u_ok, U_short_r, ev, x_ok, p_ok)
        @test_throws DimensionMismatch evaluate_and_jacobian!(u_ok, U_short_c, ev, x_ok, p_ok)
        @test_throws DimensionMismatch evaluate_and_jacobian_once!(
            u_ok, U_short_c, kernels, x_ok, p_ok,
        )
        @test_throws DimensionMismatch taylor!(u_short, Val(2), ev, tx2_ok, tp2_ok)
        @test_throws DimensionMismatch taylor!(u_ok, Val(2), ev, tx2_short, tp2_ok)
        @test_throws DimensionMismatch taylor!(u_ok, Val(2), ev, tx2_ok, tp2_short)
        @test_throws DimensionMismatch taylor_pair!(
            u_short, u_ok, Val(2), ev, tx2_ok, tp2_ok,
        )
    end

    @var b
    spec_add = SystemSpec(
        Expression[x^3 + 2a - 3b + 1, (x + y)^2 - a],
        Expression[x, y],
        Expression[a, b],
    )
    spec_np = SystemSpec(Expression[x^2 + y], Expression[x, y], Expression[])
    spec_xp = SystemSpec(Expression[x * a + y], Expression[x, y], Expression[a])
    spec_p2 = SystemSpec(Expression[x^2 + a^2], Expression[x, y], Expression[a])
    spec_inv_x = SystemSpec(Expression[inv(x) + 2a], Expression[x], Expression[a])
    for mode in (CompileMode.INTERPRETED, CompileMode.COMPILED_ALL)
        k_add = lower(spec_add, mode)
        @test constant_param_derivative(k_add)
        @test constant_param_derivative(Evaluator(k_add))
        @test constant_param_derivative(lower(spec_np, mode))
        @test !constant_param_derivative(lower(spec_xp, mode))
        @test !constant_param_derivative(lower(spec_p2, mode))
        @test !constant_param_derivative(lower(spec_inv_x, mode))
    end
end

@testset "ComplexDF64 evaluate_and_jacobian!, taylor!, and taylor_pair! across modes" begin
    @var x y p q
    # Cancellation in Float64 near x = 1, p = 1: (x - 1)^2 and (p - 1) vanish in Float64
    # when δ = 2^-60, but remain exact in double-double.
    exprs_p = Expression[
        (x - 1)^2 + (p - 1) * y^2 - q * x * y,
        x^3 - y^2 + p * x * y + atan(x - 1),
    ]
    spec_p = SystemSpec(exprs_p, Expression[x, y], Expression[p, q])
    exprs_np = Expression[(x - 1)^3 + y^2 - x * y, x^2 * y - 1]
    spec_np = SystemSpec(exprs_np, Expression[x, y], Expression[])

    δ = DoubleF64(2.0^-60)
    x1 = ComplexDF64(DoubleF64(1.0) + δ, zero(DoubleF64))
    y1 = ComplexDF64(DoubleF64(2.0), DoubleF64(0.5))
    p1 = ComplexDF64(DoubleF64(1.0) + δ, zero(DoubleF64))
    q1 = ComplexDF64(DoubleF64(-0.25), DoubleF64(0.125))
    xv = FSVec{ComplexDF64}(ComplexDF64[x1, y1])
    pv = FSVec{ComplexDF64}(ComplexDF64[p1, q1])
    pv64 = FSVec{ComplexF64}(ComplexF64[1.0, -0.25 + 0.125im])

    # Analytical values for exprs_p at (x1, y1, p1, q1)
    u1_exact = (x1 - 1)^2 + (p1 - 1) * y1^2 - q1 * x1 * y1
    u2_exact = x1^3 - y1^2 + p1 * x1 * y1 + atan(x1 - 1)
    J11_exact = 2 * (x1 - 1) - q1 * y1
    J12_exact = 2 * (p1 - 1) * y1 - q1 * x1
    J21_exact = 3 * x1^2 + p1 * y1 + inv(1 + (x1 - 1)^2)
    J22_exact = -2 * y1 + p1 * x1

    modes = (CompileMode.INTERPRETED, CompileMode.COMPILED, CompileMode.COMPILED_ALL)
    evs_p = [Evaluator(lower(spec_p, m)) for m in modes]
    evs_np = [Evaluator(lower(spec_np, m)) for m in modes]

    for ev in evs_p
        u = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        U = FSMat{ComplexDF64}(zeros(ComplexDF64, 2, 2))
        evaluate!(u, ev, xv, pv)
        @test abs(ComplexF64(u[1] - u1_exact)) < 1.0e-30
        @test abs(ComplexF64(u[2] - u2_exact)) < 1.0e-30

        evaluate_and_jacobian!(u, U, ev, xv, pv)
        @test abs(ComplexF64(u[1] - u1_exact)) < 1.0e-30
        @test abs(ComplexF64(u[2] - u2_exact)) < 1.0e-30
        @test abs(ComplexF64(U[1, 1] - J11_exact)) < 1.0e-30
        @test abs(ComplexF64(U[1, 2] - J12_exact)) < 1.0e-30
        @test abs(ComplexF64(U[2, 1] - J21_exact)) < 1.0e-30
        @test abs(ComplexF64(U[2, 2] - J22_exact)) < 1.0e-30

        # Float64 parameter vector overload also works
        evaluate_and_jacobian!(u, U, ev, xv, pv64)
        @test abs(ComplexF64(U[1, 2] - (-q1 * x1))) < 1.0e-30
    end

    # Exact agreement across modes for incremental Taylor & taylor_pair!
    # Use x(t) = x1 + v1*t + v2*t^2 + v3*t^3, p(t) = p1 + dp*t
    v1 = ComplexDF64[ComplexDF64(DoubleF64(0.3), DoubleF64(-0.1)), ComplexDF64(DoubleF64(-0.2), DoubleF64(0.4))]
    v2 = ComplexDF64[ComplexDF64(DoubleF64(-0.05), DoubleF64(0.02)), ComplexDF64(DoubleF64(0.07), DoubleF64(-0.03))]
    v3 = ComplexDF64[ComplexDF64(DoubleF64(0.01), DoubleF64(-0.02)), ComplexDF64(DoubleF64(-0.01), DoubleF64(0.04))]
    dp = ComplexDF64[ComplexDF64(DoubleF64(0.1), DoubleF64(0.05)), ComplexDF64(DoubleF64(-0.2), DoubleF64(0.1))]

    tx1 = TaylorVector{2, ComplexDF64}(2)
    tx2 = TaylorVector{3, ComplexDF64}(2)
    tx3 = TaylorVector{4, ComplexDF64}(2)
    for i in 1:2
        tx1[i] = (xv[i], v1[i])
        tx2[i] = (xv[i], v1[i], v2[i])
        tx3[i] = (xv[i], v1[i], v2[i], v3[i])
    end
    tp1 = TaylorVector{2, ComplexDF64}(2)
    tp2 = TaylorVector{3, ComplexDF64}(2)
    tp3 = TaylorVector{4, ComplexDF64}(2)
    for i in 1:2
        tp1[i] = (pv[i], dp[i])
        tp2[i] = (pv[i], dp[i], zero(ComplexDF64))
        tp3[i] = (pv[i], dp[i], zero(ComplexDF64), zero(ComplexDF64))
    end

    # Analytical 1st, 2nd, 3rd Taylor coefficients of (x(t) - 1)^3 for spec_np
    a0, a1, a2, a3 = x1 - 1, v1[1], v2[1], v3[1]
    y0, y1t, y2t, y3t = y1, v1[2], v2[2], v3[2]
    # f1(t) = (a0 + a1*t + a2*t^2 + a3*t^3)^3 + y(t)^2 - x(t)*y(t)
    c1_np = 3 * a0^2 * a1 + 2 * y0 * y1t - (x1 * y1t + v1[1] * y0)
    c2_np = 3 * (a0^2 * a2 + a0 * a1^2) + (2 * y0 * y2t + y1t^2) - (x1 * y2t + v1[1] * y1t + v2[1] * y0)
    c3_np = (3 * a0^2 * a3 + 6 * a0 * a1 * a2 + a1^3) +
        (2 * y0 * y3t + 2 * y1t * y2t) - (x1 * y3t + v1[1] * y2t + v2[1] * y1t + v3[1] * y0)

    # Parameterless system across all 3 modes (including COMPILED_ALL without params!)
    u_ref = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
    for (idx, ev) in enumerate(evs_np)
        u1 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        u2 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        u3 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        taylor!(u1, Val(1), ev, tx1, EMPTY_PARAMS)
        taylor!(u2, Val(2), ev, tx2, EMPTY_PARAMS)
        taylor!(u3, Val(3), ev, tx3, EMPTY_PARAMS)
        @test abs(ComplexF64(u1[1] - c1_np)) < 1.0e-30
        @test abs(ComplexF64(u2[1] - c2_np)) < 1.0e-30
        @test abs(ComplexF64(u3[1] - c3_np)) < 1.0e-30

        up = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        uc = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        taylor_pair!(up, uc, Val(3), ev, tx3, EMPTY_PARAMS)
        @test up == u2
        @test uc == u3
        if idx == 1
            copyto!(u_ref, u3)
        else
            @test u3 == u_ref
        end
    end

    # Parameterized system across all 3 modes (with TaylorVector{N, ComplexDF64} params)
    u_p_ref = [FSVec{ComplexDF64}(zeros(ComplexDF64, 2)) for _ in 1:3]
    for (idx, ev) in enumerate(evs_p)
        u1 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        u2 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        u3 = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        taylor!(u1, Val(1), ev, tx1, tp1)
        taylor!(u2, Val(2), ev, tx2, tp2)
        taylor!(u3, Val(3), ev, tx3, tp3)
        # Verify incremental reuse equals fresh evaluator
        fresh = Evaluator(lower(spec_p, modes[idx]))
        uf = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        taylor!(uf, Val(3), fresh, tx3, tp3)
        @test u3 == uf

        up = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        uc = FSVec{ComplexDF64}(zeros(ComplexDF64, 2))
        taylor_pair!(up, uc, Val(2), ev, tx2, tp2)
        @test up == u1
        @test uc == u2
        taylor_pair!(up, uc, Val(3), ev, tx3, tp3)
        @test up == u2
        @test uc == u3

        if idx == 1
            copyto!(u_p_ref[1], u1)
            copyto!(u_p_ref[2], u2)
            copyto!(u_p_ref[3], u3)
        else
            @test u1 == u_p_ref[1]
            @test u2 == u_p_ref[2]
            @test u3 == u_p_ref[3]
        end
    end
end
