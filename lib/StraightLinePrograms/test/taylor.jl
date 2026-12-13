using Test
using Random: MersenneTwister
using StraightLinePrograms: @var, Expression, TaylorVector, CompileMode
using StraightLinePrograms: SystemSpec, Evaluator, lower, EMPTY_PARAMS
using StraightLinePrograms: evaluate!, evaluate_and_jacobian!, taylor!, taylor_pair!
using StraightLinePrograms: FSVec, FSMat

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
