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
end
