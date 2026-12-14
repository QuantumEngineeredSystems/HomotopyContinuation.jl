# StraightLinePrograms expressions and direct System / Homotopy evaluation

const EVALUATION = (
    :expression_algebra,
    :polynomial_coefficients,
    :system_evaluate,
    :system_evaluator,
    :homotopy_evaluate,
    :symbolic_homotopy_solve,
    :transcendental_evaluate,
)

function run(::Val{:expression_algebra})
    @var x y a
    f = (x + a * y)^3 + sin(x) / (1 + y^2)
    g = differentiate(f, [x, y])
    return expand(subs(g, a => 2)), horner(expand((x + y)^4)), num_den(f), to_number(subs(a, a => 1))
end

function run(::Val{:polynomial_coefficients})
    @var x y
    f, c = dense_poly([x, y], 3; coeff_name = :c)
    M, coeffs = exponents_coefficients(subs(f, c => 1:length(c)), [x, y])
    g = poly_from_exponents_coefficients(M, coeffs, [x, y])
    return (
        to_dict(g, [x, y]), monomials([x, y], 2), coefficients(g, [x, y]),
        coeffs_as_dense_poly(g, [x, y], 3), rand_poly([x, y], 2; seed = 1),
    )
end

function run(::Val{:system_evaluate})
    F = square_system(CompileMode.INTERPRETED)
    x = ComplexF64[0.3, 0.7]
    return evaluate(F, x), jacobian(F, x)
end

function run(::Val{:system_evaluator})
    E = HomotopyContinuation.system_evaluator(square_system(CompileMode.INTERPRETED))
    FSVec, FSMat = HomotopyContinuation.FSVec, HomotopyContinuation.FSMat
    p = HomotopyContinuation.EMPTY_PARAMS
    u, U = FSVec{ComplexF64}(zeros(ComplexF64, 2)), FSMat{ComplexF64}(zeros(ComplexF64, 2, 2))
    x = FSVec{ComplexF64}(ComplexF64[0.3, 0.7])
    tx = HomotopyContinuation.TaylorVector{4, ComplexF64}(2)
    tx2 = HomotopyContinuation.TaylorVector{3, ComplexF64}(2)
    HomotopyContinuation.evaluate!(u, E, x, p)
    HomotopyContinuation.evaluate_and_jacobian!(u, U, E, x, p)
    HomotopyContinuation.taylor!(u, Val(3), E, tx, p)
    HomotopyContinuation.taylor_prefix!(tx2, tx)
    HomotopyContinuation.taylor!(u, Val(2), E, tx2, p)
    return u, U
end

function run(::Val{:homotopy_evaluate})
    @var x y t a
    H = Homotopy([x^2 - a * (1 + 3t), y - x * (1 + t)], t; variables = [x, y], parameters = [a])
    x0, p = ComplexF64[2.0, 4.0], ComplexF64[1.0]
    return evaluate(H, x0, 0.5, p), jacobian(H, x0, 0.5, p)
end

function run(::Val{:symbolic_homotopy_solve})
    @var x y t
    H = Homotopy([x^2 - (1 + 3t), y - x * (1 + t)], t; variables = [x, y])
    starts = [ComplexF64[2.0, 4.0], ComplexF64[-2.0, -4.0]]
    return solve(H, Continuation(starts); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

# A transcendental tape in `ComplexF64` and in the double-double of the extended
# precision corrector.
function run(::Val{:transcendental_evaluate})
    @var x y
    F = System([sin(x) * exp(y) - log(1 + x^2), cos(x * y) + tanh(y) - x]; variables = [x, y])
    E = HomotopyContinuation.system_evaluator(F)
    FSVec = HomotopyContinuation.FSVec
    p = HomotopyContinuation.EMPTY_PARAMS
    T = HomotopyContinuation.ComplexDF64
    u = FSVec{T}(zeros(T, 2))
    HomotopyContinuation.evaluate!(u, E, FSVec{T}(T[0.3, 0.7]), p)
    return evaluate(F, ComplexF64[0.3, 0.7]), jacobian(F, ComplexF64[0.3, 0.7]), u
end
