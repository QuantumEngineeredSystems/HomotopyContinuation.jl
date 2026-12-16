using Test
using DynamicPolynomials: @polyvar
using StraightLinePrograms
using StraightLinePrograms: CompileMode, Interpreter, execute!, SystemSpec,
    instruction_sequences, lower, default_variables,
    AbstractTapeBackend, InPlaceInterpreter, execute_jacobian!,
    tape_length, tape, reset_tape!, check_tape_backend, op_sqr
import StraightLinePrograms: tape_set!, tape_apply!

struct RefBackend <: AbstractTapeBackend end
struct IncompleteBackend <: AbstractTapeBackend end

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
    ip_eval = InPlaceInterpreter(
        RefBackend(), seqs.evaluate, make_cells(tape_length(seqs.evaluate)),
        (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im)),
    )
    ip_jac = InPlaceInterpreter(
        RefBackend(), seqs.jacobian, make_cells(tape_length(seqs.jacobian)),
        (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im)),
    )

    @test length(ip_eval) == length(seqs.evaluate)
    @test length(tape(ip_eval)) == tape_length(seqs.evaluate)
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

    new_tape = make_cells(tape_length(seqs.evaluate))
    @test reset_tape!(ip_eval, new_tape, (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im))) === ip_eval
    @test tape(ip_eval) === new_tape
    execute!(u_ip, ip_eval, xv, pv)
    @test getindex.(u_ip) ≈ u_ref rtol = 1.0e-12

    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv)
    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv, ComplexF64[])
    @test_throws DimensionMismatch execute!(u_ip, ip_eval, xv[1:2], pv)
    @test_throws DimensionMismatch execute!(make_cells(1), ip_eval, xv, pv)
    @test_throws DimensionMismatch execute_jacobian!(make_cell_mat(1, 3), ip_jac, xv, pv)
    @test_throws DimensionMismatch execute_jacobian!(make_cell_mat(length(exprs), 2), ip_jac, xv, pv)
    @test_throws DimensionMismatch reset_tape!(ip_eval, make_cells(0), (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im)))

    pf_kernels = lower(SystemSpec([x^2 + 1], [x], Expression[]), CompileMode.INTERPRETED)
    pf_seqs = instruction_sequences(pf_kernels)
    pf_eval = InPlaceInterpreter(
        RefBackend(), pf_seqs.evaluate, make_cells(tape_length(pf_seqs.evaluate)),
        (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im)),
    )
    pf_jac = InPlaceInterpreter(
        RefBackend(), pf_seqs.jacobian, make_cells(tape_length(pf_seqs.jacobian)),
        (Ref(0.0 + 0.0im), Ref(0.0 + 0.0im)),
    )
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
