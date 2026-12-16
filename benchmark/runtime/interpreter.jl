# Interpreter pipeline benchmarks
# Measures tape execution, Jacobian, Taylor, and build time.

using BenchmarkTools
using DynamicPolynomials: @polyvar
using HomotopyContinuation: System, TaylorVector

const _HC_CORE_INTERP = Base.loaded_modules[
    Base.PkgId(Base.UUID("1bdbf0d9-067e-413a-8259-3dacbdd7a4d1"), "HomotopyContinuationCore"),
]
const _SLP_INTERP = Base.loaded_modules[
    Base.PkgId(Base.UUID("5231aeee-04f4-4fcd-bc42-195721b33047"), "StraightLinePrograms"),
]

function benchmark_interpreter!(SUITE::BenchmarkGroup)
    SUITE["interpreter"] = BenchmarkGroup()

    # --- Systems ---
    @polyvar x0 x1 x2 x3
    F_katsura = [
        x0 + 2x1 + 2x2 + 2x3 - 1,
        x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - x0,
        2x0 * x1 + 2x1 * x2 + 2x2 * x3 - x1,
        x1^2 + 2x0 * x2 + 2x1 * x3 - x2,
    ]

    @polyvar c1 c2 c3 c4 c5 c6 c7
    cv = [c1, c2, c3, c4, c5, c6, c7]
    F_cyclic7 = [
        [sum(prod(cv[mod1(j + k, 7)] for k in 0:(d - 1)) for j in 1:7) for d in 1:6]
        [prod(cv) - 1]
    ]

    # --- Eval ---
    sys_katsura = System(F_katsura)
    I_katsura = _SLP_INTERP.Interpreter(Vector{ComplexF64}, _HC_CORE_INTERP.instruction_sequences(sys_katsura).evaluate)
    u_katsura = zeros(ComplexF64, 4)
    x_katsura = ComplexF64.(randn(4))
    SUITE["interpreter"]["eval_katsura3"] = @benchmarkable _SLP_INTERP.execute!($u_katsura, $I_katsura, $x_katsura)

    sys_cyc7 = System(F_cyclic7)
    I_cyc7 = _SLP_INTERP.Interpreter(Vector{ComplexF64}, _HC_CORE_INTERP.instruction_sequences(sys_cyc7).evaluate)
    u_cyc7 = zeros(ComplexF64, 7)
    x_cyc7 = ComplexF64.(randn(7))
    SUITE["interpreter"]["eval_cyclic7"] = @benchmarkable _SLP_INTERP.execute!($u_cyc7, $I_cyc7, $x_cyc7)

    # --- Jacobian ---
    I_jac = _SLP_INTERP.Interpreter(Vector{ComplexF64}, _HC_CORE_INTERP.instruction_sequences(sys_katsura).jacobian)
    U_katsura = zeros(ComplexF64, 4, 4)
    SUITE["interpreter"]["jac_katsura3"] = @benchmarkable _SLP_INTERP.execute!($u_katsura, $U_katsura, $I_jac, $x_katsura)

    I_jac7 = _SLP_INTERP.Interpreter(Vector{ComplexF64}, _HC_CORE_INTERP.instruction_sequences(sys_cyc7).jacobian)
    U_cyc7 = zeros(ComplexF64, 7, 7)
    SUITE["interpreter"]["jac_cyclic7"] = @benchmarkable _SLP_INTERP.execute!($u_cyc7, $U_cyc7, $I_jac7, $x_cyc7)

    # --- Taylor ---
    I_taylor = _SLP_INTERP.Interpreter(
        Vector{_SLP_INTERP.TruncatedTaylorSeries{4, ComplexF64}},
        _SLP_INTERP.unaliased_taylor_sequence(_HC_CORE_INTERP.instruction_sequences(sys_katsura).evaluate),
    )
    tx = TaylorVector{4, ComplexF64}(4)
    for i in 1:4
        tx[i] = ntuple(k -> randn(ComplexF64), Val(4))
    end
    u_taylor = _SLP_INTERP.FSVec{ComplexF64}(zeros(ComplexF64, 4))
    SUITE["interpreter"]["taylor_katsura3"] =
        @benchmarkable _SLP_INTERP.execute_taylor!($u_taylor, Val(3), $I_taylor, -1, false, $tx, $(_SLP_INTERP.EMPTY_PARAMS))

    return SUITE
end
