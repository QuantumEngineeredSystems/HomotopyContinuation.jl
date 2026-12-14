# Core types benchmarks
# Measures FunctionWrapper evaluation overhead on medium systems, system build
# scaling, and homotopy evaluation / parameter retargeting.

using BenchmarkTools
using DynamicPolynomials: @polyvar
using FixedSizeArrays: FixedSizeArray
using HomotopyContinuation:
    HomotopyContinuation, System, evaluate!, evaluate_and_jacobian!, taylor!,
    StraightLineHomotopy, ParameterHomotopy, set_parameters!

const _HC_CORE_CORE = get(
    Base.loaded_modules,
    Base.PkgId(Base.UUID("1bdbf0d9-067e-413a-8259-3dacbdd7a4d1"), "HomotopyContinuationCore"),
    HomotopyContinuation,
)

const FSVec{T} = FixedSizeArray{T, 1, Memory{T}}
const FSMat{T} = FixedSizeArray{T, 2, Memory{T}}

function benchmark_core!(SUITE::BenchmarkGroup)
    SUITE["core"] = BenchmarkGroup()

    # ── Cyclic-7 (7 eqs, 7 vars): FunctionWrapper + build scaling ──────
    @polyvar c1 c2 c3 c4 c5 c6 c7
    cv = [c1, c2, c3, c4, c5, c6, c7]
    F_c7 = [
        [sum(prod(cv[mod1(j + k, 7)] for k in 0:(d - 1)) for j in 1:7) for d in 1:6]
        [prod(cv) - 1]
    ]

    sys_c7 = System(F_c7)
    seval_c7 = _HC_CORE_CORE.system_evaluator(sys_c7)
    xv_c7 = FSVec{ComplexF64}(randn(ComplexF64, 7))
    p_c7 = FSVec{ComplexF64}(ComplexF64[])
    u_c7 = FSVec{ComplexF64}(zeros(ComplexF64, 7))
    U_c7 = FSMat{ComplexF64}(zeros(ComplexF64, 7, 7))

    SUITE["core"]["eval_fw_cyclic7"] =
        @benchmarkable evaluate!($u_c7, $seval_c7, $xv_c7, $p_c7)
    SUITE["core"]["jac_fw_cyclic7"] =
        @benchmarkable evaluate_and_jacobian!($u_c7, $U_c7, $seval_c7, $xv_c7, $p_c7)
    SUITE["core"]["build_cyclic7"] =
        @benchmarkable System($F_c7)

    # ── StraightLineHomotopy (katsura-3): end-to-end homotopy cost ─────
    @polyvar x0 x1 x2 x3
    F_k3 = [
        x0 + 2x1 + 2x2 + 2x3 - 1,
        x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - x0,
        2x0 * x1 + 2x1 * x2 + 2x2 * x3 - x1,
        x1^2 + 2x0 * x2 + 2x1 * x3 - x2,
    ]
    G_k3 = [x0 - 1, x1^2 - 1, x2^2 - 1, x3^2 - 1]
    sys_G_k3 = System(G_k3)
    sys_F_k3 = System(F_k3)

    H = StraightLineHomotopy(sys_G_k3 => sys_F_k3; gamma = cis(1.0))
    heval = _HC_CORE_CORE.HomotopyEvaluator(H)
    u_hom = FSVec{ComplexF64}(zeros(ComplexF64, 4))
    U_hom = FSMat{ComplexF64}(zeros(ComplexF64, 4, 4))
    x_hom = FSVec{ComplexF64}(randn(ComplexF64, 4))
    t = ComplexF64(0.5)

    SUITE["core"]["homotopy_eval_katsura3"] =
        @benchmarkable evaluate!($u_hom, $heval, $x_hom, $t)
    SUITE["core"]["homotopy_jac_katsura3"] =
        @benchmarkable evaluate_and_jacobian!($u_hom, $U_hom, $heval, $x_hom, $t)
    SUITE["core"]["homotopy_taylor1_katsura3"] =
        @benchmarkable taylor!($u_hom, Val(1), $heval, $x_hom, $t)

    # ── ParameterHomotopy retarget + eval ────────────────────────────────
    @polyvar p0 p1 p2 p3
    F_param = System(
        [
            x0 + 2x1 + 2x2 + 2x3 - p0,
            x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - p1 * x0,
            2x0 * x1 + 2x1 * x2 + 2x2 * x3 - p2 * x1,
            x1^2 + 2x0 * x2 + 2x1 * x3 - p3 * x2,
        ];
        variables = [x0, x1, x2, x3],
        parameters = [p0, p1, p2, p3],
    )
    p_start = ComplexF64[1.0, 1.0, 1.0, 1.0]
    p_target = ComplexF64[1.1, 0.9, 1.05, 0.95]
    H_param = ParameterHomotopy(F_param, p_start => p_target)
    heval_param = _HC_CORE_CORE.HomotopyEvaluator(H_param)

    SUITE["core"]["param_homotopy_eval_katsura3"] = @benchmarkable begin
        set_parameters!($H_param, $p_start => $p_target)
        evaluate!($u_hom, $heval_param, $x_hom, $t)
    end

    return SUITE
end
