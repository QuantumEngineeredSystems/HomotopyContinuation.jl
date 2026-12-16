# Path tracking benchmarks
# Measures single path tracking time and Newton step cost.

using BenchmarkTools
using DynamicPolynomials: @polyvar
using FixedSizeArrays: FixedSizeArray
using HomotopyContinuation:
    HomotopyContinuation,
    System, StraightLineHomotopy,
    Tracker, EndgameTracker, TrackerOptions, TrackerCode, EndgameCode, track!
using HomotopyContinuationCore: MatrixWorkspace, WeightedNorm

const _HC_CORE_TRACK = get(
    Base.loaded_modules,
    Base.PkgId(Base.UUID("1bdbf0d9-067e-413a-8259-3dacbdd7a4d1"), "HomotopyContinuationCore"),
    HomotopyContinuation,
)

const FSVec{T} = FixedSizeArray{T, 1, Memory{T}}

function benchmark_tracking!(SUITE::BenchmarkGroup)
    SUITE["tracking"] = BenchmarkGroup()

    # ── Katsura-3: 4 equations, 4 variables ──────────────────────────────
    @polyvar x0 x1 x2 x3
    F_k3 = [
        x0 + 2x1 + 2x2 + 2x3 - 1,
        x0^2 + 2x1^2 + 2x2^2 + 2x3^2 - x0,
        2x0 * x1 + 2x1 * x2 + 2x2 * x3 - x1,
        x1^2 + 2x0 * x2 + 2x1 * x3 - x2,
    ]
    G_k3 = [x0 - 1, x1^2 - 1, x2^2 - 1, x3^2 - 1]
    sys_G = System(G_k3)
    sys_F = System(F_k3)

    H = StraightLineHomotopy(sys_G => sys_F; gamma = cis(1.0))
    heval = _HC_CORE_TRACK.HomotopyEvaluator(H)
    tracker = Tracker(heval)

    x₀ = ComplexF64[1.0, 1.0, 1.0, 1.0]

    # Warmup
    track!(tracker, x₀)

    SUITE["tracking"]["track_one_path_katsura3"] =
        @benchmarkable track!($tracker, $x₀)

    # ── Newton corrector micro-benchmark ─────────────────────────────────
    m, n = size(heval)
    NC = _HC_CORE_TRACK.NewtonCorrector(0.125, n, m)
    J = _HC_CORE_TRACK.Jacobian(MatrixWorkspace(m, n))
    norm = WeightedNorm(n)
    x_nc = FSVec{ComplexF64}(ComplexF64[1.01, 0.99, 1.01, 0.99])
    x̄_nc = FSVec{ComplexF64}(zeros(ComplexF64, n))
    _HC_CORE_TRACK.init!(norm, x_nc)
    _HC_CORE_TRACK.newton!(x̄_nc, NC, heval, x_nc, ComplexF64(0.5), J, norm, 1.0, 0.1, true)

    SUITE["tracking"]["newton_katsura3"] =
        @benchmarkable _HC_CORE_TRACK.newton!($x̄_nc, $NC, $heval, $x_nc, $(ComplexF64(0.5)), $J, $norm, 1.0, 0.1, true)

    # ── Predictor micro-benchmark ────────────────────────────────────────
    pred = _HC_CORE_TRACK.Predictor(m, n)
    x_pred = FSVec{ComplexF64}(ComplexF64[1.0, 1.0, 1.0, 1.0])
    _HC_CORE_TRACK.init!(norm, x_pred)
    _HC_CORE_TRACK.update!(pred, heval, x_pred, ComplexF64(1.0), J, norm)
    x̂_pred = FSVec{ComplexF64}(zeros(ComplexF64, n))
    _HC_CORE_TRACK.predict!(x̂_pred, pred, ComplexF64(-0.01))

    SUITE["tracking"]["predict_katsura3"] =
        @benchmarkable _HC_CORE_TRACK.predict!($x̂_pred, $pred, $(ComplexF64(-0.01)))

    # ── Single step! micro-benchmark ─────────────────────────────────────
    tracker_step = Tracker(heval)
    _HC_CORE_TRACK.init!(tracker_step, x₀)
    _HC_CORE_TRACK.step!(tracker_step)  # warmup

    SUITE["tracking"]["step_katsura3"] =
        @benchmarkable _HC_CORE_TRACK.step!($tracker_step) setup = (_HC_CORE_TRACK.init!($tracker_step, $x₀))

    # ── EndgameTracker: regular path (Katsura-3) ─────────────────────────
    eg_regular = EndgameTracker(H)
    track!(eg_regular, x₀)
    SUITE["tracking"]["endgame_regular_katsura3"] =
        @benchmarkable track!($eg_regular, $x₀)

    # ── EndgameTracker: singular root (Cauchy endgame + DoubleF64) ───────
    @polyvar y1 y2
    F_sing = System([(y1 - 1)^2 + (y2 - 1)^3, (y1 - 1) - (y2 - 1)^2]; variables = [y1, y2])
    G_sing = System([y1^3 - 2, y2^2 - 2]; variables = [y1, y2])
    H_sing = StraightLineHomotopy(G_sing => F_sing; gamma = cis(0.7))
    eg_sing = EndgameTracker(H_sing)
    x_sing = ComplexF64[cbrt(2.0), sqrt(2.0)]
    track!(eg_sing, x_sing)
    SUITE["tracking"]["endgame_singular"] =
        @benchmarkable track!($eg_sing, $x_sing)

    return SUITE
end
