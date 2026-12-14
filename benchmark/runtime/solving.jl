# End-to-end solver benchmarks
# Covers TotalDegree, Polyhedral (MixedSubdivisions + ToricHomotopy),
# ParameterSweep, and Monodromy (loops + Voronoi deduplication).

using BenchmarkTools
using DynamicPolynomials: @polyvar
using HomotopyContinuation:
    System, solve, solutions,
    TotalDegree, Polyhedral, ParameterSweep, Monodromy,
    SerialExecutor
using Random: MersenneTwister, randn

function benchmark_solving!(SUITE::BenchmarkGroup)
    SUITE["solving"] = BenchmarkGroup()
    exec = SerialExecutor()
    seed = UInt32(0x1234)

    # ── TotalDegree: Katsura-4 (5 vars, 16 paths) ────────────────────────
    @polyvar x[1:5]
    F_k4 = System(
        [
            x[1] + 2x[2] + 2x[3] + 2x[4] + 2x[5] - 1,
            x[1]^2 + 2x[2]^2 + 2x[3]^2 + 2x[4]^2 + 2x[5]^2 - x[1],
            2x[1] * x[2] + 2x[2] * x[3] + 2x[3] * x[4] + 2x[4] * x[5] - x[2],
            x[2]^2 + 2x[1] * x[3] + 2x[2] * x[4] + 2x[3] * x[5] - x[3],
            2x[2] * x[3] + 2x[1] * x[4] + 2x[2] * x[5] - x[4],
        ];
        variables = x,
    )
    solve(F_k4, TotalDegree(); executor = exec, seed = seed, show_progress = false)
    SUITE["solving"]["total_degree_katsura4"] =
        @benchmarkable solve($F_k4, TotalDegree(); executor = $exec, seed = $seed, show_progress = false)

    # ── Polyhedral: Cyclic-5 (5 vars, mixed volume 70) ───────────────────
    @polyvar c[1:5]
    F_c5 = System(
        [
            [sum(prod(c[mod1(j + k, 5)] for k in 0:(d - 1)) for j in 1:5) for d in 1:4]
            [prod(c) - 1]
        ];
        variables = c,
    )
    solve(F_c5, Polyhedral(); executor = exec, seed = seed, show_progress = false)
    SUITE["solving"]["polyhedral_cyclic5"] =
        @benchmarkable solve($F_c5, Polyhedral(); executor = $exec, seed = $seed, show_progress = false)

    # ── ParameterSweep: batch continuation across 10 targets ─────────────
    @polyvar u v p[1:2]
    F_param = System(
        [u^2 + v^2 - p[1], u * v - p[2]];
        variables = [u, v],
        parameters = p,
    )
    rng = MersenneTwister(17)
    p₀ = ComplexF64[2.0 + 0.1im, 0.5 - 0.1im]
    starts = solutions(
        solve(
            System([u^2 + v^2 - p₀[1], u * v - p₀[2]]; variables = [u, v]),
            TotalDegree();
            executor = exec,
            seed = seed,
            show_progress = false,
        ),
    )
    targets = [randn(rng, ComplexF64, 2) for _ in 1:10]
    sweep = ParameterSweep(starts, p₀ => targets)
    solve(F_param, sweep; executor = exec, seed = seed, show_progress = false)
    SUITE["solving"]["parameter_sweep"] =
        @benchmarkable solve($F_param, $sweep; executor = $exec, seed = $seed, show_progress = false)

    # ── Monodromy: 3-var degree-8 system (loops + Voronoi dedup) ─────────
    @polyvar y[1:3] q[1:3]
    F_mono = System(
        [
            y[1]^2 + y[2]^2 + y[3]^2 - q[1],
            y[1] * y[2] + y[2] * y[3] - q[2],
            y[1] * y[3] + y[2]^2 - q[3],
        ];
        variables = y,
        parameters = q,
    )
    mono = Monodromy(; target_solutions_count = 8)
    solve(F_mono, mono; executor = exec, seed = seed, show_progress = false)
    SUITE["solving"]["monodromy"] =
        @benchmarkable solve($F_mono, $mono; executor = $exec, seed = $seed, show_progress = false)

    return SUITE
end
