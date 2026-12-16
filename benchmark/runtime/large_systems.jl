# Large-system scaling benchmarks covering double-double SoA LU, larger SLP
# evaluation and path tracking, flat-slab Voronoi deduplication (random and
# adversarial sorted insertion), target-parallel parameter sweeps, structured
# multi-homogeneous starts, polyhedral homotopy, and monodromy loops.

using BenchmarkTools
using DynamicPolynomials: @polyvar
using FixedSizeArrays: FixedSizeArray
using HomotopyContinuation:
    HomotopyContinuation,
    System, StraightLineHomotopy, Tracker, UniquePoints,
    TotalDegree, Polyhedral, ParameterSweep, Monodromy,
    SerialExecutor,
    solve, solutions, track!, add_point!, evaluate_and_jacobian!
using LinearAlgebra: LinearAlgebra
using Random: MersenneTwister, randn

const _LS_DD = Base.loaded_modules[
    Base.PkgId(Base.UUID("ba749412-85c9-4890-8f46-83602627d9ef"), "DoubleDoubles"),
]
const _LS_CORE = Base.loaded_modules[
    Base.PkgId(Base.UUID("1bdbf0d9-067e-413a-8259-3dacbdd7a4d1"), "HomotopyContinuationCore"),
]

function katsura_system(m::Int)
    n = m + 1
    @polyvar x[1:n]
    eqs = [x[1] + sum(2 * x[i] for i in 2:n) - 1]
    for k in 0:(m - 1)
        acc = -x[k + 1]
        for i in (-m):m
            j = k - i
            -m <= j <= m || continue
            acc += x[abs(i) + 1] * x[abs(j) + 1]
        end
        push!(eqs, acc)
    end
    return System(eqs; variables = x), x
end

function cyclic_system(n::Int)
    @polyvar c[1:n]
    eqs = [
        [sum(prod(c[mod1(j + k, n)] for k in 0:(d - 1)) for j in 1:n) for d in 1:(n - 1)]
        [prod(c) - 1]
    ]
    return System(eqs; variables = c)
end

function benchmark_large_systems!(SUITE::BenchmarkGroup)
    SUITE["large_systems"] = BenchmarkGroup()
    rng = MersenneTwister(0x4c41_5247)
    exec = SerialExecutor()
    seed = UInt32(0x4242)

    # Double-double 32x32 SoA LU factorization and solve
    let n = 32
        ComplexDF64 = Complex{_LS_DD.DoubleF64}
        A = Matrix{ComplexDF64}(randn(rng, ComplexF64, n, n) + 8.0 * LinearAlgebra.I)
        b = Vector{ComplexDF64}(randn(rng, ComplexF64, n))
        ext = _LS_CORE.ExtendedLinearWorkspace(n)
        copyto!(ext.A, A)
        copyto!(ext.residual, b)
        _LS_CORE.extended_factorize!(ext)
        _LS_CORE.extended_ldiv!(ext)
        SUITE["large_systems"]["dd_lu_32"] = @benchmarkable begin
            copyto!($ext.A, $A)
            copyto!($ext.residual, $b)
            _LS_CORE.extended_factorize!($ext)
            _LS_CORE.extended_ldiv!($ext)
        end
    end

    # Katsura-12 (n = 13): SLP evaluate + Jacobian and single-path tracking
    let (F_k12, x_k12) = katsura_system(12)
        ev = _LS_CORE.system_evaluator(F_k12)
        n = 13
        x_eval = FixedSizeArray{ComplexF64, 1, Memory{ComplexF64}}(randn(rng, ComplexF64, n))
        u_eval = FixedSizeArray{ComplexF64, 1, Memory{ComplexF64}}(undef, n)
        J_eval = FixedSizeArray{ComplexF64, 2, Memory{ComplexF64}}(undef, n, n)
        p_empty = FixedSizeArray{ComplexF64, 1, Memory{ComplexF64}}(undef, 0)
        evaluate_and_jacobian!(u_eval, J_eval, ev, x_eval, p_empty)
        SUITE["large_systems"]["katsura12_eval_jac"] =
            @benchmarkable evaluate_and_jacobian!($u_eval, $J_eval, $ev, $x_eval, $p_empty)

        G_k12 = System([x_k12[1] - 1; [x_k12[i]^2 - 1 for i in 2:n]]; variables = x_k12)
        H_k12 = StraightLineHomotopy(G_k12 => F_k12; gamma = cis(0.7))
        tr = Tracker(H_k12)
        x0 = ones(ComplexF64, n)
        track!(tr, x0)
        SUITE["large_systems"]["katsura12_track_path"] =
            @benchmarkable track!($tr, $x0)
    end

    # Flat-slab VoronoiTree / UniquePoints: 10,000 random and 10,000 sorted inserts in C^8
    let d = 8, m = 10_000
        pts_rand = [randn(rng, ComplexF64, d) for _ in 1:m]
        pts_sorted = [
            ComplexF64[
                Float64(i) * 1.0e-3 + im * Float64(i % 17) * 1.0e-4 for _ in 1:d
            ] for i in 1:m
        ]
        SUITE["large_systems"]["voronoi_10k_random"] = @benchmarkable begin
            up = UniquePoints($d)
            for (i, p) in enumerate($pts_rand)
                add_point!(up, p, i)
            end
            length(up)
        end
        SUITE["large_systems"]["voronoi_10k_sorted"] = @benchmarkable begin
            up = UniquePoints($d)
            for (i, p) in enumerate($pts_sorted)
                add_point!(up, p, i)
            end
            length(up)
        end
    end

    # ParameterSweep across 100 targets (4-var system)
    let
        @polyvar u[1:4] p[1:4]
        F_sw = System(
            [
                u[1]^2 + u[2] - p[1],
                u[2]^2 + u[3] - p[2],
                u[3]^2 + u[4] - p[3],
                u[4]^2 + u[1] - p[4],
            ];
            variables = u,
            parameters = p,
        )
        p0 = ComplexF64[1.5 + 0.2im, 1.3 - 0.1im, 1.7 + 0.3im, 1.1 - 0.2im]
        starts = solutions(
            solve(
                System(
                    [
                        u[1]^2 + u[2] - p0[1],
                        u[2]^2 + u[3] - p0[2],
                        u[3]^2 + u[4] - p0[3],
                        u[4]^2 + u[1] - p0[4],
                    ];
                    variables = u,
                ),
                TotalDegree();
                executor = exec, seed = seed, show_progress = false,
            ),
        )
        targets = [p0 .+ 0.3 .* randn(rng, ComplexF64, 4) for _ in 1:100]
        sw = ParameterSweep(starts, p0 => targets)
        solve(F_sw, sw; executor = exec, seed = seed, show_progress = false)
        SUITE["large_systems"]["parameter_sweep_100"] =
            @benchmarkable solve($F_sw, $sw; executor = $exec, seed = $seed, show_progress = false)
    end

    # Structured MultiHomogeneous start system across 4 variable groups
    let
        @polyvar a1 a2 b1 b2 c1 c2 d1 d2
        groups = [[a1, a2], [b1, b2], [c1, c2], [d1, d2]]
        F_mh = System(
            [
                a1 * b1 + 2 * a2 * b2 - 1,
                b1 * c1 - b2 * c2 + 1,
                c1 * d1 + 3 * c2 * d2 - 2,
                d1 * a1 - 2 * d2 * a2 + 1,
                a1 * c1 + a2 * c2 - 1,
                b1 * d1 + 2 * b2 * d2 - 1,
                a1 + 2 * a2 + b1 - c2 - 1,
                b2 + c1 - d1 + 2 * d2 - 1,
            ];
            variable_groups = groups,
        )
        solve(F_mh, TotalDegree(); executor = exec, seed = seed, show_progress = false)
        SUITE["large_systems"]["multi_homogeneous_4groups"] =
            @benchmarkable solve($F_mh, TotalDegree(); executor = $exec, seed = $seed, show_progress = false)
    end

    # Polyhedral on Cyclic-6 (n = 6, mixed volume 156)
    let F_c6 = cyclic_system(6)
        solve(F_c6, Polyhedral(); executor = exec, seed = seed, show_progress = false)
        SUITE["large_systems"]["polyhedral_cyclic6"] =
            @benchmarkable solve($F_c6, Polyhedral(); executor = $exec, seed = $seed, show_progress = false)
    end

    # Monodromy on 5-variable degree-32 parametric system
    let
        @polyvar y[1:5] q[1:5]
        F_m5 = System(
            [
                y[1]^2 + 0.3 * y[2] - q[1],
                y[2]^2 + 0.3 * y[3] - q[2],
                y[3]^2 + 0.3 * y[4] - q[3],
                y[4]^2 + 0.3 * y[5] - q[4],
                y[5]^2 + 0.3 * y[1] - q[5],
            ];
            variables = y,
            parameters = q,
        )
        mono = Monodromy(; target_solutions_count = 32)
        solve(F_m5, mono; executor = exec, seed = seed, show_progress = false)
        SUITE["large_systems"]["monodromy_32"] =
            @benchmarkable solve($F_m5, $mono; executor = $exec, seed = $seed, show_progress = false)
    end

    return SUITE
end
