# Parameter and homotopy continuation

const CONTINUATION = (
    :parameter_interpreted_serial,
    :parameter_compiled_all_threaded,
    :system_to_system_homotopy,
    :parameter_homotopy_solve,
    :parameter_sweep,
    :subspace_continuation_intrinsic,
    :subspace_continuation_extrinsic,
    :subspace_sweep_intrinsic,
    :subspace_sweep_extrinsic,
    :projective_subspace_continuation,
    :subspace_tracker_track,
    :straight_line_homotopy_track,
    :find_start_pair,
    :path_info,
    :tracker_track,
    :tracker_extended_precision,
    :endgame_tracker_track,
    :newton_standard,
    :newton_extended_underdetermined,
)

function run(::Val{:parameter_interpreted_serial})
    @polyvar x p
    F = System([x^2 - p]; variables = [x], parameters = [p])
    return solve(
        F, Continuation([[1.0 + 0.0im]], [1.0 + 0.0im] => [9.0 + 0.0im]); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
    )
end

function run(::Val{:parameter_compiled_all_threaded})
    @polyvar x p
    F = System(
        [x^2 - p]; variables = [x], parameters = [p], compile = CompileMode.COMPILED_ALL,
    )
    return solve(
        F, Continuation([[1.0 + 0.0im]], [1.0 + 0.0im] => [9.0 + 0.0im]); executor = ThreadedExecutor(; ntasks = 1), seed = UInt32(1), show_progress = false,
    )
end

function run(::Val{:system_to_system_homotopy})
    @polyvar x y
    G = System([x^2 - 1, y^2 - 1]; variables = [x, y])
    F = System([x^2 + y - 1, x * y - 0.5]; variables = [x, y])
    starts = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]
    return solve(F, Continuation(starts, G); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function parameter_homotopy()
    @polyvar x y a b
    F = System([x^2 - a, x * y - a + b]; variables = [x, y], parameters = [a, b])
    return ParameterHomotopy(F, [1.0, 0.0] => [2.0, 4.0])
end

run(::Val{:parameter_homotopy_solve}) = solve(
    parameter_homotopy(), Continuation([[1.0, 1.0]]); executor = SerialExecutor(), show_progress = false,
)

function run(::Val{:parameter_sweep})
    @polyvar x y a b c
    F = System(
        [x^2 + y^2 - 1, a * x + b * y + c];
        variables = [x, y], parameters = [a, b, c],
    )
    rng = MersenneTwister(17)
    p₀ = randn(rng, ComplexF64, 3)
    starts = [[1.0 + 0.0im, 0.0 + 0.0im], [-1.0 + 0.0im, 0.0 + 0.0im]]
    targets = [randn(rng, 3) for _ in 1:3]
    return solve(
        F, ParameterSweep(starts, p₀ => targets); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function conic_line_starts()
    F, L₀ = conic_and_line()
    starts = solutions(solve(slice(F, L₀), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false))
    return F, starts, L₀
end

function subspace_continuation(coords::SubspaceCoords.T)
    F, starts, L₀ = conic_line_starts()
    L₁ = rand_subspace(2; codim = 1, seed = 22)
    return solve(
        F, Continuation(starts, L₀ => L₁; coords = coords); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

run(::Val{:subspace_continuation_intrinsic}) =
    subspace_continuation(SubspaceCoords.INTRINSIC)
run(::Val{:subspace_continuation_extrinsic}) =
    subspace_continuation(SubspaceCoords.EXTRINSIC)

function subspace_sweep(coords::SubspaceCoords.T)
    F, starts, L₀ = conic_line_starts()
    targets = [rand_subspace(2; codim = 1, seed = 23 + k) for k in 1:3]
    return solve(
        F, ParameterSweep(starts, L₀ => targets; coords = coords); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

run(::Val{:subspace_sweep_intrinsic}) = subspace_sweep(SubspaceCoords.INTRINSIC)
run(::Val{:subspace_sweep_extrinsic}) = subspace_sweep(SubspaceCoords.EXTRINSIC)

function run(::Val{:projective_subspace_continuation})
    @polyvar w[1:3]
    F = System([w[1]^2 + w[2]^2 - w[3]^2]; variables = w)
    V = rand_subspace(3; dim = 2, linear = true, seed = 14)
    W = rand_subspace(3; dim = 2, linear = true, seed = 15)
    starts = solutions(solve(slice(F, V), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false))
    return solve(
        F, Continuation(starts, V => W); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:subspace_tracker_track})
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    L₁ = AffineSubspace([1.0 -1.0], [0.0])
    L₂ = AffineSubspace([1.0 1.0], [1.0])
    s = sqrt(2.5)
    return track(HomotopyContinuation.SubspaceTracker(F, L₁ => L₂), [s, s])
end

function run(::Val{:straight_line_homotopy_track})
    @var x y
    G = System([x^2 - 1, y^2 - 1]; variables = [x, y])
    F = System([x^2 + y^2 - 5, x * y - 2]; variables = [x, y])
    H = HomotopyContinuation.StraightLineHomotopy(G => F)
    return track(EndgameTracker(H), [1.0, 1.0])
end

function run(::Val{:find_start_pair})
    @var x y q1 q2
    family = System(
        [x^2 + y^2 - q1, x + y - q2]; variables = [x, y], parameters = [q1, q2],
    )
    rng = MersenneTwister(0x5cc2)
    inner = System(randn(rng, ComplexF64, 2, 2) * [x, y] + randn(rng, ComplexF64, 2); variables = [x, y])
    return HomotopyContinuation.find_start_pair(family ∘ inner; seed = 0x5cc2)
end

run(::Val{:path_info}) = path_info(parameter_homotopy(), [1.0, 1.0], 1.0 => 0.0)

function run(::Val{:tracker_track})
    H = parameter_homotopy()
    set_parameters!(H, [1.0, 0.0] => [2.0, 4.0])
    return track(Tracker(H), [1.0, 1.0], 1.0 => 0.5)
end

function run(::Val{:tracker_extended_precision})
    @var x y p q
    F = System(
        [x + y - 1, x + y - 1 + p * ((1 + q) * y - 1)];
        variables = [x, y], parameters = [p, q],
    )
    H = ParameterHomotopy(F, [2.0^-60, 1.0] => [1.0, 0.0])
    return track(Tracker(H), [0.5, 0.5])
end

run(::Val{:endgame_tracker_track}) = track(EndgameTracker(parameter_homotopy()), [1.0, 1.0])

function run(::Val{:newton_standard})
    @polyvar x y
    F = System([x^2 + y^2 - 1, x - y]; variables = [x, y])
    root = inv(sqrt(2.0))
    return newton(F, [root + 0.05, root - 0.05])
end

function run(::Val{:newton_extended_underdetermined})
    @polyvar x y
    F = System([x^2 + y^2 - 1]; variables = [x, y])
    return newton(F, [1.1, 0.2]; extended_precision = true)
end
