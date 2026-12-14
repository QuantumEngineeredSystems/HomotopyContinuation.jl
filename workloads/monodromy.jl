# Monodromy

const MONODROMY = (
    :monodromy_serial,
    :monodromy_threaded,
    :monodromy_group_action,
    :monodromy_subspace_trace,
    :monodromy_continuation,
    :parameter_trace_test,
    :pencil_points,
)

function monodromy_system()
    @polyvar y[1:2] p[1:2]
    return System(
        [y[1]^2 + y[2]^2 - p[1], y[1] + y[2] - p[2]]; variables = y, parameters = p,
    )
end

run(::Val{:monodromy_serial}) = solve(
    monodromy_system(), Monodromy(; target_solutions_count = 2);
    executor = SerialExecutor(), seed = 7, show_progress = false,
)
run(::Val{:monodromy_threaded}) = solve(
    monodromy_system(), Monodromy(; target_solutions_count = 2);
    executor = ThreadedExecutor(), seed = 7, show_progress = false,
)

function run(::Val{:monodromy_group_action})
    @polyvar x p
    F = System([x^2 - p]; variables = [x], parameters = [p])
    return solve(
        F, Monodromy([[2.0 + 0.0im]], [4.0 + 0.0im]; group_actions = solution -> [-solution[1]]); executor = SerialExecutor(), seed = UInt32(11), show_progress = false,
    )
end

function run(::Val{:monodromy_subspace_trace})
    @polyvar z[1:3]
    F = System([z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1]; variables = z)
    x = HomotopyContinuation.find_start_pair(F; seed = UInt32(99)).x
    L = rand_subspace(3; codim = 2, through = x, seed = 99)
    return solve(
        F, Monodromy([x], L); executor = SerialExecutor(), seed = UInt32(99),
        show_progress = false,
    )
end

function run(::Val{:monodromy_continuation})
    F = monodromy_system()
    R = solve(
        F, Monodromy(; target_solutions_count = 2);
        executor = SerialExecutor(), seed = 7, show_progress = false,
    )
    return solve(
        system(R), Continuation(solutions(R), base_point(R) => ComplexF64[2.0, 1.0]); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:parameter_trace_test})
    F = monodromy_system()
    R = solve(
        F, Monodromy(; target_solutions_count = 2);
        executor = SerialExecutor(), seed = 21, show_progress = false,
    )
    return trace_test(R; executor = SerialExecutor(), seed = UInt32(21), show_progress = false)
end

function run(::Val{:pencil_points})
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    L = AffineSubspace(ComplexF64[1 1], ComplexF64[1])
    P = [ComplexF64[2, -1], ComplexF64[-1, 2]]
    return HomotopyContinuation.pencil_points(
        F, L, P, HomotopyContinuation.AffineChart(), ComplexF64[1], [0.0, 1.0, -1.0], Random.MersenneTwister(5),
        HomotopyContinuation.RunSettings(; executor = SerialExecutor(), seed = UInt32(5), show_progress = false),
    )
end
