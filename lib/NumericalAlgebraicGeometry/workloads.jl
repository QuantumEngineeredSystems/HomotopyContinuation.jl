module GeometryWorkloads

# One workload per public feature of NumericalAlgebraicGeometry, written through
# the exported and `public` API only. Each workload builds and solves its own
# problem first.

using DynamicPolynomials: @polyvar
using HomotopyContinuationCore
using MonodromyHomotopy
using MonodromyHomotopy: incomplete_tol, trace_residual, trace_tol
using NumericalAlgebraicGeometry
using NumericalAlgebraicGeometry: EquationSorting, deflations, inconclusive_points,
    read_witness_data, unresolved_witness_sets

const SEED = UInt32(0x1234)

const WORKLOADS = (
    :witness_set_build,
    :read_witness_data,
    :move_slice,
    :witness_monodromy,
    :membership,
    :trace_test,
    :regeneration,
    :regeneration_unsorted,
    :intersection,
    :diagonal_intersection,
    :deflation,
    :decomposition,
)

workloads() = WORKLOADS

function sphere_witness_set()
    @polyvar x y z
    F = System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z])
    return solve(F, Witness(; dim = 2); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

run(::Val{:witness_set_build}) = sphere_witness_set()

function run(::Val{:read_witness_data})
    @polyvar x y
    F = System([x^2 + y^2 - 1]; variables = [x, y])
    data = """
    3
    1
    1
    2
    52
    1.0 0.0
    0.6 0.0
    0.8 0.0
    52
    1.0 0.0
    0.6 0.0
    0.8 0.0
    1.0
    0
    1.0
    0.0
    10
    1
    0
    0
    52
    2.0 0.0
    -1.2 0.0
    -1.6 0.0
    52
    2.0 0.0
    -1.2 0.0
    -1.6 0.0
    1.0
    0
    1.0
    0.0
    10
    1
    0
    0
    -1

    2
    1 0

    3
    1 0
    0 0
    0 0

    0 0
    1 3
    0 0
    40000000000000000000000000000000/10000000000000000000000000000000 0
    -30000000000000000000000000000000/10000000000000000000000000000000 0

    3
    1 0
    0 0
    0 0
    """
    return mktemp() do path, io
        write(io, data)
        close(io)
        W = read_witness_data(path, F)
        W_sel = read_witness_data(path, F; dim = 1, component = 0, singularity = Singularity.ANY)
        return W, W_sel
    end
end

run(::Val{:move_slice}) = move_slice(
    sphere_witness_set(), rand_subspace(3; codim = 2, seed = SEED); executor = SerialExecutor(), seed = SEED,
    show_progress = false,
)

function run(::Val{:membership})
    W = sphere_witness_set()
    return membership(
        W, ComplexF64[0.6, 0.8, 0.0]; executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:trace_test})
    @polyvar z[1:3]
    Q = System([z[1]^4 + 2z[2]^4 + 3z[3]^4 + z[1] * z[2] - 1]; variables = z)
    W = solve(Q, Witness(; dim = 2); executor = SerialExecutor(), seed = UInt32(5), show_progress = false)
    return trace_residual(trace_test(W; seed = UInt32(1)))
end

function sphere_and_plane()
    @polyvar x y z
    return System([(x^2 + y^2 + z^2 - 1) * (x - 0.5), (x^2 + y^2 + z^2 - 1) * (y - 0.5)]; variables = [x, y, z])
end

run(::Val{:regeneration}) = map(
    W -> (inconclusive_points(W), statistics(W), return_code(W)),
    solve(sphere_and_plane(), Regeneration(); executor = SerialExecutor(), seed = SEED, show_progress = false),
)
run(::Val{:regeneration_unsorted}) = solve(
    sphere_and_plane(),
    Regeneration(; equation_sorting = EquationSorting.UNSORTED); executor = SerialExecutor(), seed = SEED, show_progress = false,
)

function run(::Val{:intersection})
    @polyvar x y z
    vars = [x, y, z]
    W = solve(
        System([x^2 + y^2 + z^2 - 1]; variables = vars),
        Witness(; dim = 2); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
    W_line1 = solve(
        System([x - 0.5, y - 0.5]; variables = vars),
        Witness(; dim = 1); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
    W_line2 = solve(
        System([x - 0.5, z - 0.5]; variables = vars),
        Witness(; dim = 1); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
    return (
        intersect(W, System([x + y + z - 1]; variables = vars); executor = SerialExecutor(), seed = SEED, show_progress = false),
        intersect(W_line1, W_line2; executor = SerialExecutor(), seed = SEED, show_progress = false),
    )
end

function run(::Val{:decomposition})
    N = solve(
        sphere_and_plane(), IrreducibleDecomposition(); executor = SerialExecutor(), seed = SEED,
    )
    return N, return_code(N), statistics(N), trace_tol(N), incomplete_tol(N),
        irreducible_components(N), unresolved_witness_sets(N), inconclusive_points(N),
        witness_set(N, first(decomposed_dims(N))), sprint(show, N)
end

function run(::Val{:diagonal_intersection})
    @polyvar x y z w
    vars = [x, y, z, w]
    W1 = solve(System([x - 1, y - 2]; variables = vars), Witness(; dim = 2); executor = SerialExecutor(), seed = SEED, show_progress = false)
    W2 = solve(System([z - 3, w - 4]; variables = vars), Witness(; dim = 2); executor = SerialExecutor(), seed = SEED + UInt32(1), show_progress = false)
    return intersect(W1, W2; executor = SerialExecutor(), seed = SEED + UInt32(2), show_progress = false)
end

function run(::Val{:deflation})
    @polyvar x y
    F = System([(x^2 + y^2 - 1)^2]; variables = [x, y])
    L = AffineSubspace([1.0 0.3], [0.2])
    y0 = (0.12 + sqrt(0.12^2 + 4 * 1.09 * 0.96)) / (2 * 1.09)
    x0 = 0.2 - 0.3 * y0
    d = deflate(F, [x0, y0]; dim = 1, seed = SEED)
    W = deflate(F, L, [x0, y0]; executor = SerialExecutor(), seed = SEED, show_progress = false)
    return d, is_success(d), statistics(d), deflations(d), W, degree(W)
end

function run(::Val{:witness_monodromy})
    @polyvar z[1:3]
    F = System([z[1]^2 + 2z[2]^2 + 3z[3]^2 + z[1] * z[2] - 1]; variables = z)
    return solve(
        F, Witness(; solver = Monodromy(), dim = 2); executor = SerialExecutor(), seed = UInt32(99),
        show_progress = false,
    )
end

end
