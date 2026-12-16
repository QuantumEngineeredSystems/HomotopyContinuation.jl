module SagbiWorkloads

# One workload per public feature of SagbiHomotopy, written through the
# exported and `@public` API only.

using HomotopyContinuationCore
using Random: MersenneTwister
using SagbiHomotopy
using SagbiHomotopy: grassmannian_sagbi, monomial_map_degree, weight

const SEED = UInt32(0x1234)

const WORKLOADS = (
    :detect_weight,
    :solve_unmixed,
    :solve_semimixed,
    :solve_base_locus,
    :solve_grassmannian,
    :solve_vary_linear,
    :solve_shared_threaded,
    :horizontal_structure,
)

workloads() = WORKLOADS

function run(::Val{:detect_weight})
    @var x y z
    B = [[x, y, x^2 + y^2, Expression(1)], [y, z, x^2 + y^2, x^3 + z^3]]
    det = detect_sagbi_weight(B; variables = [x, y, z])
    w = weight(det)
    return det, is_sagbi_basis(B, w; variables = [x, y, z]), monomial_map_degree(B, w; variables = [x, y, z])
end

function run(::Val{:solve_unmixed})
    @var x y z
    B = [x^2 + 1, y^2 + 1, x * y + z^2, Expression(1)]
    rng = MersenneTwister(SEED)
    A = rand(rng, -50:50, 3, 4)
    S = SagbiSystem(A, B; variables = [x, y, z])
    return solve(
        S, Sagbi(; check_degree = true);
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:solve_semimixed})
    @var x y z
    B = [[x, y, x^2 + y^2, Expression(1)], [y, z, x^2 + y^2, x^3 + z^3]]
    rng = MersenneTwister(SEED)
    As = [rand(rng, -50:50, 2, 4), rand(rng, -50:50, 1, 4)]
    S = SagbiSystem(As, B; variables = [x, y, z])
    return solve(
        S, Sagbi();
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:solve_base_locus})
    @var x y
    B = [x * (x^2 + y^2 - 2 * x), x * (5 - 4 * y), y * (x^2 + y^2 - 2 * x), y * (5 - 4 * y)]
    rng = MersenneTwister(SEED)
    A = randn(rng, ComplexF64, 2, 4)
    S = SagbiSystem(A, B; variables = [x, y])
    return solve(
        S, Sagbi(; weight = [-2, -1], check_degree = true, include_base_locus = true);
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:solve_grassmannian})
    vars, B, w = grassmannian_sagbi(2, 5)
    rng = MersenneTwister(SEED)
    A = randn(rng, ComplexF64, 6, 10)
    S = SagbiSystem(A, B; variables = vars)
    return solve(
        S, Sagbi(; weight = w);
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:solve_vary_linear})
    vars, B, w = grassmannian_sagbi(2, 4)
    rng = MersenneTwister(SEED)
    A = randn(rng, ComplexF64, 4, 6)
    S = SagbiSystem(A, B; variables = vars)
    return solve(
        S, Sagbi(; weight = w, vary_linear_part = true);
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:solve_shared_threaded})
    vars, B, w = grassmannian_sagbi(2, 6)
    rng = MersenneTwister(SEED)
    A = randn(rng, ComplexF64, 8, 15)
    S = SagbiSystem(A, B; variables = vars)
    return solve(
        S, Sagbi(; weight = w, vary_linear_part = true);
        executor = ThreadedExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:horizontal_structure})
    @var x y
    F = System([3 * (x^2 + y^2) + 2 * x - 1, 5 * (x^2 + y^2) - 4 * y + 2]; variables = [x, y])
    S = detect_horizontal_structure(F)
    return S, expressions(S)
end

end
