module Workloads

# One workload per public feature, written through the exported and `public`
# API only, with one file per category. Each workload builds its own problem, so
# a cold run measures the whole first execution: problem construction plus the
# first solve.

using HomotopyContinuation
using HomotopyContinuation: init, solve!, restrict, select_paths,
    coord_change, geodesic, translate, geodesic_distance, intrinsic, extrinsic, ambient_dim,
    set_parameters!, UniquePoints, add_point!,
    write_solutions, write_parameters, read_solutions, read_parameters,
    accepted_steps, rejected_steps, winding_number,
    dense_poly, coeffs_as_dense_poly, rand_poly,
    CompileMode, SubspaceCoords, path_info, expand, monomials, coefficients,
    base_point, orbit, is_failed, npaths, start_solution, path_number,
    Projective, Affine, fix_parameters
const HomotopyContinuationCore = Base.loaded_modules[
    Base.PkgId(Base.UUID("1bdbf0d9-067e-413a-8259-3dacbdd7a4d1"), "HomotopyContinuationCore"),
]
const MonodromyHomotopy = Base.loaded_modules[
    Base.PkgId(Base.UUID("64b1f89b-9cf3-42f8-aaf4-c4a38d604982"), "MonodromyHomotopy"),
]
using LinearAlgebra: cond
using Random: MersenneTwister, Random, randn

const SEED = UInt32(0x1234)

function square_system(mode)
    @polyvar x y
    return System(
        [x^2 + y - 1, x * y - 0.5];
        variables = [x, y],
        compile = mode,
    )
end

function solve_total_degree(mode, executor; progress = false)
    return solve(
        square_system(mode),
        TotalDegree(); executor = executor, seed = SEED, show_progress = progress,
    )
end

function solve_polyhedral(mode, executor)
    return solve(
        square_system(mode),
        Polyhedral(); executor = executor, seed = SEED, show_progress = false,
    )
end

function conic_and_line()
    @polyvar x y
    F = System([x^2 + y^2 - 5]; variables = [x, y])
    return F, rand_subspace(2; codim = 1, seed = 5)
end

include("solve.jl")
include("continuation.jl")
include("geometry.jl")
include("monodromy.jl")
include("results.jl")
include("evaluation.jl")

const CATEGORIES = (
    solve = SOLVE,
    continuation = CONTINUATION,
    geometry = GEOMETRY,
    monodromy = MONODROMY,
    results = RESULTS,
    evaluation = EVALUATION,
)

workloads() = Tuple(Iterators.flatten(values(CATEGORIES)))

run(name::Symbol) = run(Val(name))

end
