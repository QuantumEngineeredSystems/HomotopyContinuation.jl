# Slices and subspaces

const GEOMETRY = (
    :slice_solve,
    :slice_solve_projective,
    :result_iterator_lazy,
    :subspace_geometry,
)

function run(::Val{:slice_solve})
    F, L = conic_and_line()
    return solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:slice_solve_projective})
    @polyvar x y z
    F = System([x^2 + y^2 - z^2]; variables = [x, y, z])
    Random.seed!(6)
    L = rand_subspace(3; codim = 1, linear = true)
    return solve(slice(F, L), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:result_iterator_lazy})
    F, L = conic_and_line()
    ri = result_iterator(slice(F, L), TotalDegree(); seed = SEED)
    return first(ri), Result(restrict(ri, select_paths(is_real, ri)))
end

function run(::Val{:subspace_geometry})
    Random.seed!(15)
    A = rand_subspace(4; dim = 2)
    B = rand_subspace(4; dim = 2)
    u = randn(ComplexF64, dim(A))
    x = coord_change(A, SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC, u)
    path = geodesic(A, B)
    return (
        coord_change(A, SubspaceCoords.EXTRINSIC, SubspaceCoords.INTRINSIC, x), translate(A, ones(ComplexF64, codim(A))), path(0.5),
        geodesic_distance(A, B), intrinsic(A), extrinsic(B), codim(A), ambient_dim(B),
    )
end
