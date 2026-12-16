# Results and utilities

const RESULTS = (
    :recluster,
    :unique_points_group_action,
    :solution_files,
    :result_queries,
)

function run(::Val{:recluster})
    @polyvar x y
    F = System([x^2 - y^2, x * y - 1]; variables = [x, y])
    r = solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
    return recluster(r; group_actions = s -> [-s[1], -s[2]])
end

function run(::Val{:unique_points_group_action})
    rng = MersenneTwister(43)
    base = [randn(rng, ComplexF64, 3) for _ in 1:100]
    cloud = vcat(
        base,
        [-point for point in base],
        [point .+ 1.0e-13 .* randn(rng, ComplexF64, 3) for point in base],
    )
    points = UniquePoints(3; group_actions = solution -> -solution)
    for (i, point) in enumerate(cloud)
        add_point!(points, point, i; atol = 1.0e-8)
    end
    return points, clusters(cloud; group_actions = solution -> -solution),
        orbit(first(cloud); group_actions = solution -> -solution)
end

function run(::Val{:solution_files})
    r = solve_total_degree(CompileMode.INTERPRETED, SerialExecutor())
    return mktempdir() do dir
        solutions_path = joinpath(dir, "solutions")
        parameters_path = joinpath(dir, "parameters")
        write_solutions(solutions_path, solutions(r))
        write_parameters(parameters_path, ComplexF64[1.0, 2.0])
        return read_solutions(solutions_path), read_parameters(parameters_path)
    end
end

function run(::Val{:result_queries})
    r = solve_total_degree(CompileMode.INTERPRETED, SerialExecutor())
    p = first(path_results(r))
    return (
        statistics(r), nsolutions(r), nsolutions(r; only_real = true), real_solutions(r), results(r; singularity = Singularity.NONSINGULAR),
        results(r; singularity = Singularity.SINGULAR),
        filter(is_at_infinity, path_results(r)), filter(is_failed, path_results(r)),
        npaths(r), nsolutions(r; singularity = Singularity.ANY),
        solution(p), accuracy(p), residual(p), accepted_steps(p) + rejected_steps(p),
        winding_number(p),
        cond(p), start_solution(p), path_number(p), multiplicity(p),
    )
end
