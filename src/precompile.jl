@compile_workload begin
    let seed = UInt32(0x1234)
        @polyvar x y
        System([(x - y)^2 - 1, x + y]; variables = [x, y])
        F_warm = System([(x + y - 1) * (x - 0.5), (x - y)^2 - 0.25]; variables = [x, y])
        solve(F_warm, TotalDegree(); executor = SerialExecutor(), seed, show_progress = false)

        default_solve = () -> begin
            @polyvar u v
            solve(System([u^2 + v - 1, u * v - 0.5]))
        end
        total_degree_serial = () -> begin
            @polyvar u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, TotalDegree(); executor = SerialExecutor(), seed, show_progress = false)
        end
        polyhedral_routes = () -> begin
            @polyvar u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, Polyhedral(); seed, show_progress = false)
            solve(F, Polyhedral(); executor = SerialExecutor(), seed, show_progress = false)
        end
        parameter_homotopy_solve = () -> begin
            @polyvar u v a b
            F = System([u^2 - a, u * v - a + b]; variables = [u, v], parameters = [a, b])
            H = ParameterHomotopy(F, [1.0, 0.0] => [2.0, 4.0])
            solve(H, Continuation([[1.0, 1.0]]); executor = SerialExecutor(), show_progress = false)
            solve(
                F, Continuation([[1.0 + 0.0im]], [1.0, 0.0] => [2.0, 4.0]);
                executor = SerialExecutor(), seed = 1, show_progress = false,
            )
        end
        monodromy_routes = () -> begin
            @polyvar z[1:2] p[1:2]
            F = System(
                [z[1]^2 + z[2]^2 - p[1], z[1] + z[2] - p[2]]; variables = z, parameters = p,
            )
            solve(F, Monodromy(; target_solutions_count = 2); seed, show_progress = false)
            solve(
                F, Monodromy(; target_solutions_count = 2);
                executor = SerialExecutor(), seed = 7, show_progress = false,
            )
        end
        for route in (
                default_solve, total_degree_serial, polyhedral_routes,
                parameter_homotopy_solve, monodromy_routes,
            )
            precompile(route, ()) || @warn "cannot precompile $route"
        end
    end
end
