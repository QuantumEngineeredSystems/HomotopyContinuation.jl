@compile_workload begin
    let seed = UInt32(0x1234)
        default_solve = () -> begin
            @polyvar u v
            solve(System([u^2 + v - 1, u * v - 0.5]))
        end
        total_degree_serial = () -> begin
            @polyvar u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, TotalDegree(); executor = SerialExecutor(), seed, show_progress = false)
        end
        polyhedral_serial = () -> begin
            @polyvar u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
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
        for route in (
                default_solve, total_degree_serial, polyhedral_serial,
                parameter_homotopy_solve,
            )
            precompile(route, ()) || @warn "cannot precompile $route"
        end
    end
end
