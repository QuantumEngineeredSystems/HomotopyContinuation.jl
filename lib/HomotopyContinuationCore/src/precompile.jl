@compile_workload begin
    let seed = UInt32(0x1234)
        total_degree_default = () -> begin
            @var u v
            System([u^2 + v - 1, u * v - 0.5])
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, TotalDegree())
            solve(F, TotalDegree(); show_progress = false)
            solve(F, TotalDegree(); seed, show_progress = false)
            solve(F, TotalDegree(); executor = SerialExecutor(), seed, show_progress = false)
        end
        parameter_homotopy_solve = () -> begin
            @var u v a b
            F = System([u^2 - a, u * v - a + b]; variables = [u, v], parameters = [a, b])
            cont = Continuation(
                [[1.0 + 0.0im, 1.0 + 0.0im]],
                [1.0 + 0.0im, 0.0 + 0.0im] => [2.0 + 0.0im, 4.0 + 0.0im],
            )
            solve(F, cont)
            solve(F, cont; show_progress = false)
            solve(F, cont; seed, show_progress = false)
            solve(F, cont; executor = SerialExecutor(), seed, show_progress = false)
        end
        for route in (total_degree_default, parameter_homotopy_solve)
            precompile(route, ()) || @warn "cannot precompile $route"
        end
    end
end
