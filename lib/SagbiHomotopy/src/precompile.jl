@compile_workload begin
    let seed = UInt32(0x1234)
        sagbi_solve_route = () -> begin
            @var x y
            B = [Expression(1), x, y, x * y + x^2]
            A = ComplexF64[1.0 2.0 -1.0 1.0; -1.0 1.0 3.0 -2.0]
            S = SagbiSystem(A, B; variables = [x, y])
            detect_sagbi_weight(B; variables = [x, y])
            r = solve(S, Sagbi(; weight = [1, 2]); executor = SerialExecutor(), seed, show_progress = false)
            solutions(r)
        end
        precompile(sagbi_solve_route, ()) || @warn "cannot precompile $sagbi_solve_route"
    end
end
