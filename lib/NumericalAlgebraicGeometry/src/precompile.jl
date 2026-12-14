@compile_workload begin
    let seed = UInt32(0x1234)
        witness_route = () -> begin
            x = variable(:x)
            y = variable(:y)
            z = variable(:z)
            F = System([x^2 + y^2 + z^2 - 1]; variables = [x, y, z])
            W = solve(F, Witness(; dim = 2); executor = SerialExecutor(), seed, show_progress = false)
            solve(F, Witness(; dim = 2); seed, show_progress = false)
            solve(F, Witness(; solver = Monodromy(), dim = 2); executor = SerialExecutor(), seed, show_progress = false)
            move_slice(W, rand_subspace(3; codim = 2, seed); executor = SerialExecutor(), seed, show_progress = false)
            membership(W, ComplexF64[0.6, 0.8, 0.0]; executor = SerialExecutor(), seed, show_progress = false)
            trace_test(W; seed)
        end
        regeneration_and_nid_route = () -> begin
            x = variable(:x)
            y = variable(:y)
            z = variable(:z)
            F = System([(x^2 + y^2 + z^2 - 1) * (x - 0.5), (x^2 + y^2 + z^2 - 1) * (y - 0.5)]; variables = [x, y, z])
            solve(F, Regeneration(); executor = SerialExecutor(), seed, show_progress = false)
            solve(F, Regeneration(); seed)
            N = solve(F, IrreducibleDecomposition(); executor = SerialExecutor(), seed)
            solve(F, IrreducibleDecomposition(); executor = SerialExecutor(), seed, show_progress = false)
            solve(F, IrreducibleDecomposition(); seed)
            show(IOBuffer(), N)
        end
        deflation_route = () -> begin
            x = variable(:x)
            y = variable(:y)
            F = System([(x^2 + y^2 - 1)^2]; variables = [x, y])
            L = AffineSubspace([1.0 0.3], [0.2])
            deflate(F, [0.0, 1.0]; dim = 1, seed)
            deflate(F, L, [0.0, 1.0]; executor = SerialExecutor(), seed, show_progress = false)
        end
        intersection_route = () -> begin
            x = variable(:x)
            y = variable(:y)
            z = variable(:z)
            vars = [x, y, z]
            W = solve(System([x^2 + y^2 + z^2 - 1]; variables = vars), Witness(; dim = 2); executor = SerialExecutor(), seed, show_progress = false)
            W1 = solve(System([x - 0.5, y - 0.5]; variables = vars), Witness(; dim = 1); executor = SerialExecutor(), seed, show_progress = false)
            W2 = solve(System([x - 0.5, z - 0.5]; variables = vars), Witness(; dim = 1); executor = SerialExecutor(), seed, show_progress = false)
            intersect(W, System([x + y + z - 1]; variables = vars); executor = SerialExecutor(), seed, show_progress = false)
            intersect(W1, W2; executor = SerialExecutor(), seed, show_progress = false)
        end
        for route in (witness_route, regeneration_and_nid_route, deflation_route, intersection_route)
            precompile(route, ()) || @warn "cannot precompile $route"
        end
    end
end
