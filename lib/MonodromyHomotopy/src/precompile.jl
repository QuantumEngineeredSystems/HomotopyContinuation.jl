@compile_workload begin
    let seed = UInt32(0x1234)
        monodromy_default = () -> begin
            @var x a
            F = System([x^2 - a]; variables = [x], parameters = [a])
            alg_vec = Monodromy([[1.0 + 0.0im]], [1.0 + 0.0im])
            alg = Monodromy([1.0 + 0.0im], [1.0 + 0.0im]; target_solutions_count = 2)
            solve(F, alg_vec)
            solve(F, alg_vec; show_progress = false)
            solve(F, alg; seed, show_progress = false)
            solve(F, alg; executor = SerialExecutor(), seed, show_progress = false)
        end
        precompile(monodromy_default, ()) || @warn "cannot precompile $monodromy_default"
    end
end
