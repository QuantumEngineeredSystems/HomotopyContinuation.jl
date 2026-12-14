@compile_workload begin
    let seed = UInt32(0x1234)
        monodromy_serial = () -> begin
            @var x a
            F = System([x^2 - a]; variables = [x], parameters = [a])
            solve(
                F, Monodromy([1.0 + 0.0im], [1.0 + 0.0im]; target_solutions_count = 2);
                executor = SerialExecutor(), seed, show_progress = false,
            )
        end
        precompile(monodromy_serial, ()) || @warn "cannot precompile $monodromy_serial"
    end
end
