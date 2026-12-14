@compile_workload begin
    let seed = UInt32(0x1234)
        polyhedral_serial = () -> begin
            @var u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, Polyhedral(); executor = SerialExecutor(), seed, show_progress = false)
        end
        precompile(polyhedral_serial, ()) || @warn "cannot precompile $polyhedral_serial"
    end
end
