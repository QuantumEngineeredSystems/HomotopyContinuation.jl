@compile_workload begin
    let seed = UInt32(0x1234)
        # Warm MixedSubdivisions' `[zeros(Int32, n) I]` foreign-on-foreign cat/promote path.
        hcat(zeros(Int32, 2), LA.I)
        polyhedral_default = () -> begin
            @var u v
            F = System([u^2 + v - 1, u * v - 0.5]; variables = [u, v])
            solve(F, Polyhedral())
            solve(F, Polyhedral(); show_progress = false)
            solve(F, Polyhedral(); seed, show_progress = false)
            solve(F, Polyhedral(); executor = SerialExecutor(), seed, show_progress = false)
        end
        precompile(polyhedral_default, ()) || @warn "cannot precompile $polyhedral_default"
    end
end
