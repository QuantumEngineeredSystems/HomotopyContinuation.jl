@compile_workload begin
    let
        polyvar_lowering = () -> begin
            @polyvar u v a b
            System([u^2 + v - 1, u * v - 0.5])
            System([u^2 - a, u * v - a + b]; variables = [u, v], parameters = [a, b])
        end
        precompile(polyvar_lowering, ()) || @warn "cannot precompile $polyvar_lowering"
    end
end
