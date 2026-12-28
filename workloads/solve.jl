# Total degree and polyhedral start systems

const SOLVE = (
    :total_degree_interpreted_serial,
    :total_degree_compiled_serial,
    :total_degree_compiled_all_serial,
    :total_degree_interpreted_threaded,
    :polyhedral_interpreted_serial,
    :polyhedral_compiled_serial,
    :polyhedral_compiled_all_serial,
    :polyhedral_interpreted_threaded,
    :expression_frontend,
    :overdetermined_total_degree,
    :overdetermined_polyhedral,
    :mixed_volume,
    :multi_homogeneous,
    :mixed_projective_affine,
    :singular_endgame,
    :progress_enabled,
    :progress_meter,
    :default_solve,
    :large_symbolic_interpreted_build,
    :large_symbolic_compiled_all_build,
    :composition_solve,
    :fixed_parameters_solve,
    :product_start_streaming,
)

run(::Val{:total_degree_interpreted_serial}) =
    solve_total_degree(CompileMode.INTERPRETED, SerialExecutor())
run(::Val{:total_degree_compiled_serial}) =
    solve_total_degree(CompileMode.COMPILED, SerialExecutor())
run(::Val{:total_degree_compiled_all_serial}) =
    solve_total_degree(CompileMode.COMPILED_ALL, SerialExecutor())
run(::Val{:total_degree_interpreted_threaded}) =
    solve_total_degree(CompileMode.INTERPRETED, ThreadedExecutor(; ntasks = 1))

run(::Val{:polyhedral_interpreted_serial}) =
    solve_polyhedral(CompileMode.INTERPRETED, SerialExecutor())
run(::Val{:polyhedral_compiled_serial}) =
    solve_polyhedral(CompileMode.COMPILED, SerialExecutor())
run(::Val{:polyhedral_compiled_all_serial}) =
    solve_polyhedral(CompileMode.COMPILED_ALL, SerialExecutor())
run(::Val{:polyhedral_interpreted_threaded}) =
    solve_polyhedral(CompileMode.INTERPRETED, ThreadedExecutor(; ntasks = 1))

function run(::Val{:expression_frontend})
    @var x y
    F = System([x^2 + y - 1, x * y - 0.5]; variables = [x, y])
    return solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function overdetermined_system()
    @polyvar x y
    return System([x^2 - 1, y^2 - 1, x * y - 1]; variables = [x, y])
end

run(::Val{:overdetermined_total_degree}) = solve(
    overdetermined_system(), TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x42), show_progress = false,
)
run(::Val{:overdetermined_polyhedral}) = solve(
    overdetermined_system(), Polyhedral(); executor = SerialExecutor(), seed = UInt32(0x42), show_progress = false,
)

function run(::Val{:mixed_projective_affine})
    @polyvar v1 v2 λ
    F = System(
        [2v1 + v2 - λ * v1, v1 + 3v2 - λ * v2];
        variable_groups = [Projective([v1, v2]), Affine([λ])],
    )
    td = solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
    ph = solve(F, Polyhedral(); executor = SerialExecutor(), seed = SEED, show_progress = false)
    return td, ph
end

function run(::Val{:singular_endgame})
    @polyvar x y
    F = System([(x - 1)^2, y - 1]; variables = [x, y])
    return solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(3), show_progress = false)
end

run(::Val{:progress_enabled}) =
    solve_total_degree(CompileMode.INTERPRETED, SerialExecutor(); progress = true)

function run(::Val{:progress_meter})
    progress = HomotopyContinuationCore.make_progress(2, "Workload items... ")
    HomotopyContinuationCore.next_progress!(progress)
    HomotopyContinuationCore.next_progress!(progress, ReentrantLock())
    return progress
end

function run(::Val{:default_solve})
    @polyvar x y
    return solve(System([x^2 + y - 1, x * y - 0.5]))
end

function katsura_system(n, mode)
    @polyvar x[1:(n + 1)]
    equations = [x[1] + sum(2x[i] for i in 2:(n + 1)) - 1]
    for l in 0:(n - 1)
        equation = -x[l + 1]
        for i in (-n):n
            j = l - i
            abs(j) <= n && (equation += x[abs(i) + 1] * x[abs(j) + 1])
        end
        push!(equations, equation)
    end
    return System(equations; variables = x, compile = mode)
end

run(::Val{:large_symbolic_interpreted_build}) =
    katsura_system(3, CompileMode.INTERPRETED)
run(::Val{:large_symbolic_compiled_all_build}) =
    katsura_system(3, CompileMode.COMPILED_ALL)

function run(::Val{:composition_solve})
    @var x y
    outer = System([x^2 + y^2 - 2, x - y]; variables = [x, y])
    inner = System([x + 0.5y, y - 0.25x]; variables = [x, y])
    return solve(
        outer ∘ inner, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

function run(::Val{:fixed_parameters_solve})
    @polyvar x y a
    F = System([x^2 + y^2 - a, x - y]; variables = [x, y], parameters = [a])
    return solve(
        fix_parameters(F, [2.0]), TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
end

run(::Val{:mixed_volume}) = mixed_volume(square_system(CompileMode.INTERPRETED))

function run(::Val{:multi_homogeneous})
    @polyvar x y
    F = System([x * y - 2, x^2 * y + y - 3]; variable_groups = [[x], [y]])
    return solve(F, TotalDegree(); executor = SerialExecutor(), seed = SEED, show_progress = false)
end

function run(::Val{:product_start_streaming})
    @polyvar x y
    G = System([x^2 - 1, y^2 - 1]; variables = [x, y])
    F = System([x^2 - 1 + 0.1 * y, y^2 - 1 - 0.1 * x]; variables = [x, y])
    r = ComplexF64[1.0 -1.0]
    starts = HomotopyContinuation.CartesianProductStarts([[1], [2]], [r, r])
    ri = HomotopyContinuation.init(
        F, HomotopyContinuation.ProductStart(G, starts);
        executor = SerialExecutor(), seed = SEED, show_progress = false,
    )
    proj = HomotopyContinuation.DigestProjection(2, UInt32(1))
    digests = HomotopyContinuation.CompactDigest32[]
    HomotopyContinuation.foreach_path_view(Returns(nothing), ri) do _, _, pv
        is_success(pv) && push!(
            digests,
            HomotopyContinuation.digest_point(
                HomotopyContinuation.CompactDigest32, proj, solution(pv), path_number(pv),
            ),
        )
        return nothing
    end
    pairs = HomotopyContinuation.find_digest_collisions!(digests)
    return HomotopyContinuation.verify_collisions!(ri, pairs)
end
