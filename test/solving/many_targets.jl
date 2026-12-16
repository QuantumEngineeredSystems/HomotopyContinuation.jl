using Test
using HomotopyContinuation
using HomotopyContinuation: SubspaceCoords, extrinsic
using LinearAlgebra: norm
using Random: seed!

@testset "Many targets" begin

    @polyvar x y a b c
    F = System(
        [x^2 + y^2 - 1, a * x + b * y + c];
        variables = [x, y], parameters = [a, b, c],
    )
    seed!(0x2718)
    p₀ = randn(ComplexF64, 3)
    S₀ = solutions(
        solve(
            System([x^2 + y^2 - 1, p₀[1] * x + p₀[2] * y + p₀[3]]; variables = [x, y]),
            TotalDegree(); executor = SerialExecutor(), show_progress = false,
        ),
    )
    params = [rand(3) for _ in 1:20]

    @testset "default return shape" begin
        for exec in (SerialExecutor(), ThreadedExecutor())
            res = solve(F, ParameterSweep(S₀, p₀ => params); executor = exec, show_progress = false)
            @test res isa Vector{Tuple{Result, Vector{ComplexF64}}}
            @test length(res) == length(params)
            @test all(t -> nsolutions(first(t)) == 2, res)
            @test [last(t) for t in res] == params
        end
    end

    # Threading runs over the (target, path) product, so every public result must
    # be independent of how the work is partitioned across tasks.
    @testset "threaded matches serial for $n target(s)" for n in (1, 2, 3, 7, 20)
        tg = params[1:n]
        opts = (; seed = UInt32(0x5EED), show_progress = false)
        rs = solve(F, ParameterSweep(S₀, p₀ => tg); opts..., executor = SerialExecutor())
        rt = solve(F, ParameterSweep(S₀, p₀ => tg); opts..., executor = ThreadedExecutor())
        @test length(rs) == length(rt) == n
        @test [last(t) for t in rt] == tg
        for k in 1:n
            by = z -> (round(real(z[1]); digits = 9), round(imag(z[1]); digits = 9))
            a = sort(solutions(first(rs[k])); by = by)
            b = sort(solutions(first(rt[k])); by = by)
            @test length(a) == length(b) == 2
            @test a == b
        end
    end

    @testset "transform_result" begin
        res = solve(
            F, ParameterSweep(S₀, p₀ => params; transform_result = (r, p) -> real_solutions(r)); executor = ThreadedExecutor(), show_progress = false,
        )
        @test res isa Vector{Vector{Vector{Float64}}}
        @test length(res) == length(params)
        @test !isempty(res)
    end

    @testset "solutions match a single-target solve" begin
        q = params[1]
        sweep = first(
            solve(F, ParameterSweep(S₀, p₀ => [q]); executor = SerialExecutor(), show_progress = false),
        )
        single = solve(F, Continuation(S₀, p₀ => q); executor = SerialExecutor(), show_progress = false)
        a1 = sort(solutions(first(sweep)); by = real ∘ first)
        a2 = sort(solutions(single); by = real ∘ first)
        @test length(a1) == length(a2) == 2
        @test maximum(norm.(a1 .- a2, Inf)) < 1.0e-8
    end

    @testset "targets of the wrong length are rejected ($exec)" for exec in
        (SerialExecutor(), ThreadedExecutor())
        ragged = [params[1], [1.0, 2.0]]
        @test_throws ArgumentError solve(
            F, ParameterSweep(S₀, p₀ => ragged); executor = exec, show_progress = false,
        )
    end

    @testset "start solutions of the wrong length are rejected ($exec)" for exec in
        (SerialExecutor(), ThreadedExecutor())
        long = [[s; 1.0] for s in S₀]
        @test_throws ArgumentError solve(
            F, ParameterSweep(long, p₀ => params[1:2]); executor = exec, show_progress = false,
        )
        @polyvar u v
        f = System([u^2 + v^2 - 1]; variables = [u, v])
        L = rand_subspace(2; dim = 1)
        @test_throws ArgumentError solve(
            f, ParameterSweep(long, L => [rand_subspace(2; dim = 1)]);
            executor = exec, show_progress = false,
        )
    end

    @testset "empty targets" begin
        @test_throws ArgumentError solve(
            F, ParameterSweep(S₀, p₀ => Vector{Float64}[]); executor = SerialExecutor(), show_progress = false,
        )
    end

    # ── Subspace sweep ─────────────────────────────────────────────────────

    @polyvar u v
    f = System([u^2 + v^2 - 1]; variables = [u, v])
    L₀ = rand_subspace(2; dim = 1, seed = 0x2718)
    S = solutions(solve(slice(f, L₀), TotalDegree(); show_progress = false))
    subspaces = [rand_subspace(2; dim = 1, seed = 0x2718 + k) for k in 1:30]

    @testset "target subspaces, $label" for (label, kw) in
        (
            ("auto", NamedTuple()),
            ("intrinsic", (; coords = SubspaceCoords.INTRINSIC)),
            ("extrinsic", (; coords = SubspaceCoords.EXTRINSIC)),
        )
        for exec in (SerialExecutor(), ThreadedExecutor())
            res = solve(f, ParameterSweep(S, L₀ => subspaces; kw...); executor = exec, show_progress = false)
            @test res isa Vector{Tuple{Result, AffineSubspace{ComplexF64}}}
            @test all(t -> nsolutions(first(t)) == 2, res)
            for (r, L) in res
                E = extrinsic(L)
                @test maximum(s -> maximum(abs, E(s)), solutions(r)) < 1.0e-10
            end
        end
    end

    TASK_COUNTS = unique(min.((1, 2, 3, 8), Threads.nthreads()))

    @testset "target subspaces, threaded matches serial for $n target(s)" for n in
        (1, 2, 30)
        for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC),
                nt in TASK_COUNTS
            tg = subspaces[1:n]
            opts = (; seed = UInt32(0x5EED), show_progress = false)
            rs = solve(f, ParameterSweep(S, L₀ => tg; coords); opts..., executor = SerialExecutor())
            rt = solve(
                f, ParameterSweep(S, L₀ => tg; coords);
                opts..., executor = ThreadedExecutor(; ntasks = nt),
            )
            @test length(rs) == length(rt) == n
            for k in 1:n
                @test last(rt[k]) === tg[k]
                by = z -> (round(real(z[1]); digits = 9), round(imag(z[1]); digits = 9))
                a = sort(solutions(first(rs[k])); by = by)
                b = sort(solutions(first(rt[k])); by = by)
                @test length(a) == length(b) == 2
                @test a == b
            end
        end
    end

    @testset "target subspaces, order independent" begin
        for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC)
            tg = subspaces[1:6]
            opts = (; seed = UInt32(0x5EED), show_progress = false)
            fwd = solve(f, ParameterSweep(S, L₀ => tg; coords); opts..., executor = SerialExecutor())
            rev = reverse(
                solve(
                    f, ParameterSweep(S, L₀ => reverse(tg); coords);
                    opts..., executor = SerialExecutor(),
                ),
            )
            for k in eachindex(tg)
                by = z -> (round(real(z[1]); digits = 9), round(imag(z[1]); digits = 9))
                a = sort(solutions(first(fwd[k])); by = by)
                b = sort(solutions(first(rev[k])); by = by)
                @test length(a) == length(b) == 2
                @test a == b
            end
        end
    end

    @testset "target subspaces of the wrong dimension are rejected ($exec)" for exec in
        (SerialExecutor(), ThreadedExecutor())
        full = rand_subspace(2; dim = 2)
        for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC)
            @test_throws ArgumentError solve(
                f, ParameterSweep(S, L₀ => [subspaces[1], full]; coords = coords); executor = exec, show_progress = false,
            )
        end
    end

    @testset "target subspaces, concatenated" begin
        res = reduce(
            vcat,
            solve(
                f, ParameterSweep(S, L₀ => subspaces; transform_result = (r, L) -> solutions(r)); executor = SerialExecutor(), show_progress = false,
            ),
        )
        @test res isa Vector{Vector{ComplexF64}}
        @test length(res) == 2 * length(subspaces)
    end

    @testset "subspace sweep agrees with single moves" begin
        pair = subspaces[1:2]
        sweep = solve(
            f, ParameterSweep(S, L₀ => pair; coords = SubspaceCoords.EXTRINSIC); executor = SerialExecutor(), show_progress = false,
        )
        for (k, L) in enumerate(pair)
            single = solve(
                f, Continuation(S, L₀ => L; coords = SubspaceCoords.EXTRINSIC); executor = SerialExecutor(), show_progress = false,
            )
            a1 = sort(solutions(first(sweep[k])); by = real ∘ first)
            a2 = sort(solutions(single); by = real ∘ first)
            @test maximum(norm.(a1 .- a2, Inf)) < 1.0e-8
        end
    end

    # Every executor tracks the same (target, path) product, so the entries agree
    # path by path, not only up to the order of the solutions.
    @testset "executors agree path by path" begin
        shown(r::Result) = [sprint(show, MIME("text/plain"), pr) for pr in path_results(r)]
        execs = (ThreadedExecutor(), (ThreadedExecutor(; ntasks = nt) for nt in TASK_COUNTS)...)
        opts = (; seed = UInt32(0x5EED), show_progress = false)
        rs = solve(F, ParameterSweep(S₀, p₀ => params); opts..., executor = SerialExecutor())
        for exec in execs
            rt = solve(F, ParameterSweep(S₀, p₀ => params); opts..., executor = exec)
            @test [shown(first(t)) for t in rt] == [shown(first(t)) for t in rs]
        end
        for coords in (SubspaceCoords.INTRINSIC, SubspaceCoords.EXTRINSIC)
            rs = solve(f, ParameterSweep(S, L₀ => subspaces; coords); opts..., executor = SerialExecutor())
            for exec in execs
                rt = solve(f, ParameterSweep(S, L₀ => subspaces; coords); opts..., executor = exec)
                @test [shown(first(t)) for t in rt] == [shown(first(t)) for t in rs]
            end
        end
    end
end
