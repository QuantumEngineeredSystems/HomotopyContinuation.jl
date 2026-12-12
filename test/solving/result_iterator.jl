using Test
using HomotopyContinuation
using HomotopyContinuation: SerialExecutor, Result, PathResult, TotalDegree, Polyhedral,
    solution, is_success, is_real, seed, path_results, nsolutions, solutions,
    nexcess_solutions, path_number, start_solution, total_degree_start_solutions,
    System, Continuation, trace
using CommonSolve: CommonSolve
using DynamicPolynomials: @polyvar
using LinearAlgebra: norm

@testset "ResultIterator" begin

    @polyvar x y

    @testset "total degree" begin
        F = System([x^2 + y - 1, x * y - 2]; variables = [x, y])
        alg = TotalDegree()
        ri = result_iterator(F, alg; seed = UInt32(5))
        @test eltype(ri) === PathResult
        @test length(ri) == 4                     # Bezout bound
        @test Base.IteratorSize(typeof(ri)) === Base.HasLength()
        prs = collect(ri)
        @test prs isa Vector{PathResult}
        @test length(prs) == 4
        # tracking is lazy: one path at a time
        @test first(ri) isa PathResult
        eager = solve(F, alg; executor = SerialExecutor(), seed = UInt32(5))
        @test seed(ri) == seed(eager) == UInt32(5)
        @test nsolutions(Result(ri)) == nsolutions(eager)
    end

    @testset "polyhedral" begin
        F = System([x^2 + y - 1, x * y - 2]; variables = [x, y])
        ri = result_iterator(F, Polyhedral())
        prs = collect(ri)
        @test !isempty(prs)
        @test all(pr -> pr isa PathResult, prs)
        @test nsolutions(Result(ri)) ==
            nsolutions(solve(F, Polyhedral(); executor = SerialExecutor(), show_progress = false))
    end

    @testset "sliced" begin
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        ri = result_iterator(slice(F, L))
        w = collect(ri)
        @test length(w) == 2
        @test w isa Vector{PathResult}
        E = extrinsic(L)
        @test maximum(pr -> maximum(abs, E.A * solution(pr) - E.b), w) < 1.0e-10
    end

    @testset "subspace to subspace, and iterator as start solutions" begin
        F = System([x^2 + y^2 - 5]; variables = [x, y])
        l₁ = rand_subspace(2; codim = 1)
        l₂ = rand_subspace(2; codim = 1)
        r₁ = result_iterator(slice(F, l₁))
        S₁ = [solution(p) for p in r₁ if is_success(p) && !is_singular(p)]
        r₂ = result_iterator(F, Continuation(S₁, l₁ => l₂))
        w₂ = collect(r₂)
        @test length(w₂) == 2
        E = extrinsic(l₂)
        @test maximum(pr -> maximum(abs, E.A * solution(pr) - E.b), w₂) < 1.0e-10
        # also usable as start solutions for an eager solve and a sweep
        @test nsolutions(solve(F, Continuation(S₁, l₁ => l₂); show_progress = false)) == 2
        sweep = solve(F, ParameterSweep(S₁, l₁ => [l₂]); executor = SerialExecutor(), show_progress = false)
        @test nsolutions(first(only(sweep))) == 2
    end

    @testset "parameter homotopy" begin
        @polyvar p
        F = System([x^2 + y^2 - p, x - y]; variables = [x, y], parameters = [p])
        G = System([x^2 + y^2 - 2.0, x - y]; variables = [x, y])
        S = solutions(solve(G, TotalDegree(); executor = SerialExecutor(), show_progress = false))
        ri = result_iterator(F, Continuation(S, [2.0] => [8.0]))
        @test length(collect(ri)) == length(S)
        for s in solutions(Result(ri))
            @test abs(s[1]^2 + s[2]^2 - 8) < 1.0e-10
        end
    end

    @testset "selection and restrict" begin
        F = System([x^2 - 1, y^2 - 4]; variables = [x, y])
        ri = result_iterator(F)
        @test length(ri) == 4
        @test selection(ri) == trues(4)
        bm = select_paths(is_real, ri)
        @test bm isa BitVector
        @test count(bm) == 4                      # all four solutions are real
        filtered = restrict(ri, select_paths(pr -> real(solution(pr)[1]) > 0, ri))
        @test length(filtered) == 2
        @test all(pr -> real(solution(pr)[1]) > 0, collect(filtered))
        @test count(selection(filtered)) == 2
        # `selection` hands out a copy, and `length(ri)` counts the mask.
        mutated = selection(ri)
        push!(mutated, true)
        @test length(selection(ri)) == 4
        @test length(ri) == 4
    end

    @testset "foreach_path agrees with iteration on every executor" begin
        F = System([x^3 + y^2 - 2, x * y^2 - 3x + 2y - 1]; variables = [x, y])
        ri = result_iterator(F, TotalDegree(); seed = UInt32(11))
        shown(pr) = sprint(show, MIME("text/plain"), pr)
        for it in (ri, restrict(ri, select_paths(pr -> real(solution(pr)[1]) > 0, ri)))
            expected = [shown(pr) for pr in it]
            for exec in (SerialExecutor(), ThreadedExecutor(), ThreadedExecutor(; ntasks = min(2, Threads.nthreads())))
                got = Vector{String}(undef, length(it))
                nstates = Threads.Atomic{Int}(0)
                make_state = () -> Threads.atomic_add!(nstates, 1)
                HomotopyContinuation.foreach_path(make_state, it, exec) do _, k, pr
                    got[k] = shown(pr)
                end
                @test got == expected
                @test nstates[] <= HomotopyContinuation.replay_ntasks(it, exec)
            end
        end
    end

    @testset "filter keeps the results, getindex tracks one path" begin
        F = System([x^2 - 1, y^2 - 4]; variables = [x, y])
        ri = result_iterator(F)
        real_paths = filter(is_real, ri)
        @test real_paths isa Vector{PathResult}
        @test length(real_paths) == 4
        @test isempty(filter(pr -> !is_success(pr), ri))
        @test [solution(pr) for pr in Iterators.filter(is_real, ri)] ==
            [solution(pr) for pr in real_paths]

        @test start_solution(ri[2]) == start_solutions(ri)[2]
        @test path_number(ri[end]) == 4
        @test_throws BoundsError ri[5]
        # Indices count the selected paths, not the start solutions.
        kept = restrict(ri, BitVector([false, false, true, true]))
        @test path_number(kept[1]) == 3
        @test_throws BoundsError kept[3]
    end

    @testset "explicit mask selects a subset of the paths up front" begin
        F = System([x^2 - 1, y^2 - 4]; variables = [x, y])
        cache = CommonSolve.init(
            F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )
        mask = BitVector([true, false, false, true])
        ri = ResultIterator(cache, mask)
        @test length(ri) == 2
        @test selection(ri) == mask
        prs = collect(ri)
        @test length(prs) == 2
        # Only the selected start solutions were tracked.
        @test [path_number(pr) for pr in prs] == [1, 4]
        @test [start_solution(pr) for pr in prs] == start_solutions(ri)[[1, 4]]

        @test_throws ArgumentError ResultIterator(cache, BitVector([true, false]))
    end

    @testset "excess solutions are reclassified by Result" begin
        F = System([x^2 + y^2 - 5, x * y - 1, x - y + 1]; variables = [x, y])
        ri = result_iterator(F)
        res = Result(ri)
        @test nexcess_solutions(res) ==
            nexcess_solutions(solve(F, TotalDegree(); executor = SerialExecutor(), show_progress = false))
    end

    @testset "show" begin
        F = System([x^2 + y - 1, x * y - 2]; variables = [x, y])
        io = IOBuffer()
        show(io, result_iterator(F))
        @test occursin("ResultIterator over 4 of 4", String(take!(io)))
    end

    @testset "restrict with a precomputed mask" begin
        F = System([x^2 + y - 1, x * y - 2]; variables = [x, y])
        ri = result_iterator(F)
        kept = restrict(ri, BitVector([true, false, true, false]))
        @test length(kept) == 2
        @test selection(kept) == BitVector([true, false, true, false])
        @test [start_solution(pr) for pr in kept] ==
            start_solutions(ri)[[1, 3]]

        # Masks compose, in the one index domain of the start solutions, and
        # never widen a restriction.
        again = restrict(kept, BitVector([true, true, true, false]))
        @test selection(again) == BitVector([true, false, true, false])
        @test selection(restrict(kept, BitVector([false, false, true, false]))) ==
            BitVector([false, false, true, false])
        @test_throws ArgumentError restrict(ri, BitVector([true]))
    end

    @testset "trace" begin
        # y = x², y = x³ meet at (0,0) (twice) and (1,1); the total-degree run
        # tracks 6 paths, 3 of which stay finite, and their coordinate sums are
        # 0 + 0 + 1 in each coordinate.
        G = System([y - x^2, y - x^3]; variables = [x, y])
        td = result_iterator(G, TotalDegree(); seed = UInt32(2))
        @test length(td) == 6
        finite = select_paths(is_success, td)
        @test count(finite) == 3
        @test norm(trace(restrict(td, finite)) - [1.0 + 0im, 1.0 + 0im]) < 1.0e-12

        # A slice through a circle: the two endpoints are symmetric about the
        # foot of the perpendicular, so the trace is twice that point.
        C = System([x^2 + y^2 - 5]; variables = [x, y])
        L = rand_subspace(2; codim = 1)
        ri = result_iterator(slice(C, L))
        @test trace(ri) ≈ sum(solution, collect(ri))

        # Diverging paths contribute nothing, and an empty selection sums to
        # the empty vector rather than throwing.
        @test isempty(trace(restrict(td, falses(6))))
    end

    @testset "start to target route" begin
        G = System([x^2 - 1, y^2 - 1]; variables = [x, y])
        F = System([x^2 + 2 * y^2 - 3, x * y - 1]; variables = [x, y])
        ri = result_iterator(F, Continuation(total_degree_start_solutions([2, 2]), G))
        @test length(ri) == 4
        @test all(is_success, collect(ri))
        @test nsolutions(Result(ri)) == 4
    end

    # Re-encode a solved system as its start system plus the mask of the start solutions
    # that reach one, so replaying tracks only those paths. Both tracks share one
    # homotopy, so the path correspondence holds.
    @testset "compression" begin
        include("../helpers/test_systems.jl")
        polys, vars, _ = cyclic_system(5)
        F = System(polys; variables = vars)
        d = HomotopyContinuation.degrees(F)
        S = total_degree_start_solutions(d)
        @test length(S) == 120

        G = System([vi^di - 1 for (vi, di) in zip(vars, d)]; variables = vars)
        full = result_iterator(F, Continuation(S, G); seed = UInt32(1))
        @test length(full) == 120

        B = select_paths(is_success, full)
        @test count(B) < 120
        compressed = restrict(full, B)
        @test compressed isa ResultIterator
        @test length(compressed) == count(B)

        replayed = collect(compressed)
        @test all(is_success, replayed)
        @test nsolutions(Result(compressed)) == 70
        # Replaying the same seed retracks the same paths to the same endpoints.
        @test [start_solution(pr) for pr in replayed] == S[findall(B)]
        @test sort(round.(abs.(reduce(vcat, solutions(Result(compressed)))); digits = 8)) ==
            sort(round.(abs.(reduce(vcat, solutions(Result(full)))); digits = 8))
    end

    @testset "concurrent replays of one cache do not share a worker state" begin
        @var x y z
        F = System([x^3 + y^2 - z - 1, x * y * z - 2 + x^2, x + y + z^3 - 3])
        ri = result_iterator(F, TotalDegree(); seed = UInt32(1))
        reference = [solution(pr) for pr in ri]
        function replay()
            out = Vector{Vector{ComplexF64}}(undef, length(reference))
            HomotopyContinuation.foreach_path(() -> nothing, ri, ThreadedExecutor()) do _, k, pr
                out[k] = solution(pr)
            end
            return out
        end
        for _ in 1:5
            tasks = [Threads.@spawn replay() for _ in 1:3]
            iterated = [solution(pr) for pr in ri]
            @test iterated == reference
            @test all(t -> fetch(t) == reference, tasks)
        end
    end

    @testset "two paths ending on one regular root start two paths from either" begin
        @polyvar x a
        F = System([x^2 - a]; variables = [x], parameters = [a])
        s = [1.0 + 0im]
        run = (; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        r = solve(F, Continuation([s, s], [1.0] => [4.0]); run...)
        @test nsolutions(r) == 2
        ri = result_iterator(F, Continuation([s, s], [1.0] => [4.0]); seed = UInt32(1))
        from_result = solve(F, Continuation(solutions(r), [4.0] => [9.0]); run...)
        nonsingular = [solution(p) for p in ri if is_success(p) && !is_singular(p)]
        from_iterator = solve(F, Continuation(nonsingular, [4.0] => [9.0]); run...)
        @test npaths(from_result) == npaths(from_iterator) == 2
        @test solutions(from_result) ≈ solutions(from_iterator)
    end
end
