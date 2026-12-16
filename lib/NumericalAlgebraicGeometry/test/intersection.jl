using Test
using LinearAlgebra: norm
using HomotopyContinuationCore, MonodromyHomotopy, NumericalAlgebraicGeometry
using MonodromyHomotopy: trace_residual
using NumericalAlgebraicGeometry: WitnessSetCode
using DynamicPolynomials: @polyvar

@testset "Witness Set Intersection" begin
    @testset "codimension-2 affine witness sets" begin
        @polyvar x y z w
        vars = [x, y, z, w]

        # Two affine 2-planes in C^4 meeting transversely at (1, 2, 3, 4).
        W1 = solve(System([x - 1, y - 2]; variables = vars), Witness(; dim = 2); seed = 1, show_progress = false)
        W2 = solve(System([z - 3, w - 4]; variables = vars), Witness(; dim = 2); seed = 2, show_progress = false)
        out_pt = intersect(W1, W2; seed = 3, show_progress = false)
        @test length(out_pt) == 1
        W_pt = only(out_pt)
        @test dim(W_pt) == 0
        @test degree(W_pt) == 1
        @test return_code(W_pt) == WitnessSetCode.SUCCESS
        @test norm(only(solutions(W_pt)) - ComplexF64[1, 2, 3, 4]) < 1.0e-10

        # Two quadric cylinders in C^4 meeting in 4 points: (±1/√2, ±1/√2, 0, ±1).
        W3 = solve(System([x^2 + y^2 - 1, z]; variables = vars), Witness(; dim = 2); seed = 4, show_progress = false)
        W4 = solve(System([w^2 + z^2 - 1, x - y]; variables = vars), Witness(; dim = 2); seed = 5, show_progress = false)
        out_4 = intersect(W3, W4; seed = 6, show_progress = false)
        @test length(out_4) == 1
        @test dim(only(out_4)) == 0
        @test degree(only(out_4)) == 4
        for p in solutions(only(out_4))
            @test norm(evaluate(system(only(out_4)), p)) < 1.0e-10
        end

        # Positive-dimensional intersection: excess intersection in a circle (dim 1, deg 2).
        W5 = solve(System([z, w - x - 1]; variables = vars), Witness(; dim = 2); seed = 7, show_progress = false)
        out_circ = intersect(W3, W5; seed = 8, show_progress = false)
        @test length(out_circ) == 1
        W_circ = only(out_circ)
        @test dim(W_circ) == 1
        @test degree(W_circ) == 2
        @test trace_residual(trace_test(W_circ; seed = 9)) < 1.0e-8
        for p in solutions(W_circ)
            @test abs(p[1]^2 + p[2]^2 - 1) < 1.0e-10
            @test abs(p[3]) < 1.0e-10
            @test abs(p[4] - p[1] - 1) < 1.0e-10
        end
    end

    @testset "multi-dimensional diagonal intersection" begin
        @polyvar x y z w
        vars = [x, y, z, w]

        # W_a = {z = 1, x = 0} ∪ {z = 1, y = 0} (two 2-planes in z = 1, dim 2, deg 2)
        # W_b = {z = 1, x = 0} ∪ {w = 1, x = 1} (dim 2, deg 2)
        # Intersection: {z = 1, x = 0} (dim 2, deg 1) and {(1, 0, 1, 1)} (dim 0, deg 1).
        Wa = solve(System([z - 1, x * y]; variables = vars), Witness(; dim = 2); seed = 20, show_progress = false)
        Wb = solve(
            System([x * (x - 1), (z - 1) * (w - 1), (z - 1) * (x - 1), x * (w - 1)]; variables = vars),
            Witness(; dim = 2); seed = 22, show_progress = false,
        )
        @test degree(Wa) == 2
        @test degree(Wb) == 2
        out = intersect(Wa, Wb; seed = 23, show_progress = false)
        @test dim.(out) == [2, 0]
        @test degree.(out) == [1, 1]
        @test norm(only(solutions(out[2])) - ComplexF64[1, 0, 1, 1]) < 1.0e-10
    end

    @testset "projective arbitrary-codimension intersection" begin
        @polyvar u[1:5]

        # Two projective 2-planes in P^4 meeting in [0:0:0:0:1] (dim 0, deg 1).
        Wp1 = solve(System([u[1], u[2]]; variables = u), Witness(; dim = 2); seed = 30, show_progress = false)
        Wp2 = solve(System([u[3], u[4]]; variables = u), Witness(; dim = 2); seed = 31, show_progress = false)
        out_p = intersect(Wp1, Wp2; seed = 32, show_progress = false)
        @test length(out_p) == 1
        @test dim(only(out_p)) == 0
        @test degree(only(out_p)) == 1
        p = only(solutions(only(out_p)))
        @test norm(p[1:4]) / abs(p[5]) < 1.0e-10

        # Projective 2-plane ∩ quadric 2-fold in P^4 meeting in a conic (dim 1, deg 2):
        # Wq1 = {u1 = 0, u2^2 + u3^2 - u4^2 = 0} (dim 2, deg 2)
        # Wq2 = {u1 = 0, u5 - u4 = 0} (dim 2, deg 1)
        Wq1 = solve(System([u[1], u[2]^2 + u[3]^2 - u[4]^2]; variables = u), Witness(; dim = 2); seed = 33, show_progress = false)
        Wq2 = solve(System([u[1], u[5] - u[4]]; variables = u), Witness(; dim = 2); seed = 34, show_progress = false)
        out_q = intersect(Wq1, Wq2; seed = 35, show_progress = false)
        @test length(out_q) == 1
        @test dim(only(out_q)) == 1
        @test degree(only(out_q)) == 2
        @test trace_residual(trace_test(only(out_q); seed = 36)) < 1.0e-8

        # Disjoint projective sets with degree >= 2 avoid singular join vertices {0} × V₂.
        @polyvar v[1:3]
        Wj1 = solve(System([v[3], v[1]^2 - v[2]^2]; variables = v), Witness(; dim = 0); seed = 37, show_progress = false)
        Wj2 = solve(System([v[1], v[2]]; variables = v), Witness(; dim = 0); seed = 38, show_progress = false)
        @test isempty(intersect(Wj1, Wj2; seed = 39, show_progress = false))
    end

    @testset "multi-equation System, symmetry, empty sets, and diagnostics" begin
        @polyvar x y z
        vars = [x, y, z]

        # Multi-equation System intersection: sphere ∩ {x = 0, y = 0} -> 2 points (0, 0, ±1).
        Ws = solve(System([x^2 + y^2 + z^2 - 1]; variables = vars), Witness(; dim = 2); seed = 40, show_progress = false)
        out_s = intersect(Ws, System([x, y]; variables = vars); seed = 41, show_progress = false)
        @test length(out_s) == 1
        @test dim(only(out_s)) == 0
        @test degree(only(out_s)) == 2

        # Fast-path symmetry: hypersurface first, codim-2 witness set second.
        W_line = solve(System([x - 0.1, y - 0.2]; variables = vars), Witness(; dim = 1); seed = 42, show_progress = false)
        out_sym = intersect(Ws, W_line; seed = 43, show_progress = false)
        @test length(out_sym) == 1
        @test dim(only(out_sym)) == 0
        @test degree(only(out_sym)) == 2

        # Empty witness set yields empty result.
        W_empty = WitnessSet(system(W_line), subspace(W_line), Vector{Vector{ComplexF64}}())
        @test isempty(intersect(W_line, W_empty; seed = 44, show_progress = false))

        # Diagnostic propagation across diagonal intersection.
        @polyvar a b c d
        v4 = [a, b, c, d]
        Wa = solve(System([a - 1, b - 2]; variables = v4), Witness(; dim = 2); seed = 45, show_progress = false)
        Wb = solve(System([c - 3, d - 4]; variables = v4), Witness(; dim = 2); seed = 46, show_progress = false)
        Wa_flagged = WitnessSet(
            system(Wa), subspace(Wa), solutions(Wa);
            lost_paths = 2, inconclusive_queries = 1, monodromy_stopped = true,
        )
        out_diag = intersect(Wa_flagged, Wb; seed = 47, show_progress = false)
        @test length(out_diag) == 1
        Wd = only(out_diag)
        @test statistics(Wd).lost_paths == 2
        @test statistics(Wd).inconclusive_queries == 1
        @test return_code(Wd) == WitnessSetCode.MONODROMY_STOPPED

        # Multi-equation System intersection does not multiply input diagnostics or emit
        # phantom empty witness sets alongside non-empty ones.
        out_seq = intersect(Wa_flagged, System([c - 3, d - 4]; variables = v4); seed = 50, show_progress = false)
        @test length(out_seq) == 1
        @test dim(only(out_seq)) == 0
        @test degree(only(out_seq)) == 1
        @test statistics(only(out_seq)).lost_paths == 2
        @test statistics(only(out_seq)).inconclusive_queries == 1

        # Diagnostic preservation even when the intersection has no points.
        Wc_disjoint = solve(System([a - 9, b - 9]; variables = v4), Witness(; dim = 2); seed = 48, show_progress = false)
        out_disj = intersect(Wa_flagged, Wc_disjoint; seed = 49, show_progress = false)
        @test length(out_disj) == 1
        @test isempty(solutions(only(out_disj)))
        @test statistics(only(out_disj)).lost_paths == 2
        @test return_code(only(out_disj)) != WitnessSetCode.SUCCESS

        out_disj_sys = intersect(Wa_flagged, System([a - 9, b - 9]; variables = v4); seed = 51, show_progress = false)
        @test length(out_disj_sys) == 1
        @test isempty(solutions(only(out_disj_sys)))
        @test statistics(only(out_disj_sys)).lost_paths == 2
        @test return_code(only(out_disj_sys)) != WitnessSetCode.SUCCESS

        # Empty system throws ArgumentError.
        @test_throws ArgumentError intersect(Wa, System(typeof(a)[]; variables = v4))
    end
end
