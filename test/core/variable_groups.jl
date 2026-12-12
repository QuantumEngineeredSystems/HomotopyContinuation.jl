using Test
using Random: MersenneTwister
using HomotopyContinuation
using DynamicPolynomials: @polyvar
using MultivariatePolynomials: MultivariatePolynomials as MP

same_points(a, b) =
    length(a) == length(b) && all(u -> any(v -> maximum(abs.(u .- v)) < 1.0e-7, b), a)

# Two multi-projective solutions agree when every group is proportional. By minors,
# not by normalizing: no stable divisor when coordinates share the largest magnitude.
function group_proportional(u, v, groups)
    for group in groups
        scale = maximum(abs, view(u, group)) * maximum(abs, view(v, group))
        for i in group, j in group
            abs(u[i] * v[j] - u[j] * v[i]) < 1.0e-7 * scale || return false
        end
    end
    return true
end

same_group_points(a, b, groups) =
    length(a) == length(b) && all(u -> any(v -> group_proportional(u, v, groups), b), a)

run_td(F, seed_value, exec = SerialExecutor()) =
    solve(F, TotalDegree(); executor = exec, seed = UInt32(seed_value), show_progress = false)

# Multihomogeneous Bezout number: the coefficient of ∏ⱼ aⱼ^kⱼ in ∏ᵢ Σⱼ D[j, i]·aⱼ,
# expanded one equation at a time.
function multi_bezout_count(D::Matrix{Int}, k::Vector{Int})::Int
    terms = Dict(zeros(Int, length(k)) => 1)
    for i in axes(D, 2)
        expanded = Dict{Vector{Int}, Int}()
        for (exponents, coefficient) in terms, j in eachindex(k)
            exponents[j] < k[j] || continue
            raised = copy(exponents)
            raised[j] += 1
            expanded[raised] = get(expanded, raised, 0) + coefficient * D[j, i]
        end
        terms = expanded
    end
    return get(terms, k, 0)
end

# Degree of each polynomial in each group of variables, read off its terms.
group_degree(f, group) = maximum(t -> sum(v -> MP.degree(t, v), group), MP.terms(f))
group_degrees(polys, groups) = [group_degree(f, g) for g in groups, f in polys]

# A group in which every polynomial is homogeneous is projective and loses one
# dimension; an affine group contributes all of its variables.
function group_dimensions(polys, groups)
    return map(groups) do g
        projective = all(polys) do f
            allequal(sum(v -> MP.degree(t, v), g) for t in MP.terms(f))
        end
        length(g) - projective
    end
end

oracle_count(polys, groups) =
    multi_bezout_count(group_degrees(polys, groups), group_dimensions(polys, groups))

# A generic polynomial whose degree in the i-th group is at most `degs[i]`.
function generic_poly(rng, groups, degs)
    factors = [MP.monomials(g, 0:d) for (g, d) in zip(groups, degs)]
    return sum(randn(rng, ComplexF64) * prod(ms) for ms in Iterators.product(factors...))
end

@testset "Variable groups public behavior" begin
    @testset "construction and validation" begin
        @polyvar x y v w
        F = System([x * y - 2v * w, x^2 - 4 * v^2]; variable_groups = [[x, v], [y, w]])
        @test collect(variables(F)) == Expression.([x, v, y, w])
        @test variable_groups(F) == [[1, 2], [3, 4]]
        @test degrees(F) == [2, 2]

        plain = System([x^2 + y - 1, x * y - 2])
        @test variable_groups(plain) == Vector{Int}[]

        @test_throws ArgumentError System(
            [x * y - 2v * w, x^2 - 4 * v^2]; variable_groups = [[x, v], [y, w, x]],
        )
        @test_throws ArgumentError System(
            [x * y - 2v * w, x^2 - 4 * v^2];
            variables = [x, v, y, w], variable_groups = [[x, v], [y]],
        )
    end

    @testset "grouping reduces the continuation path count" begin
        @polyvar x y v w
        plain = System([x * y - 2, x^2 - 4])
        grouped = System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]])
        projective = System(
            [x * y - 2v * w, x^2 - 4 * v^2]; variable_groups = [[x, v], [y, w]],
        )
        overdetermined = System(
            [(x^2 - 4) * (x * y - 2), x * y - 2, x^2 - 4];
            variable_groups = [[x], [y]],
        )

        @test npaths(plain) == 4
        @test npaths(grouped) == 2
        for F in (plain, grouped, projective, overdetermined)
            alg = TotalDegree()
            @test npaths(F, alg; seed = UInt32(5)) == npaths(solve(F, alg; executor = SerialExecutor(), seed = UInt32(5), show_progress = false))
        end
    end

    @testset "affine groups preserve the physical solutions" begin
        @polyvar x y
        F = System([x * y - 2, x^2 - 4]; variable_groups = [[x], [y]])
        grouped = run_td(F, 5)
        plain = run_td(System([x * y - 2, x^2 - 4]), 5)
        @test npaths(grouped) == 2
        @test npaths(plain) == 4
        @test nsolutions(grouped) == nsolutions(plain) == 2
        @test same_points(solutions(grouped), solutions(plain))

        overdetermined = System(
            [(x^2 - 4) * (x * y - 2), x * y - 2, x^2 - 4]; variable_groups = [[x], [y]],
        )
        result = run_td(overdetermined, 5)
        @test npaths(result) == 5
        @test nsolutions(result) == 2
        @test statistics(result).excess_solution == 2
        @test same_points(solutions(result), solutions(grouped))
    end

    @testset "multi-projective groups are chart, executor, and compile-mode independent" begin
        @polyvar x y v w
        groups = [[1, 2], [3, 4]]
        F = System([x * y - 2v * w, x^2 - 4 * v^2]; variable_groups = [[x, v], [y, w]])
        reference = run_td(F, 5)
        @test npaths(reference) == 2
        @test nsolutions(reference) == 2
        for s in solutions(reference)
            @test abs(s[1] * s[3] - 2s[2] * s[4]) < 1.0e-8
            @test abs(s[1]^2 - 4s[2]^2) < 1.0e-8
        end

        @test same_group_points(solutions(run_td(F, 99)), solutions(reference), groups)
        @test same_group_points(solutions(run_td(F, 5, ThreadedExecutor())), solutions(reference), groups)
        for mode in (CompileMode.COMPILED, CompileMode.COMPILED_ALL)
            compiled = System(
                [x * y - 2v * w, x^2 - 4 * v^2];
                variable_groups = [[x, v], [y, w]], compile = mode,
            )
            @test same_group_points(solutions(run_td(compiled, 5)), solutions(reference), groups)
        end

        overdetermined = System(
            [(x^2 - 4v^2) * (x * y - v * w), x * y - v * w, x^2 - v^2];
            variable_groups = [[x, v], [y, w]],
        )
        result = run_td(overdetermined, 5)
        @test npaths(result) == 5
        @test nsolutions(result) == 2
        @test statistics(result).excess_solution == 2
        for s in solutions(result)
            @test abs(s[1] * s[3] - s[2] * s[4]) < 1.0e-8
            @test abs(s[1]^2 - s[2]^2) < 1.0e-8
        end
    end

    @testset "one group is the ordinary projective route" begin
        @polyvar x y v
        polys = [x^2 + y^2 - v^2, x * y - v^2]
        grouped = System(polys; variable_groups = [[x, y, v]])
        plain = System(polys)
        rg = run_td(grouped, 4)
        rp = run_td(plain, 4)
        @test npaths(rg) == npaths(rp) == 4
        @test nsolutions(rg) == nsolutions(rp) == 4
        @test same_group_points(solutions(rg), solutions(rp), [[1, 2, 3]])
    end

    @testset "realness is decided on the projective point" begin
        @polyvar x y u v
        F = System([x^2 - y^2, u * x - v * y]; variable_groups = [[x, y], [u, v]])
        result = run_td(F, 1)
        @test nsolutions(result) == 2
        @test all(is_real, results(result))
        @test nsolutions(result; only_real = true) == 2
        real_points = real_solutions(result)
        @test length(real_points) == 2
        for s in real_points
            @test maximum(abs, s[1:2]) ≈ 1 && maximum(abs, s[3:4]) ≈ 1
            @test abs(s[1]^2 - s[2]^2) < 1.0e-8 && abs(s[3] * s[1] - s[4] * s[2]) < 1.0e-8
        end

        @polyvar w
        for alg in (TotalDegree(), Polyhedral())
            real_projective = System([x^2 - 4w^2, y^2 - w^2])
            r = solve(real_projective, alg; seed = UInt32(1), show_progress = false)
            @test length(real_solutions(r)) == 4
            complex_projective = System([x^2 + 4w^2, y^2 - w^2])
            r = solve(complex_projective, alg; seed = UInt32(1), show_progress = false)
            @test nsolutions(r) == 4 && isempty(real_solutions(r))
        end

        L = rand_subspace(3; codim = 0, linear = true, seed = 1)
        S = slice(System([x^2 - 4w^2, y^2 - w^2]), L; seed = 3)
        S₀ = slice(System([x^2 - w^2, y^2 - w^2]), L; seed = 3)
        starts = [ComplexF64[a, b, 1] for a in (1, -1) for b in (1, -1)]
        foreach(s -> HomotopyContinuation.on_chart!(s, HomotopyContinuation.chart(S₀)), starts)
        r = solve(S, Continuation(starts, S₀); seed = UInt32(1), show_progress = false)
        @test nsolutions(r) == 4 && length(real_solutions(r)) == 4

        @polyvar a
        inner = System([x^2 - 4w^2 + a, y^2 - w^2]; variables = [x, y, w], parameters = [a])
        G = fix_parameters(compose(System([u, v]), inner), [0.0])
        r = solve(G, Polyhedral(); seed = UInt32(1), show_progress = false)
        @test nsolutions(r) == 4 && length(real_solutions(r)) == 4
    end

    @testset "fixed parameters preserve groups" begin
        @polyvar x y v w a
        F = System(
            [x * y - a * v * w, x^2 - 4v^2];
            parameters = [a], variable_groups = [[x, v], [y, w]],
        )
        G = fix_parameters(F, [2.0])
        @test variable_groups(G) == [[1, 2], [3, 4]]
        result = run_td(G, 5)
        @test npaths(result) == 2
        @test nsolutions(result) == 2
    end

    @testset "unsupported shapes and algorithms reject groups" begin
        @polyvar x y v w
        underdetermined = System([x * y - 2v * w]; variable_groups = [[x, v], [y, w]])
        @test_throws ArgumentError run_td(underdetermined, 1)
        @test_throws "one affine chart per variable group" run_td(underdetermined, 1)

        F = System([x * y - 2v * w, x^2 - 4v^2]; variable_groups = [[x, v], [y, w]])
        L = AffineSubspace(
            randn(MersenneTwister(0x07), ComplexF64, 2, 4), zeros(ComplexF64, 2),
        )
        @test_throws ArgumentError solve(
            F, Polyhedral(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test_throws "variable groups" solve(
            slice(F, L), TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test_throws "variable groups" solve(
            slice(F, L), Polyhedral(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test_throws "positive-dimensional" solve(
            slice(F, rand_subspace(4; codim = 1)),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )

        projective = System([x^2 + y^2 - v^2, x * y - v^2]; variable_groups = [[x, y, v]])
        @test nsolutions(
            solve(projective, Polyhedral(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
        ) == 4
    end

    @testset "multihomogeneous Bezout oracle" begin
        # Two groups of one coordinate each: two ways to assign the equations,
        # minus the one through the zero degree.
        @test multi_bezout_count([1 2; 1 0], [1, 1]) == 2
        # Every degree 1 in three groups: one assignment per permutation.
        @test multi_bezout_count(ones(Int, 3, 3), [1, 1, 1]) == 6
        # One group covering everything is the plain Bezout number.
        @test multi_bezout_count(reshape([2, 3, 4], 1, 3), [3]) == 24
        # An equation of degree zero in every group cannot be assigned.
        @test multi_bezout_count([1 0; 1 0], [1, 1]) == 0
    end

    @testset "path count is the multihomogeneous Bezout number" begin
        @polyvar x y v w
        for (polys, groups) in (
                ([x * y - 2, x^2 - 4], [[x], [y]]),
                ([x * y - 2v * w, x^2 - 4v^2], [[x, v], [y, w]]),
                ([x * y - 2, x^2 - 4], [[x, y]]),
                ([x^2 + y^2 - v^2, x * y - v^2], [[x, y, v]]),
            )
            F = System(polys; variable_groups = groups)
            @test npaths(F) == oracle_count(polys, groups)
        end
    end

    # A generic system with prescribed group degrees has exactly the
    # multihomogeneous Bezout number of isolated solutions, so every tracked path
    # ends at a distinct solution.
    @testset "generic grouped systems attain the Bezout number" begin
        rng = MersenneTwister(0x0b32)
        @polyvar x1 x2 y1 z1
        cases = (
            ([[x1, x2], [y1]], [[1, 1], [1, 1], [2, 0]], 4),
            ([[x1], [y1], [z1]], [[1, 1, 1], [1, 1, 1], [1, 1, 1]], 6),
            ([[x1, x2], [y1]], [[2, 1], [1, 2], [1, 1]], 7),
        )
        for (groups, degs, expected) in cases
            polys = [generic_poly(rng, groups, d) for d in degs]
            @test group_degrees(polys, groups) == reduce(hcat, degs)
            @test oracle_count(polys, groups) == expected
            F = System(polys; variable_groups = groups)
            alg = TotalDegree()
            @test npaths(F, alg; seed = UInt32(0x51)) == expected
            result = solve(F, alg; executor = SerialExecutor(), seed = UInt32(0x51), show_progress = false)
            @test npaths(result) == expected
            @test nsolutions(result) == expected
            @test nsolutions(result) == expected
            @test all(s -> maximum(abs, evaluate(F, s)) < 1.0e-8, solutions(result))
        end
    end
end
