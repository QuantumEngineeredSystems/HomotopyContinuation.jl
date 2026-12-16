using Test
using Random: MersenneTwister
using Serialization: Serialization
using HomotopyContinuation
using HomotopyContinuation: Affine, CompileMode, Projective, VariableGroup, degrees,
    fix_parameters, npaths
using HomotopyContinuationCore: projective_groups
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
        G = fix_parameters(System([u, v]) ∘ inner, [0.0])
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

    @testset "underdetermined shapes reject, while Polyhedral and slice support groups" begin
        @polyvar x y v w
        underdetermined = System([x * y - 2v * w]; variable_groups = [[x, v], [y, w]])
        @test_throws ArgumentError run_td(underdetermined, 1)
        @test_throws "one affine chart per projective variable group" run_td(underdetermined, 1)

        F = System([x * y - 2v * w, x^2 - 4v^2]; variable_groups = [[x, v], [y, w]])
        reference = run_td(F, 5)
        poly_res = solve(
            F, Polyhedral(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test nsolutions(poly_res) == 2
        @test same_group_points(solutions(poly_res), solutions(reference), [[1, 2], [3, 4]])

        # A subspace whose rows mix projective groups breaks scaling, leaving an affine slice.
        L = AffineSubspace(
            randn(MersenneTwister(0x07), ComplexF64, 2, 4), zeros(ComplexF64, 2),
        )
        @test isempty(HomotopyContinuation.chart(slice(F, L)))

        # A linear row inside one projective group preserves both projective charts.
        F_one = System([x * y - 2v * w]; variable_groups = [Projective([x, v]), Projective([y, w])])
        L_compat = AffineSubspace(ComplexF64[1 -2 0 0], ComplexF64[0])
        S_compat = slice(F_one, L_compat; seed = 3)
        @test length(HomotopyContinuation.chart(S_compat)) == 2
        @test size(System(S_compat)) == (4, 4)
        for alg in (TotalDegree(), Polyhedral())
            r = solve(S_compat, alg; executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
            @test nsolutions(r) == 1
            s = only(solutions(r))
            @test maximum(abs, evaluate(System(S_compat), s)) < 1.0e-9
            @test abs(s[1] - 2s[2]) < 1.0e-9
            @test abs(s[3] - s[4]) < 1.0e-9
        end

        @test_throws "positive-dimensional" solve(
            slice(F_one, AffineSubspace(zeros(ComplexF64, 0, 4), ComplexF64[])),
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )

        projective = System([x^2 + y^2 - v^2, x * y - v^2]; variable_groups = [[x, y, v]])
        @test nsolutions(
            solve(projective, Polyhedral(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
        ) == 4
    end

    @testset "explicit Projective and Affine variable groups" begin
        @polyvar v1 v2 v3 λ

        g_proj = Projective([v1, v2])
        g_aff = Affine([λ])
        @test g_proj isa VariableGroup
        @test g_aff isa VariableGroup
        @test variables(g_proj) == Expression.([v1, v2])
        @test variables(g_aff) == Expression.([λ])
        @test g_proj == Projective([v1, v2])
        @test g_proj != Affine([v1, v2])
        @test sprint(show, g_proj) == "Projective([v1, v2])"
        @test sprint(show, g_aff) == "Affine([λ])"

        # Validation of group constructors and System construction.
        @test_throws ArgumentError Projective([v1])
        @test_throws ArgumentError Affine(Expression[])
        @test_throws ArgumentError System(
            [v1^2 - v2^2, λ - 1]; variable_groups = Any[Projective([v1, v2]), [λ]],
        )
        @test_throws ArgumentError System(
            [v1^2 + v2 - 1, λ - 1]; variable_groups = [Projective([v1, v2]), Affine([λ])],
        )

        # Explicit Affine overrides homogeneity inference: a homogeneous linear system
        # has no solution in ℙ¹, but has the nonsingular affine solution [0, 0].
        hom_affine = System([v1 - 2v2, v1 + v2]; variable_groups = [Affine([v1, v2])])
        @test variable_groups(hom_affine) == [[1, 2]]
        @test isempty(projective_groups(hom_affine))
        @test !HomotopyContinuation.is_homogeneous(hom_affine)
        r_aff = solve(
            hom_affine, TotalDegree();
            executor = SerialExecutor(), seed = UInt32(1), show_progress = false,
        )
        @test nsolutions(r_aff) == 1
        @test maximum(abs, only(solutions(r_aff))) < 1.0e-10

        # Mixed ℙ¹ × ℂ¹ eigenvalue problem A v = λ v.
        A = ComplexF64[2 1; 1 3]
        eig_eqs = [A[1, 1] * v1 + A[1, 2] * v2 - λ * v1, A[2, 1] * v1 + A[2, 2] * v2 - λ * v2]
        F_eig = System(eig_eqs; variable_groups = [Projective([v1, v2]), Affine([λ])])
        @test variable_groups(F_eig) == [[1, 2], [3]]
        @test projective_groups(F_eig) == [[1, 2]]
        @test !HomotopyContinuation.is_homogeneous(F_eig)
        @test npaths(F_eig, TotalDegree()) == 2

        expected_eigs = sort([0.5 * (5 - sqrt(5)), 0.5 * (5 + sqrt(5))])
        for alg in (TotalDegree(), Polyhedral())
            r = solve(F_eig, alg; executor = SerialExecutor(), seed = UInt32(11), show_progress = false)
            @test nsolutions(r) == 2
            λs = sort(real.(last.(solutions(r))))
            @test λs ≈ expected_eigs atol = 1.0e-9
            for s in solutions(r)
                @test maximum(abs, evaluate(F_eig, s)) < 1.0e-9
            end
            @test length(real_solutions(r)) == 2
        end

        # 3x3 eigenvalue problem in ℙ² × ℂ¹: exact 3 paths under TotalDegree.
        A3 = [2.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 4.0]
        vvec = [v1, v2, v3]
        F_eig3 = System(
            A3 * vvec - λ * vvec; variable_groups = [Projective([v1, v2, v3]), Affine([λ])],
        )
        @test npaths(F_eig3, TotalDegree()) == 3
        r3 = solve(
            F_eig3, TotalDegree();
            executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )
        @test nsolutions(r3) == 3
        @test length(real_solutions(r3)) == 3
        @test sort(real.(last.(solutions(r3)))) ≈ [3 - sqrt(3), 3.0, 3 + sqrt(3)] atol = 1.0e-9

        # Realness checks both projective and affine groups.
        F_rot = System(
            [-v2 - λ * v1, v1 - λ * v2]; variable_groups = [Projective([v1, v2]), Affine([λ])],
        )
        r_rot = solve(
            F_rot, TotalDegree(); executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test nsolutions(r_rot) == 2
        @test isempty(real_solutions(r_rot))

        # Real eigenvalues (1, 2) with one real eigenvector [1, 0] and one complex [im, 1].
        F_half_real = System(
            [v1 + im * v2 - λ * v1, 2v2 - λ * v2];
            variable_groups = [Projective([v1, v2]), Affine([λ])],
        )
        r_half = solve(
            F_half_real, TotalDegree();
            executor = SerialExecutor(), seed = UInt32(4), show_progress = false,
        )
        @test nsolutions(r_half) == 2
        @test length(real_solutions(r_half)) == 1
        @test only(real_solutions(r_half))[3] ≈ 1.0 atol = 1.0e-9

        # Start-target continuation in ℙ¹ × ℂ¹.
        G_eig = System(
            [v1 - λ * v1, 4v2 - λ * v2]; variable_groups = [Projective([v1, v2]), Affine([λ])],
        )
        starts_eig = [ComplexF64[1, 0, 1], ComplexF64[0, 1, 4]]
        r_cont = solve(
            F_eig, Continuation(starts_eig, G_eig);
            executor = SerialExecutor(), seed = UInt32(5), show_progress = false,
        )
        @test nsolutions(r_cont) == 2
        @test sort(real.(last.(solutions(r_cont)))) ≈ expected_eigs atol = 1.0e-9

        # Parameter continuation, ParameterSweep, fix_parameters, and Monodromy on ℙ¹ × ℂ¹.
        @polyvar a11 a12 a21 a22
        F_param = System(
            [a11 * v1 + a12 * v2 - λ * v1, a21 * v1 + a22 * v2 - λ * v2];
            parameters = [a11, a12, a21, a22],
            variable_groups = [Projective([v1, v2]), Affine([λ])],
        )
        p_diag = ComplexF64[1, 0, 0, 4]
        p_sym = ComplexF64[2, 1, 1, 3]
        p_other = ComplexF64[5, 2, 2, 1]

        F_fixed = fix_parameters(F_param, p_sym)
        @test variable_groups(F_fixed) == [[1, 2], [3]]
        @test projective_groups(F_fixed) == [[1, 2]]
        @test nsolutions(
            solve(F_fixed, TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false),
        ) == 2

        r_pcont = solve(
            F_param, Continuation(starts_eig, p_diag => p_sym);
            executor = SerialExecutor(), seed = UInt32(6), show_progress = false,
        )
        @test nsolutions(r_pcont) == 2
        @test sort(real.(last.(solutions(r_pcont)))) ≈ expected_eigs atol = 1.0e-9

        sweep_res = solve(
            F_param, ParameterSweep(starts_eig, p_diag => [p_sym, p_other]);
            executor = SerialExecutor(), seed = UInt32(7), show_progress = false,
        )
        @test length(sweep_res) == 2
        @test sort(real.(last.(solutions(first(sweep_res[1]))))) ≈ expected_eigs atol = 1.0e-9
        @test sort(real.(last.(solutions(first(sweep_res[2]))))) ≈ sort([3 - sqrt(8), 3 + sqrt(8)]) atol = 1.0e-9

        r_mono = solve(
            F_param, Monodromy([starts_eig[1]], p_diag; target_solutions_count = 2);
            executor = SerialExecutor(), seed = UInt32(8), show_progress = false,
        )
        @test nsolutions(r_mono) == 2
        @test length(HomotopyContinuation.chart(r_mono)) == 1
        @test sort(real.(last.(solutions(r_mono)))) ≈ [1.0, 4.0] atol = 1.0e-9

        # Subspace continuation on the affine coordinate of a mixed ℙ² × ℂ¹ system.
        F_sub = System(
            [v1 + λ * v2 - v3, v2 + 2λ * v3 - v1];
            variable_groups = [Projective([v1, v2, v3]), Affine([λ])],
        )
        L₁ = AffineSubspace(ComplexF64[0 0 0 1], ComplexF64[1])
        L₀ = AffineSubspace(ComplexF64[0 0 0 1], ComplexF64[2])
        S₁ = slice(F_sub, L₁; seed = 9)
        @test length(HomotopyContinuation.chart(S₁)) == 1
        starts_sub = solutions(
            solve(S₁, TotalDegree(); executor = SerialExecutor(), seed = UInt32(9), show_progress = false),
        )
        @test length(starts_sub) == 1
        r_sub = solve(
            F_sub, Continuation(starts_sub, L₁ => L₀);
            executor = SerialExecutor(), seed = UInt32(10), show_progress = false,
        )
        @test nsolutions(r_sub) == 1
        s_sub = only(solutions(r_sub))
        @test s_sub[4] ≈ 2.0 atol = 1.0e-9
        @test maximum(abs, evaluate(F_sub, s_sub)) < 1.0e-9

        # Subspace compatibility is basis-independent: rotating compatible constraints
        # (`v1 = 0`, `λ = 1`) into mixed rows still preserves the projective group.
        L_rot = AffineSubspace(ComplexF64[1 0 0 1; 1 0 0 -1], ComplexF64[1, -1])
        @test length(HomotopyContinuation.chart(slice(F_sub, L_rot; seed = 9))) == 1

        # Non-polynomial homogeneous system with explicit Projective group.
        @var u1 u2 μ c
        F_nonpoly = System(
            [sin(u1 / u2) - μ, u1 - c * u2];
            parameters = [c],
            variable_groups = [Projective([u1, u2]), Affine([μ])],
        )
        @test projective_groups(F_nonpoly) == [[1, 2]]
        r_np = solve(
            F_nonpoly, Continuation([ComplexF64[1.0, 1.0, sin(1.0)]], [1.0] => [2.0]);
            executor = SerialExecutor(), seed = UInt32(12), show_progress = false,
        )
        @test nsolutions(r_np) == 1
        s_np = only(solutions(r_np))
        @test s_np[1] / s_np[2] ≈ 2.0 atol = 1.0e-9
        @test s_np[3] ≈ sin(2.0) atol = 1.0e-9

        # Serialization preserves projective_groups and variable_groups.
        buf = IOBuffer()
        Serialization.serialize(buf, F_eig)
        seekstart(buf)
        F_rt = Serialization.deserialize(buf)
        @test variable_groups(F_rt) == [[1, 2], [3]]
        @test projective_groups(F_rt) == [[1, 2]]
        r_rt = solve(
            F_rt, TotalDegree(); executor = SerialExecutor(), seed = UInt32(11), show_progress = false,
        )
        @test nsolutions(r_rt) == 2
        @test sort(real.(last.(solutions(r_rt)))) ≈ expected_eigs atol = 1.0e-9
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
            @test all(s -> maximum(abs, evaluate(F, s)) < 1.0e-8, solutions(result))
        end
    end

    @testset "multi-homogeneous solve with solutions on coordinate hyperplanes" begin
        @polyvar x1 x2 y1 y2
        F = System(
            [x1 * (y1 - 3), (x2 - 2) * (y2 - 5), x1 + y1 - 1, x2 + y2 - 2];
            variable_groups = [[x1, x2], [y1, y2]],
        )
        res = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x17), show_progress = false)
        sols = solutions(res)
        @test !isempty(sols)
        @test any(s -> maximum(abs, s .- ComplexF64[0, 2, 1, 0]) < 1.0e-8, sols)
        @test all(s -> maximum(abs, evaluate(F, s)) < 1.0e-8, sols)
    end
end
