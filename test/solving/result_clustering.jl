using Test
using HomotopyContinuation
using HomotopyContinuation: InfNorm, npaths, orbit, path_number
using DynamicPolynomials: @polyvar
using Random: MersenneTwister

# Reference O(k²) clustering of successful endpoints: singular endpoints whose every
# coordinate differs by at most max(atol, rtol·max(|uᵢ|, |vᵢ|)) are joined, and so are
# two endpoints related by one of the given actions under the same rule. Components by
# depth-first search.
function brute_force_clusters(r, atol, rtol; actions = ())
    prs = path_results(r)
    # With zero tolerance no two distinct endpoints merge, so is_singular reads
    # each endpoint's own flag rather than a multiplicity from an earlier clustering.
    flagged = is_singular.(path_results(recluster(r; atol = 0.0, rtol = 0.0)))
    idx = findall(is_success, prs)
    sols = [solution(prs[i]) for i in idx]
    near(u, v) = all(abs.(u .- v) .<= max.(atol, rtol .* max.(abs.(u), abs.(v))))
    k = length(idx)
    adj = [Int[] for _ in 1:k]
    for j in 1:k, l in (j + 1):k
        geometric = (flagged[idx[j]] || flagged[idx[l]]) && near(sols[j], sols[l])
        orbit = any(
            act -> near(act(sols[j]), sols[l]) || near(act(sols[l]), sols[j]), actions,
        )
        if geometric || orbit
            push!(adj[j], l)
            push!(adj[l], j)
        end
    end
    seen = falses(k)
    comps = Vector{Vector{Int}}()
    for j in 1:k
        seen[j] && continue
        comp, stack = Int[], [j]
        seen[j] = true
        while !isempty(stack)
            v = pop!(stack)
            push!(comp, idx[v])
            for w in adj[v]
                seen[w] || (seen[w] = true; push!(stack, w))
            end
        end
        push!(comps, sort(comp))
    end
    return sort(comps)
end

# Clusters of `r` as sorted lists of path indices.
cluster_indices(r) = sort([sort(path_number.(path_results(r)[g])) for g in clusters(r)])
cluster_of(r, i) = only(filter(∋(i), clusters(r)))

@testset "public solution clustering" begin
    @testset "nearby regular roots stay separate under loose reclustering tolerance" begin
        @polyvar x
        F = System([(x - 1) * (x - 101 // 100)]; variables = [x])
        raw = solve(
            F,
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x51a7), show_progress = false,
        )

        @test nsolutions(raw) == 2
        @test count(is_success, path_results(raw)) == 2
        @test all(pr -> is_success(pr) && !is_singular(pr), path_results(raw))
        @test sort([real(solution(pr)[1]) for pr in path_results(raw)]) ≈ [1.0, 1.01] atol = 1.0e-8

        # The roots are much closer than this tolerance, but regular endpoints
        # are distinct solutions and must not be merged by geometric proximity.
        r = recluster(raw; atol = 0.1, rtol = 0.0)
        @test nsolutions(r) == 2
        @test sort(length.(clusters(r))) == [1, 1]
        @test all(==(1), multiplicity.(path_results(r)))
    end

    @testset "paths onto one regular root give one solution" begin
        @var x p
        F = System([x^2 - p]; parameters = [p])
        starts = [[1.0 + 0im], [1.0 + 0im], [1.0 + 1.0e-13im]]
        r = solve(F, Continuation(starts, [1.0] => [4.0]); show_progress = false)
        @test nsolutions(r) == 1
        @test solutions(r)[1] ≈ [2.0]
        @test statistics(r).coincident_paths == 2
        @test all(==(1), multiplicity.(path_results(r)))
        @test occursin("2 paths coincided", sprint(show, r))
    end

    @testset "regular roots closer than rtol stay distinct" begin
        # Continuation lands exactly on the roots 1 ± ε, with accuracy 0, so the merge
        # radius is the eps floor, while 2ε is below rtol = 1e-8.
        @var x p
        F = System([(x - 1)^2 - p^2]; parameters = [p])
        for ε in (1.0e-9, 1.0e-10)
            starts = [[1 + 1.1ε], [1 - 1.1ε]]
            r = solve(F, Continuation(starts, [1.1ε] => [ε]); show_progress = false)
            @test all(pr -> is_success(pr) && !is_singular(pr), path_results(r))
            @test nsolutions(r) == 2
            @test statistics(r).coincident_paths == 0
        end
    end

    @testset "recluster groups a symmetry orbit without changing root multiplicity" begin
        @polyvar x y
        F = System([x^2 - 1, y^2 - 1]; variables = [x, y])
        r = solve(
            F,
            TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x2c71), show_progress = false,
        )
        @test nsolutions(r) == 4
        @test sort(length.(clusters(r))) == [1, 1, 1, 1]

        swap(v) = [v[2], v[1]]
        rs = recluster(r; group_actions = swap)
        @test sort(length.(clusters(rs))) == [1, 1, 2]
        @test all(==(1), multiplicity.(path_results(rs)))

        paths = path_results(rs)
        i = findfirst(pr -> isapprox(solution(pr), ComplexF64[1, -1]; atol = 1.0e-8), paths)
        j = findfirst(pr -> isapprox(solution(pr), ComplexF64[-1, 1]; atol = 1.0e-8), paths)
        @test i !== nothing
        @test j !== nothing
        @test cluster_of(rs, i) == cluster_of(rs, j)
        @test length(cluster_of(rs, i)) == 2

        # Fixed points of the swap remain singleton clusters.
        k = findfirst(pr -> isapprox(solution(pr), ComplexF64[1, 1]; atol = 1.0e-8), paths)
        @test k !== nothing
        @test length(cluster_of(rs, k)) == 1

        # Reapplying the same public action is idempotent.
        twice = recluster(rs; group_actions = swap)
        @test sort(length.(clusters(twice))) == [1, 1, 2]
        @test all(==(1), multiplicity.(path_results(twice)))
    end

    # Exact Gaussian-integer roots of multiplicity mₖ·nₗ. Whatever the tracker
    # makes of them, the clusters over its endpoints must equal the brute-force
    # components at every tolerance.
    @testset "random multiple roots: reclustering matches brute force" begin
        @polyvar x y
        rng = MersenneTwister(0x1234)
        for trial in 1:6
            cs = [complex(3k, rand(rng, -2:2)) for k in 1:3]
            ds = [complex(rand(rng, -2:2), 3l) for l in 1:2]
            ms = rand(rng, 1:2, 3)
            ns = rand(rng, 1:2, 2)
            F = System(
                [
                    prod((x - cs[k])^ms[k] for k in 1:3),
                    prod((y - ds[l])^ns[l] for l in 1:2),
                ]
            )
            r = solve(
                F, Polyhedral(); executor = SerialExecutor(), seed = UInt32(trial), show_progress = false,
            )
            prs = path_results(r)
            @test npaths(r) == sum(ms) * sum(ns)
            @test count(is_success, prs) > 0
            for (atol, rtol) in (
                    (1.0e-14, sqrt(eps())), (1.0e-6, 0.0), (1.0e-10, 1.0e-8),
                    (1.0, 0.0), (4.0, 0.0), (0.0, 0.5),
                )
                rc = recluster(r; atol = atol, rtol = rtol)
                @test cluster_indices(rc) == brute_force_clusters(r, atol, rtol)
                for g in clusters(rc)
                    @test all(p -> multiplicity(p) == length(g), path_results(rc)[g])
                end
            end
        end
    end

    @testset "a regular path onto a singular root joins its cluster" begin
        @polyvar x y
        # (1, 1) is both a total-degree start point and the double root, so one
        # path never moves and is flagged singular while the other arrives
        # through the regular tracker without the flag.
        r = solve(System([(x - 1)^2, y - 1]), TotalDegree(); seed = UInt32(1), show_progress = false)
        @test count(is_success, path_results(r)) == 2
        @test sort(length.(clusters(r))) == [2]
        @test all(is_singular, path_results(r))
        @test nsolutions(r; singularity = Singularity.SINGULAR) == 1
        @test nsolutions(r) == 0
    end

    @testset "double root at x = 2 forms one cluster" begin
        @polyvar x y
        F = System([(x - 2)^2, y - 1])
        r = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(1), show_progress = false)
        @test all(p -> InfNorm()(solution(p), [2, 1]) < 1.0e-8, path_results(r))
        @test count(is_success, path_results(r)) == 2
        @test sort(length.(clusters(r))) == [2]
    end

    @testset "orbit clustering matches the brute-force reference" begin
        @polyvar x y
        # Double roots at the fourth roots of unity and a simple root at 3.
        rot(v) = im .* v
        F = System([(x^4 - 1)^2 * (x - 3)]; variables = [x])
        r = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x0b17), show_progress = false)
        @test nsolutions(r; singularity = Singularity.ANY) == 5
        ro = recluster(r; group_actions = rot)
        @test sort(length.(clusters(ro))) == [1, 8]
        # Grouping an orbit leaves each root's multiplicity untouched.
        @test sort(multiplicity.(path_results(ro))) == [1; fill(2, 8)]
        @test cluster_indices(ro) == brute_force_clusters(
            r, 1.0e-14, sqrt(eps()); actions = (rot,),
        )

        # [p(x), p(y)] is swap-symmetric; its roots are all pairs of roots of p.
        swap(v) = [v[2], v[1]]
        neg(v) = -v
        G = System([(x^2 - 1)^2 * (x - 2), (y^2 - 1)^2 * (y - 2)])
        rg = solve(G, TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x5a), show_progress = false)
        @test npaths(rg) == 25
        @test nsolutions(rg; singularity = Singularity.ANY) == 9
        for actions in ((swap,), (neg,), (swap, neg))
            rr = recluster(rg; group_actions = actions)
            @test cluster_indices(rr) == brute_force_clusters(
                    rg, 1.0e-6, 0.0; actions = actions,
                ) == cluster_indices(recluster(rg; group_actions = actions, atol = 1.0e-6, rtol = 0.0))
        end
        # Swap orbits of {±1, 2}²: 3 diagonal points and 3 off-diagonal pairs.
        @test length(clusters(recluster(rg; group_actions = swap))) == 6
    end

    @testset "many endpoints, singular and regular" begin
        @polyvar z[1:5]
        # 4·3·3·3·2 = 216 paths onto 108 roots of multiplicity 2 each.
        F = System([(z[1]^2 - 1)^2, z[2]^3 - 1, z[3]^3 - 1, z[4]^3 - 1, z[5]^2 - 1])
        r = solve(F, TotalDegree(); seed = UInt32(0x99), show_progress = false)
        @test npaths(r) == 216
        @test all(is_success, path_results(r))
        @test nsolutions(r; singularity = Singularity.ANY) == 108
        @test all(==(2), length.(clusters(r)))
        @test all(==(2), multiplicity.(path_results(r)))
        ω = cis(2π / 3)
        exact = vec(
            [
                ComplexF64[a, b, c, d, e] for a in (-1, 1), b in (1, ω, ω^2),
                    c in (1, ω, ω^2), d in (1, ω, ω^2), e in (-1, 1)
            ],
        )
        reps = solution.(results(r; singularity = Singularity.ANY))
        # Each exact root is represented exactly once.
        @test all(z -> count(v -> InfNorm()(v, z) < 1.0e-6, reps) == 1, exact)
    end

    @testset "clusters partition the successful paths by index" begin
        @polyvar x
        F = System([(x - 1)^3 * (x + 2)]; variables = [x])
        r = solve(F, TotalDegree(); executor = SerialExecutor(), seed = UInt32(0x1111), show_progress = false)
        prs = path_results(r)
        groups = clusters(r)
        @test sort(reduce(vcat, groups)) == findall(is_success, prs)
        @test sort(length.(groups)) == [1, 3]
        @test prs[first.(groups)] == results(r; singularity = Singularity.ANY)
        @test all(g -> all(i -> solution(prs[i]) ≈ solution(prs[first(g)]), g), groups)
    end
end
