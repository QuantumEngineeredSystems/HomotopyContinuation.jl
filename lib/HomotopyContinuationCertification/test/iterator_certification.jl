using Test
using Random: Random
using Arblib: Arblib
using PolyhedralHomotopy: Polyhedral
using HomotopyContinuationCore:
    @var, System, SerialExecutor, ThreadedExecutor, fix_parameters, init,
    restrict, selection, is_success, solve, solutions, real_solutions, nsolutions,
    clusters, statistics, slice, rand_subspace,
    ParameterHomotopy, select_paths, Continuation, solution, is_singular
using HomotopyContinuationCertification:
    IteratorCertification, IteratorCertificationResult, BSPPartition,
    Certification, certify, bsp,
    certificates, certificate_index, enclosure

# ─────────────────────────────────────────────────────────────────────────────
# Certification of a `ResultIterator`: the solutions are filed into a binary
# partition of one coordinate's real line and certified one leaf at a time, so
# the certificates are never all held at once.
# ─────────────────────────────────────────────────────────────────────────────

# Options with the progress meter silenced.
quiet(;
    leaf_size_bound::Int = 50_000,
    coordinate::Int = 1,
    boundaries::AbstractVector{<:Real} = -100:0.1:100,
    max_depth::Int = 500,
    certify_oversized_leaves::Bool = false,
) = IteratorCertification(;
    leaf_size_bound, coordinate, boundaries, max_depth, certify_oversized_leaves,
)

@testset "iterator certification draws no randomness" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    ri = init(F; executor = SerialExecutor(), seed = 0x17, show_progress = false)
    Random.seed!(0x5eed)
    before = copy(Random.default_rng())
    res = certify(F, ri, quiet(; boundaries = -3:3))
    @test Random.default_rng() == before
    @test nsolutions(res) == 2
end

@testset "iterator certification: parameter-free" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    ri = init(F; show_progress = false)

    res = certify(F, ri, quiet(; leaf_size_bound = 2, boundaries = -3:3))

    @test res isa IteratorCertificationResult
    @test bsp(res) isa BSPPartition
    @test statistics(res).certified == 2
    @test nsolutions(res) == 2
    @test statistics(res).uncertified == 0
    @test statistics(res).duplicates == 0
    @test nsolutions(res; only_real = true) == 2
    @test keys(statistics(res)) == (
        :candidates, :certified, :uncertified, :duplicates, :tracked, :start_solutions,
        :leaves, :max_leaf_size, :oversized_leaves, :unsplittable_leaves, :leaf_splits,
    )
    @test sort(real_solutions(res)) ≈ [[-1.0, 1.0], [1.0, 1.0]]
    @test sort(map(s -> real.(s), solutions(res; only_real = true))) ≈
        [[-1.0, 1.0], [1.0, 1.0]]
    @test statistics(res).start_solutions == 2
    @test statistics(res).candidates == 2
    @test statistics(res).tracked >= length(ri)
    # -3:3 cuts the line into eight leaves, but the roots are x = ±1, which lie
    # on two of the cuts: each enclosure straddles one, and the two leaves
    # sharing it merge.
    @test statistics(res).leaves == 6
    @test statistics(res).max_leaf_size == 1
    @test statistics(res).leaf_splits == 0
    @test statistics(res).oversized_leaves == 0
    @test statistics(res).unsplittable_leaves == 0
end

# Two conics sharing a factor: 7 paths by polyhedral, 3 solutions.
@var x y a[1:6]
PARAMETRIC = System(
    [
        (a[1] * x^2 + a[2] * y) * (a[3] * x + a[4] * y) + 1,
        (a[1] * x^2 + a[2] * y) * (a[5] * x + a[6] * y) + 1,
    ];
    variables = [x, y], parameters = a,
)
PARAMS = [0.257, -0.139, -1.73, -0.199, 1.79, -1.32]

@testset "iterator certification: parametric" begin
    ri = init(fix_parameters(PARAMETRIC, PARAMS), Polyhedral(); show_progress = false)
    # Certified against the parametric system at an enclosure of `PARAMS`, which
    # is a stronger statement than certifying the substituted system.
    res = certify(PARAMETRIC, ri, PARAMS, quiet())

    @test statistics(res).start_solutions == 7
    @test statistics(res).tracked >= length(ri)
    @test statistics(res).candidates == 3
    @test statistics(res).certified == 3
    @test nsolutions(res) == 3
end

@testset "iterator certification: restricted iterator" begin
    ri = init(fix_parameters(PARAMETRIC, PARAMS), Polyhedral(); show_progress = false)
    finite = restrict(ri, select_paths(is_success, ri))
    res = certify(
        PARAMETRIC, finite, PARAMS,
        quiet(; coordinate = 2, certify_oversized_leaves = true),
    )

    @test statistics(res).start_solutions == 7
    @test statistics(res).tracked >= length(finite)
    @test statistics(res).candidates == 3
    @test statistics(res).certified == 3
    @test nsolutions(res) == 3
end

@testset "iterator certification: lazily filtered iterator" begin
    ri = init(fix_parameters(PARAMETRIC, PARAMS), Polyhedral(); show_progress = false)
    res = certify(
        PARAMETRIC, Iterators.filter(is_success, ri), PARAMS, quiet(),
    )

    @test statistics(res).candidates == 3
    @test nsolutions(res) == 3
    # A predicate no path passes leaves nothing to certify.
    none = certify(PARAMETRIC, Iterators.filter(Returns(false), ri), PARAMS, quiet())
    @test statistics(none).candidates == 0
    @test statistics(none).certified == 0
    @test nsolutions(none) == 0
    @test statistics(none).tracked == 7
end

@testset "iterator certification takes nonsingular endpoints by default" begin
    # Two paths end at the double root x = 0 and one at x = 1.
    @var x y
    F = System([x^2 * (x - 1), y - 1]; variables = [x, y])
    ri = init(F; executor = SerialExecutor(), seed = 0x5a, show_progress = false)
    @test count(is_singular, ri) == 2

    res = certify(F, ri, quiet(; boundaries = -3:3))
    @test statistics(res).candidates == 1
    @test statistics(res).uncertified == 0
    @test solutions(res) ≈ [[1.0, 1.0]]

    # A filter's predicate replaces the default.
    singular = certify(F, Iterators.filter(is_singular, ri), quiet(; boundaries = -3:3))
    @test statistics(singular).candidates == 2
    @test nsolutions(singular) == 0
end

@testset "iterator certification: iterator as start solutions" begin
    @var u v p
    F = System([v - u^2 + p, v - u^3 - p]; variables = [u, v], parameters = [p])

    first_iter = init(F, Continuation([[1, 1], [-1, 1]], [0] => [-1]); show_progress = false)
    starts = [solution(p) for p in first_iter if is_success(p) && !is_singular(p)]
    second_iter = init(F, Continuation(starts, [-1] => [-2]); show_progress = false)

    res = certify(F, second_iter, [-2], quiet(; max_depth = 0))
    results = collect(second_iter)
    nsuccess = count(r -> is_success(r) && !is_singular(r), results)

    @test statistics(res).start_solutions == length(starts)
    @test statistics(res).tracked >= length(results)
    @test statistics(res).candidates == nsuccess
    @test nsolutions(res) == statistics(res).certified
    @test statistics(res).certified <= nsuccess
    # `max_depth = 0` forbids every split.
    @test statistics(res).leaf_splits == 0
end

@testset "iterator certification: certificates and clusters by path" begin
    # Three paths of `x^2 = p, y = 1` from p = 1 to p = 4: the first two start at one
    # point and end at one solution.
    @var x y p
    F = System([x^2 - p, y - 1]; variables = [x, y], parameters = [p])
    ri = init(F, Continuation([[1, 1], [1, 1], [-1, 1]], [1] => [4]); show_progress = false)
    res = certify(F, ri, [4], quiet(; boundaries = -3:3))

    @test clusters(res) == [[1, 2], [3]]
    cs = certificates(res)
    @test certificate_index.(cs) == [1, 3]
    @test solution.(cs) == solutions(res)
    @test sort(real.(first.(solutions(res)))) ≈ [-2.0, 2.0]
    @test statistics(res).duplicates == 1
end

@testset "iterator certification: subspace-move iterator" begin
    # The endpoints of a subspace move are ambient, so what is certified is the
    # sliced system they solve. Covers the third kind of solve cache a
    # `ResultIterator` can carry.
    @var x y
    F = System([x^2 + y^2 - 4]; variables = [x, y])
    L₀ = rand_subspace(2; codim = 1)
    L₁ = rand_subspace(2; codim = 1)
    ri = init(F, Continuation(solutions(solve(slice(F, L₀))), L₀ => L₁); show_progress = false)

    res = certify(System(slice(F, L₁)), ri, quiet())

    @test statistics(res).certified == 2
    @test nsolutions(res) == 2
end

@testset "iterator certification: leaf splitting" begin
    # One leaf holding everything, and a bound of one, so the partition has to be
    # refined until every solution is separated.
    @var x y
    F = System([x^2 + y^2 - 4, x * y - 1]; variables = [x, y])
    ri = init(F; show_progress = false)
    res = certify(
        F, ri,
        quiet(; leaf_size_bound = 1, boundaries = Float64[]),
    )

    @test statistics(res).certified == 4
    @test nsolutions(res) == 4
    @test statistics(res).leaf_splits == 3
    @test statistics(res).max_leaf_size == 1
    @test statistics(res).oversized_leaves == 0
    @test statistics(res).unsplittable_leaves == 0
    @test statistics(res).leaves == 4
    # Refinement re-tracks nothing: one pass places the four solutions, and one
    # pass per terminal leaf certifies it.
    @test statistics(res).tracked == 8
end

@testset "iterator certification: split balance and pass count" begin
    # 25 solutions in one leaf with a bound of 3. A cut that peels one enclosure
    # off at a time would leave ~22 leaves and pay a pass for each; balanced cuts
    # leave ~9, and refinement pays no pass at all. The bound below is what
    # separates the two: linear against quadratic in the solution count.
    @var x y
    F = System(
        [x^5 + 2y^5 + x^2 * y - 3, 2x^5 - y^5 + x * y^2 + 1]; variables = [x, y],
    )
    ri = init(F; show_progress = false)
    res = certify(
        F, ri, quiet(; leaf_size_bound = 3, boundaries = Float64[]),
    )

    @test statistics(res).certified == 25
    @test nsolutions(res) == 25
    @test statistics(res).max_leaf_size <= 3
    @test statistics(res).oversized_leaves == 0
    # One pass places all 25, then each terminal leaf is tracked once more.
    @test statistics(res).tracked == 50
    # A balanced cut splits by count, so the tree stays shallow: 25 enclosures at
    # 3 per leaf need at most a handful of leaves, not one per solution.
    @test statistics(res).leaves <= 12
end

@testset "iterator certification: merged leaves" begin
    # Every root lies on a cut, so each enclosure straddles one and the whole
    # partition collapses into a single leaf holding all three. Refining that
    # leaf then has to work from a merged, unordered entry list.
    @var x y
    F = System([x^3 - x, y - 1]; variables = [x, y])
    res = certify(
        F, init(F; show_progress = false),
        quiet(; leaf_size_bound = 1, boundaries = -1:1),
    )

    @test statistics(res).certified == 3
    @test nsolutions(res) == 3
    @test statistics(res).leaves == 3
    @test statistics(res).leaf_splits == 2
    @test statistics(res).max_leaf_size == 1
    @test statistics(res).oversized_leaves == 0
end

@testset "iterator certification: an enclosure ending on a cut merges" begin
    # A leaf owns its lower cut only, so an enclosure ending right on a cut merges
    # the two adjacent leaves into one, whereas one starting on a cut stays in the
    # upper leaf.
    @var x y
    F = System([x^2 - 2, y - 1]; variables = [x, y])
    ri = init(F; executor = SerialExecutor(), seed = 0x17, show_progress = false)
    base = certify(F, ri, quiet(; leaf_size_bound = 2))
    a, b = Arblib.Arf(; prec = 53), Arblib.Arf(; prec = 53)
    function real_bounds(c)
        Arblib.get_interval!(a, b, Arblib.realref(Arblib.ref(enclosure(c), 1, 1)); prec = 53)
        return (lo = Arblib.get_d(a, RoundDown), hi = Arblib.get_d(b, RoundUp))
    end
    pos = only(filter(c -> real_bounds(c).lo > 0, certificates(base)))
    re = real_bounds(pos)
    @test re.lo < re.hi

    # Cut at the upper endpoint: the enclosure ends on the cut and merges both leaves.
    merged = certify(F, ri, quiet(; leaf_size_bound = 2, boundaries = [re.hi]))
    @test nsolutions(merged) == 2
    @test statistics(merged).certified == 2
    @test length(bsp(merged)) == 1
    leaf = only(bsp(merged))
    @test leaf.lo == -Inf && leaf.hi == Inf

    # Cut at the lower endpoint: the enclosure starts on the cut and does not merge.
    kept = certify(F, ri, quiet(; leaf_size_bound = 2, boundaries = [re.lo]))
    @test nsolutions(kept) == 2
    @test statistics(kept).certified == 2
    @test length(bsp(kept)) == 2
end

@testset "iterator certification: threaded agrees with serial" begin
    @var x y
    F = System([x^2 + y^2 - 4, x * y - 1]; variables = [x, y])
    alg = quiet(; leaf_size_bound = 1, boundaries = Float64[])
    # One seed for both iterators: which solution the iterator yields first is what
    # picks the split points.
    iterator(executor) = init(F; executor, seed = 0x21, show_progress = false)

    serial = certify(F, iterator(SerialExecutor()), alg)
    threaded = certify(F, iterator(ThreadedExecutor(; ntasks = min(4, Threads.nthreads()))), alg)

    for f in (statistics, solutions)
        @test f(serial) == f(threaded)
    end
end

@testset "iterator certification: caller's homotopy stays on one task" begin
    # A cache built around a caller's homotopy cannot hand out independent
    # workers, so this route tracks serially whatever `exec` asks for. Certifying
    # it on several tasks would otherwise share one evaluator's tapes.
    @var x y a
    # At a = 1 the roots are (±1, 0); at a = 4 they are (±2, ±3/2), separated in
    # the first coordinate.
    F = System([x^2 - a, x * y - a + 1]; variables = [x, y], parameters = [a])
    H = ParameterHomotopy(F, [1.0] => [4.0])
    G = fix_parameters(F, [4.0])
    alg = quiet(; leaf_size_bound = 1, boundaries = Float64[])
    starts = Continuation([[1.0, 0.0], [-1.0, 0.0]])

    serial = certify(G, init(H, starts; executor = SerialExecutor(), show_progress = false), alg)
    threaded = certify(
        G, init(H, starts; executor = ThreadedExecutor(; ntasks = 4), show_progress = false), alg,
    )

    @test statistics(serial).certified == 2
    @test nsolutions(serial) == nsolutions(threaded)
    for key in (:certified, :tracked, :leaves, :max_leaf_size)
        @test statistics(serial)[key] == statistics(threaded)[key]
    end
end

@testset "iterator certification: oversized leaves" begin
    @var x y
    F = System([x^2 + y^2 - 4, x * y - 1]; variables = [x, y])
    ri = init(F; show_progress = false)
    # No depth to split with, so the single leaf stays oversized. It is reported
    # either way, and only certified when asked for. Leaving it out of the distinct
    # counts is warned about: the count is otherwise a silent undercount.
    skipped = @test_logs (:warn,) match_mode = :any certify(
        F, ri,
        quiet(; leaf_size_bound = 1, boundaries = Float64[], max_depth = 0),
    )
    @test statistics(skipped).oversized_leaves == 1
    @test statistics(skipped).max_leaf_size == 4
    @test statistics(skipped).certified == 4
    @test nsolutions(skipped) == 0

    certified = certify(
        F, ri,
        quiet(;
            leaf_size_bound = 1, boundaries = Float64[], max_depth = 0,
            certify_oversized_leaves = true,
        ),
    )
    @test statistics(certified).oversized_leaves == 1
    @test nsolutions(certified) == 4
end

@testset "iterator certification: an ε below half an ulp still separates" begin
    # `hi + 1e-20 == hi` near 1, which put the cut on an enclosure.
    @var x y
    F = System([(x - 1) * (x - 2) * (x - 3), y - 1]; variables = [x, y])
    ri = init(F; executor = SerialExecutor(), seed = 0x17, show_progress = false)
    alg = IteratorCertification(; leaf_size_bound = 1, boundaries = [0.0], ε = 1.0e-20)
    @test nsolutions(certify(F, ri, alg; show_progress = false)) == 3
end

@testset "iterator certification: option and input errors" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    ri = init(F; show_progress = false)

    @test_throws ArgumentError IteratorCertification(; max_precision = 52)
    @test_throws ArgumentError IteratorCertification(; leaf_size_bound = 0)
    @test_throws ArgumentError IteratorCertification(; coordinate = 0)
    @test_throws ArgumentError IteratorCertification(; ε = 0.0)
    @test_throws ArgumentError IteratorCertification(; ε = Inf)
    @test_throws ArgumentError IteratorCertification(; max_depth = -1)
    @test_throws ArgumentError IteratorCertification(; boundaries = [0.0, Inf])
    # A coordinate the system does not have is only knowable here.
    @test_throws ArgumentError certify(F, ri, quiet(; coordinate = 3))
    # An overdetermined system cannot be certified.
    G = System([x^2 - 1, y - 1, x + y - 2]; variables = [x, y])
    @test_throws ArgumentError certify(G, ri, quiet())
    # A filter nest has to bottom out at a `ResultIterator`, at any depth.
    @test_throws ArgumentError certify(
        F, Iterators.filter(is_success, [1, 2]), quiet(),
    )
    @test_throws ArgumentError certify(
        F, Iterators.filter(is_success, Iterators.filter(is_success, [1, 2])),
        quiet(),
    )
    # The eager algorithm would hold every certificate at once, which is the one
    # thing this route exists to avoid.
    @test_throws ArgumentError certify(F, ri, ComplexF64[], Certification())
    @test_throws ArgumentError certify(F, ri, Certification())
    @test_throws ArgumentError certify(F, Iterators.filter(is_success, ri), Certification())
end

@testset "iterator certification: progress meter" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    res = redirect_stdout(devnull) do
        certify(
            F, init(F; show_progress = false),
            IteratorCertification(; boundaries = -3:3),
        )
    end
    @test nsolutions(res) == 2
end

@testset "iterator certification: show" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    res = certify(F, init(F; show_progress = false), quiet(; boundaries = -3:3))

    @test occursin("2 distinct certified", sprint(show, res))
    plain = sprint((io, r) -> show(io, MIME("text/plain"), r), res)
    @test occursin("IteratorCertificationResult", plain)
    @test occursin("2 distinct certified solutions (2 real)", plain)
    @test occursin("BSPPartition", sprint(show, bsp(res)))
    plain_bsp = sprint((io, b) -> show(io, MIME("text/plain"), b), bsp(res))
    @test occursin("BSPPartition", plain_bsp)
    @test occursin("=> 1", plain_bsp)
end

@testset "iterator certification: partition accessors" begin
    @var x y
    F = System([x^2 - 1, y - 1]; variables = [x, y])
    res = certify(F, init(F; show_progress = false), quiet(; boundaries = -3:3))
    partition = bsp(res)

    @test length(partition) == statistics(res).leaves
    ls = collect(partition)
    @test length(ls) == statistics(res).leaves
    @test eltype(ls) == eltype(BSPPartition)
    # The leaves tile the line in increasing order, from -Inf to Inf.
    @test first(ls).lo == -Inf
    @test last(ls).hi == Inf
    @test all(ls[i].hi == ls[i + 1].lo for i in 1:(length(ls) - 1))
    @test sum(leaf -> leaf.nenclosures, ls) == statistics(res).certified
    @test count(leaf -> leaf.unsplittable, ls) == statistics(res).unsplittable_leaves
end

@testset "iterator certification: refines undecided overlap in a leaf (#284)" begin
    @var x y
    # Close roots (1e-10 apart) fall in one leaf; refining separates them like `certify`.
    F = System([(x - 1) * (x - 1 - 1 // 10^10), y - 1]; variables = [x, y])
    ri = init(F; seed = UInt32(1), show_progress = false)
    res_iter = certify(F, ri, quiet(; boundaries = Float64[], leaf_size_bound = 10))
    res_dir = certify(F, solve(F; seed = UInt32(1), show_progress = false); show_progress = false)
    @test nsolutions(res_iter) == 2
    @test nsolutions(res_iter) == nsolutions(res_dir)
    @test statistics(res_iter).certified == 2
end
