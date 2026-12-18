using Test, Random
using LinearAlgebra
using HomotopyContinuation
using HomotopyContinuation: UniquePoints, add_point!, orbit, search_in_radius,
    InfNorm, EuclideanNorm, satisfies_triangle_inequality

struct SquaredDistance end
(::SquaredDistance)(x, y) = sum(abs2, x .- y)
# Declares the triangle inequality it violates, so the tree prunes.
struct ClaimedMetric end
(::ClaimedMetric)(x, y) = sum(abs2, x .- y)
HomotopyContinuation.satisfies_triangle_inequality(::ClaimedMetric) = true

@testset "UniquePoints" begin
    Random.seed!(0x75b1)
    data = [randn(ComplexF64, 12) for i in 1:10_000]
    up = UniquePoints(12)
    add_point!.(up, data, 1:length(data), 1.0e-8)
    @test length(up) == 10_000
    # re-adding the same points does not grow the structure
    add_point!.(up, data, 1:length(data), 1.0e-8)
    @test length(up) == 10_000

    # Group actions
    x = randn(ComplexF64, 4)
    permutation1(x) = [x[2]; x[1]; x[3]; x[4]]
    permutation2(x) = [x[1]; x[2]; x[4]; x[3]]
    X = orbit(x; group_actions = (permutation1, permutation2))
    @test length(X) == 4

    # one group action: the orbit splits into 2 classes
    up1 = UniquePoints(4; group_actions = permutation1)
    add_point!.(up1, X, 1:length(X), 1.0e-5)
    @test length(up1) == 2

    # both group actions: everything is one class
    up2 = UniquePoints(4; group_actions = (permutation1, permutation2))
    add_point!.(up2, X, 1:4, 1.0e-5)
    @test length(up2) == 1

    # group action identifying scalar multiples by roots of unity
    xr = randn(4)
    Y = [im .* xr, xr, randn(ComplexF64, 4)]
    up3 = UniquePoints(4; group_actions = x -> im .* x)
    add_point!.(up3, Y, 1:length(Y), 1.0e-5)
    @test length(up3) == 2
end

@testset "clusters: the coordinatewise rule and the transitive closure" begin
    # Mixed scales stay distinct: the second coordinates differ at their own scale.
    @test clusters([[1.0e9, 1.0], [1.0e9, 2.0]]) == [[1], [2]]
    # The rule is symmetric and relative per coordinate.
    @test clusters([[1.0, 1.0e-20], [1.0 + 1.0e-9, 1.0e-20]]) == [[1, 2]]
    @test clusters([[1.0, 1.0e-20], [1.0, 2.0e-20]]; atol = 0.0) == [[1], [2]]
    @test clusters([[1.0, 1.0e-20], [1.0, 2.0e-20]]; atol = 1.0e-19) == [[1, 2]]

    # A chain within the tolerance pair by pair is one group, whatever the order.
    chain = [[0.0], [0.6], [1.2]]
    @test clusters(chain; atol = 0.7, rtol = 0.0) == [[1, 2, 3]]
    @test clusters(chain[[3, 1, 2]]; atol = 0.7, rtol = 0.0) == [[1, 2, 3]]

    # Groups by representative, the lowest index first; a non-finite point is alone.
    xs = [[3.0], [1.0], [NaN], [1.0 + 1.0e-12], [3.0], [Inf]]
    @test clusters(xs) == [[1, 5], [2, 4], [3], [6]]
    @test xs[first.(clusters(xs))][1:2] == [[3.0], [1.0]]

    # An exact image differing only in a near-zero coordinate is one orbit.
    flip(x) = [-x[1], x[2]]
    near_zero = [[1.0e-10, 1.0], [-1.0e-10, 1.0]]
    @test length(orbit(near_zero[1]; group_actions = flip)) == 2
    @test clusters(near_zero; group_actions = flip) == [[1, 2]]
    UP = UniquePoints(2; group_actions = flip)
    add_point!(UP, near_zero[1], 1)
    @test add_point!(UP, near_zero[2], 2) == (1, false)

    # The orbit merge is closed: -5.6 is the image of 5.6, which matches 5.0.
    @test clusters([[5.0], [5.6], [-6.2]]; atol = 0.7, rtol = 0.0, group_actions = x -> -x) ==
        [[1, 2, 3]]

    # A non-metric distance bounds no candidates, so the insertion order does not matter.
    @test clusters([[2.2], [1.0]]; distance = SquaredDistance(), rtol = 0.5) == [[1, 2]]
    for order in ([[2.2], [1.0]], [[1.0], [2.2]])
        up = UniquePoints(1; distance = SquaredDistance())
        add_point!(up, ComplexF64.(order[1]), 1; atol = 0.0, rtol = 0.5)
        @test add_point!(up, ComplexF64.(order[2]), 2; atol = 0.0, rtol = 0.5) == (1, false)
    end

    @test_throws ArgumentError clusters([[1.0], [1.0, 2.0]])
    @test_throws ArgumentError clusters([[1.0]]; atol = -1.0)
end

# Clusters with more than one point.
repeated(groups) = filter(c -> length(c) > 1, groups)

@testset "Multiplicities" begin
    Random.seed!(0x75b2)
    # empty input
    @test isempty(clusters(Vector{Vector{ComplexF64}}()))

    V = [randn(3) + im .* randn(3) for i in 1:10]
    W = [
        map(v -> v + [1.0e-7 * v[1]; 1.0; 1.0], V)
        V
        map(v -> v + [1.0e-6 * v[1]; 0; 0], V)
    ]
    U = [[cis(rand()) for _ in 1:3] for _ in 1:20]

    M = repeated(clusters(V))
    @test length(M) == 0

    N = repeated(clusters(W; distance = InfNorm(), atol = 1.0e-5))
    sort!(N; by = first)
    @test length(N) == 10
    @test unique([length(m) for m in N]) == [2]
    @test N == [[i, i + 10] for i in 11:20]

    O = repeated(clusters([U; U]))
    @test length(O) == 20

    # group actions
    x = randn(ComplexF64, 4)
    permutation1(x) = [x[2]; x[1]; x[3]; x[4]]
    permutation2(x) = [x[1]; x[2]; x[4]; x[3]]
    X = orbit(x; group_actions = (permutation1, permutation2))

    m1 = sort(repeated(clusters(X; group_actions = permutation1)))
    @test m1 == [[1, 2], [3, 4]]

    m2 = repeated(clusters(X; group_actions = (permutation1, permutation2)))
    @test m2 == [[1, 2, 3, 4]]

    # docstring example
    Xd = [[1, 2, 3, 4], [2, 1, 3, 4], [1, 2, 4, 3], [2, 1, 4, 3]]
    permutation(x) = [x[2], x[1], x[3], x[4]]
    md = sort(repeated(clusters(Xd; group_actions = permutation)))
    @test md == [[1, 2], [3, 4]]
end

function _unique_points_X_data()
    return [
        [
            0.499064 - 0.707804im,
            -0.164223 + 0.0933025im,
            -0.00695332 - 0.139516im,
            0.000716617 - 0.135055im,
            0.009846 - 0.12984im,
            0.020204 - 0.123609im,
            0.34326 + 0.161402im,
        ],
        [
            -0.795428 - 0.0975931im,
            -0.20942 - 0.382162im,
            -0.119855 - 0.0414809im,
            -0.123105 - 0.0293171im,
            -0.128161 - 0.0148951im,
            -0.134641 + 0.00272884im,
            0.258239 + 0.185188im,
        ],
        [
            0.605937 - 0.289401im,
            0.42308 - 0.188036im,
            -0.057496 + 0.200812im,
            0.284444 + 0.0477843im,
            0.191189 - 0.225824im,
            -0.233732 - 0.181827im,
            -0.0939606 + 0.154403im,
        ],
        [
            -0.493372 + 0.512561im,
            -0.385166 + 0.204525im,
            -0.120853 - 0.142237im,
            0.0742939 + 0.163197im,
            -0.298456 + 0.202635im,
            0.100108 - 0.219369im,
            0.193075 + 0.105514im,
        ],
        [
            0.483174 - 0.581023im,
            0.23432 - 0.0528133im,
            -0.111264 - 0.067633im,
            -0.292867 - 0.014453im,
            0.24805 - 0.267034im,
            0.141232 - 0.13631im,
            0.168603 + 0.261794im,
        ],
        [
            -0.455116 + 0.4482im,
            -0.366004 + 0.264082im,
            -0.0578486 + 0.110708im,
            -0.296085 - 0.0619238im,
            0.216907 - 0.327015im,
            0.207934 + 0.242906im,
            -0.121251 + 0.101268im,
        ],
        [
            0.526416 - 0.465825im,
            0.39214 - 0.0908531im,
            -0.260222 + 0.00391701im,
            -0.110348 - 0.1151im,
            0.101057 - 0.190265im,
            0.308379 - 0.137148im,
            0.0488701 + 0.29665im,
        ],
        [
            0.147886 - 0.750864im,
            -0.235168 - 0.257487im,
            0.0394847 + 0.194512im,
            -0.0325228 - 0.227443im,
            -0.111526 - 0.214717im,
            0.0245065 + 0.162303im,
            0.304189 - 0.150105im,
        ],
        [
            -0.372175 - 0.538886im,
            -0.117563 - 0.341994im,
            0.0752294 - 0.0141672im,
            0.143671 - 0.249302im,
            -0.374165 - 0.228281im,
            -0.0971581 + 0.346633im,
            0.168499 + 0.0394346im,
        ],
        [
            -0.503759 + 0.48im,
            -0.447123 + 0.262057im,
            -0.214529 + 0.109917im,
            0.148493 - 0.0330798im,
            -0.0510215 - 0.262778im,
            -0.110165 + 0.198317im,
            0.200704 + 0.0508037im,
        ],
        [
            0.623685 - 0.513102im,
            0.0522679 + 0.0223332im,
            -0.188478 - 0.10101im,
            0.229926 - 0.157889im,
            -0.146424 - 0.0562049im,
            0.209112 - 0.185147im,
            0.205229 + 0.276164im,
        ],
        [
            0.127017 - 0.655061im,
            -0.147053 - 0.569588im,
            -0.134863 + 0.0901295im,
            0.152888 + 0.049255im,
            -0.124224 + 0.0624774im,
            0.152924 + 0.0778815im,
            0.105575 - 0.310906im,
        ],
        [
            0.575711 + 0.384346im,
            0.336129 + 0.0531313im,
            0.155698 - 0.152359im,
            -0.104555 + 0.197167im,
            -0.254208 - 0.215823im,
            0.327345 + 0.0728999im,
            -0.0274605 + 0.288691im,
        ],
        [
            0.479139 - 0.593553im,
            -0.0960412 - 0.315975im,
            0.0438803 - 0.245038im,
            0.000516985 + 0.193173im,
            -0.0828034 + 0.172297im,
            -0.00479366 - 0.21881im,
            0.353615 - 0.0168729im,
        ],
        [
            -0.37103 + 0.609109im,
            -0.201984 + 0.259807im,
            -0.158043 + 0.252162im,
            -0.211405 - 0.106454im,
            0.0274292 - 0.262351im,
            0.333102 + 0.0455649im,
            -0.0847849 + 0.220536im,
        ],
        [
            -0.200697 + 0.682536im,
            -0.247073 + 0.359358im,
            -0.172902 - 0.0702972im,
            0.141297 + 0.110399im,
            -0.171049 + 0.317616im,
            -0.0125869 - 0.240803im,
            0.219982 + 0.00435721im,
        ],
        [
            -0.0896611 - 0.805671im,
            -0.0393637 - 0.183565im,
            0.224508 - 0.167715im,
            0.0918438 - 0.180778im,
            -0.0879493 - 0.157071im,
            -0.250607 - 0.0700599im,
            0.0521971 + 0.291749im,
        ],
        [
            -0.226054 + 0.605127im,
            -0.210133 + 0.55141im,
            0.218162 - 0.0576634im,
            0.08772 - 0.0936im,
            -0.0820928 - 0.101495im,
            -0.22419 - 0.0507194im,
            -0.0146449 + 0.311527im,
        ],
        [
            0.498516 + 0.360158im,
            0.219394 + 0.0657585im,
            -0.0836376 + 0.0106629im,
            0.00702255 - 0.322935im,
            0.481634 + 0.13367im,
            -0.133322 + 0.397338im,
            -0.171875 - 0.0532251im,
        ],
        [
            0.440673 - 0.62568im,
            -0.110019 - 0.330907im,
            -0.043096 + 0.193744im,
            0.0628576 - 0.220991im,
            -0.0144861 - 0.24152im,
            -0.0436694 + 0.158228im,
            0.338948 - 0.0133119im,
        ],
        [
            0.622749 + 0.219955im,
            0.628838 + 0.216896im,
            0.0331851 + 0.145177im,
            -0.123675 - 0.0636893im,
            0.0348129 + 0.117408im,
            -0.133898 - 0.0420959im,
            0.155277 - 0.144857im,
        ],
        [
            0.652186 - 0.0569317im,
            0.552174 - 0.169926im,
            -0.0977967 - 0.0521929im,
            -0.161552 - 0.169677im,
            0.00437006 + 0.237406im,
            -0.0164646 + 0.116656im,
            0.310812 - 0.0599935im,
        ],
        [
            0.448293 + 0.574542im,
            0.247779 + 0.106134im,
            -0.0955677 - 0.215494im,
            0.0935008 + 0.252581im,
            0.336093 - 0.0655203im,
            -0.242972 - 0.0256941im,
            -0.0177608 + 0.301502im,
        ],
        [
            0.445422 + 0.671948im,
            -0.0726023 + 0.313409im,
            -0.044775 + 0.21726im,
            0.154346 + 0.0261763im,
            -0.0305679 + 0.188435im,
            0.20006 + 0.0391233im,
            -0.0810809 - 0.297159im,
        ],
        [
            -0.00979382 - 0.81029im,
            0.106391 - 0.195197im,
            0.108622 - 0.139201im,
            0.234362 - 0.1806im,
            -0.20136 - 0.131455im,
            -0.11823 - 0.118552im,
            -0.0308846 + 0.297292im,
        ],
        [
            0.318611 + 0.584183im,
            0.105547 + 0.221636im,
            0.248174 + 0.0583734im,
            -0.00256072 - 0.290164im,
            -0.302039 - 0.0824955im,
            -0.114841 + 0.409322im,
            0.25213 + 0.0736154im,
        ],
        [
            0.696901 + 0.0684572im,
            0.505426 + 0.266373im,
            -0.152493 + 0.0711982im,
            0.197532 - 0.0412531im,
            0.214441 + 0.0165324im,
            -0.096866 + 0.0847148im,
            -0.103987 - 0.201388im,
        ],
        [
            0.115188 - 0.657244im,
            -0.157297 - 0.566844im,
            -0.133216 + 0.092546im,
            0.153751 + 0.0464909im,
            -0.123077 + 0.0647066im,
            0.154303 + 0.0751121im,
            0.0999536 - 0.312759im,
        ],
        [
            0.653199 - 0.277909im,
            0.556407 - 0.00960311im,
            0.204776 - 0.112518im,
            -0.112199 + 0.0771487im,
            -0.0695128 + 0.163961im,
            0.167741 - 0.0723464im,
            -0.16148 - 0.148729im,
        ],
        [
            0.411538 + 0.550657im,
            0.413916 + 0.420472im,
            -0.0555052 + 0.089203im,
            -0.0609812 + 0.227821im,
            -0.0913546 - 0.187807im,
            -0.0607857 - 0.0922333im,
            0.237526 + 0.0198403im,
        ],
        [
            0.602049 + 0.184366im,
            0.695878 + 0.270759im,
            -0.0420156 + 0.0359236im,
            -0.0431941 + 0.0331572im,
            -0.0446403 + 0.0302374im,
            -0.046326 + 0.027106im,
            0.0979775 - 0.156785im,
        ],
        [
            -0.270799 + 0.567571im,
            -0.113714 + 0.377218im,
            0.0592799 - 0.219174im,
            0.226587 + 0.091218im,
            0.0269123 + 0.326853im,
            -0.402766 + 0.100383im,
            -0.018186 - 0.240642im,
        ],
    ]
end

@testset "Multiplicities: non-metric distance" begin
    # 1 - |<x, y>| on (near-)unit vectors is not a metric; the probabilistic
    # triangle-inequality autodetection must disable pruning so classes are
    # still found. The 30 fixed points fall into 3 classes under this distance.
    P = repeated(
        clusters(
            _unique_points_X_data();
            distance = (x, y) -> 1 - abs(LinearAlgebra.dot(x, y)),
            atol = 1.0e-5,
        )
    )
    @test length(P) == 3
end

@testset "unique_points" begin
    Random.seed!(0x75b3)
    V = [randn(ComplexF64, 3) for _ in 1:8]
    W = [V; map(v -> v .+ 1.0e-12, V)]
    @test length(clusters(W)) == 8
    @test W[first.(clusters(W; atol = 0.0, rtol = 0.0))] == W
    @test isempty(clusters(Vector{ComplexF64}[]))
end

@testset "EuclideanNorm as the distance" begin
    Random.seed!(0x75b4)
    V = [randn(ComplexF64, 3) for _ in 1:8]
    W = [V; map(v -> v .+ 1.0e-12, V)]
    @test length(clusters(W; distance = EuclideanNorm())) == 8
    @test repeated(clusters(W; distance = EuclideanNorm())) ==
        repeated(clusters(W; distance = InfNorm()))

    # ‖·‖₂ ≤ √d‖·‖∞, so a point at inf-distance just inside the tolerance can sit
    # outside it in the Euclidean one.
    tol = 1.0e-6
    a = zeros(ComplexF64, 3)
    b = fill(complex(0.9 * tol), 3)
    inf_up = UniquePoints(3; distance = InfNorm())
    euc_up = UniquePoints(3; distance = EuclideanNorm())
    add_point!(inf_up, a, 1, tol)
    add_point!(euc_up, a, 1, tol)
    @test add_point!(inf_up, b, 2, tol) == (1, false)
    @test add_point!(euc_up, b, 2, tol) == (2, true)
end

# Pruning is only sound for a metric, and probing random triples to decide that
# would make deduplication depend on the ambient RNG.
@testset "triangle inequality is a trait, not a probe" begin
    non_metric = (x, y) -> 1 - abs(LinearAlgebra.dot(x, y))

    @test satisfies_triangle_inequality(InfNorm())
    @test !satisfies_triangle_inequality(non_metric)

    # Squared distance violates the triangle inequality. With eight root entries
    # at 0, 10, ..., 70, the point 4.9 lands below the entry at 0, while the
    # query 5.05 is nearest to the entry at 10, so pruning skips 4.9's subtree.
    squared = SquaredDistance()
    function misses_near_duplicate(up)
        for (i, r) in enumerate(0.0:10.0:70.0)
            add_point!(up, ComplexF64[r], i, 0.03)
        end
        add_point!(up, ComplexF64[4.9], 9, 0.03)
        return iszero(search_in_radius(up, ComplexF64[5.05], 0.03))
    end
    Random.seed!(11)
    a = UniquePoints(1; distance = squared)
    Random.seed!(999)
    b = UniquePoints(1; distance = squared)
    @test !misses_near_duplicate(a)
    @test !misses_near_duplicate(b)
    @test search_in_radius(a, ComplexF64[5.05], 0.03) == 9
    opted_in = UniquePoints(1; distance = ClaimedMetric())
    @test misses_near_duplicate(opted_in)

    # Constructing one must not advance the ambient stream.
    Random.seed!(7)
    x = rand()
    Random.seed!(7)
    UniquePoints(3; distance = non_metric)
    @test x == rand()
end

@testset "InfNorm and EuclideanNorm distances" begin
    Random.seed!(0x75b5)
    @test satisfies_triangle_inequality(InfNorm())
    @test satisfies_triangle_inequality(EuclideanNorm())

    # Radius search against brute-force max-modulus and Euclidean distances.
    for (distance, oracle) in (
            (InfNorm(), (u, v) -> maximum(abs.(u .- v))),
            (EuclideanNorm(), (u, v) -> sqrt(sum(abs2, u .- v))),
        )
        points = [randn(ComplexF64, 3) for _ in 1:200]
        up = UniquePoints(3; distance = distance)
        for (i, p) in enumerate(points)
            add_point!(up, p, i, 0.0)
        end
        @test length(up) == 200
        for _ in 1:200
            q = randn(ComplexF64, 3)
            r = 0.5 * rand()
            id = search_in_radius(up, q, r)
            inside = findall(p -> oracle(p, q) <= r, points)
            if isempty(inside)
                @test id == 0
            else
                @test id in inside
            end
        end
    end

    # |(3, 4) - 0| is 4 in the max-modulus norm and 5 in the Euclidean one.
    inf_up = UniquePoints(2; distance = InfNorm())
    euc_up = UniquePoints(2; distance = EuclideanNorm())
    add_point!(inf_up, ComplexF64[0, 0], 1, 0.0)
    add_point!(euc_up, ComplexF64[0, 0], 1, 0.0)
    @test search_in_radius(inf_up, ComplexF64[3, 4], 4.001) == 1
    @test search_in_radius(inf_up, ComplexF64[3, 4], 3.999) == 0
    @test search_in_radius(euc_up, ComplexF64[3, 4], 5.001) == 1
    @test search_in_radius(euc_up, ComplexF64[3, 4], 4.999) == 0
end

@testset "Distances stay finite at extreme scale" begin
    # Squared moduli of these entries overflow Float64; the distance must not.
    s = exp2(700)
    x = s .* ComplexF64[2im, 3 - 1im, 5 + 2im]
    y = s .* ComplexF64[-2im, 3 - 1im, 5 + 2im]
    up = UniquePoints(3; distance = InfNorm())
    @test add_point!(up, x, 1, 0.0) == (1, true)
    @test search_in_radius(up, x, 1.0) == 1
    @test search_in_radius(up, y, 4.001 * s) == 1
    @test search_in_radius(up, y, 3.999 * s) == 0
    # Under `InfNorm` the relative tolerance is per coordinate: |x₁ - y₁| = 2|y₁|.
    @test add_point!(up, y, 2; atol = 0.0, rtol = 2.001) == (1, false)
    @test add_point!(up, y, 2; atol = 0.0, rtol = 1.999) == (2, true)

    euc_up = UniquePoints(3; distance = EuclideanNorm())
    @test add_point!(euc_up, x, 1, 0.0) == (1, true)
    @test search_in_radius(euc_up, x, 1.0) == 1
    @test search_in_radius(euc_up, y, 4.001 * s) == 1
    @test search_in_radius(euc_up, y, 3.999 * s) == 0
    # The relative tolerance is measured against ‖y‖₂ = √43·2⁷⁰⁰.
    @test add_point!(euc_up, y, 2; atol = 0.0, rtol = 0.62) == (1, false)
    @test add_point!(euc_up, y, 2; atol = 0.0, rtol = 0.6) == (2, true)
end

@testset "Distances stay accurate at tiny scale" begin
    # Squared moduli of these entries underflow to zero; the distances must not.
    s = exp2(-600)
    x = s .* ComplexF64[2im, 3 - 1im, 5 + 2im]
    y = s .* ComplexF64[-2im, 3 - 1im, 5 + 2im]
    # Under `InfNorm` the relative tolerance is per coordinate, against |y₁| = 2s.
    for (distance, d, ny) in ((InfNorm(), 4.0, 2.0), (EuclideanNorm(), 4.0, sqrt(43.0)))
        up = UniquePoints(3; distance)
        @test add_point!(up, x, 1; atol = 0.0, rtol = 1.0e-8) == (1, true)
        @test search_in_radius(up, x, 1.0e-300) == 1
        @test search_in_radius(up, y, 1.001 * d * s) == 1
        @test search_in_radius(up, y, 0.999 * d * s) == 0
        # The relative tolerance scales with ‖y‖, which must not vanish.
        @test add_point!(up, y, 2; atol = 0.0, rtol = 1.001 * d / ny) == (1, false)
        @test add_point!(up, y, 2; atol = 0.0, rtol = 0.999 * d / ny) == (2, true)
    end
end

@testset "Non-finite points never match finite points" begin
    for distance in (InfNorm(), EuclideanNorm())
        pts = [ComplexF64[1.0, Inf], ComplexF64[1.0, 2.0]]
        @test clusters(pts; distance, atol = 1.0e-14, rtol = 1.0e-8) == [[1], [2]]
    end
    @test_throws ArgumentError clusters([ComplexF64[1.0, 2.0]]; atol = Inf)
end

@testset "Scapegoat rebalancing on sorted and coincident streams" begin
    # Sorted distinct stream triggers scapegoat rebalancing without losing any point.
    n = 2_000
    pts = [ComplexF64[Float64(i) * 1.0e-3, im * Float64(i % 17) * 1.0e-4] for i in 1:n]
    up = UniquePoints(2)
    for (i, p) in enumerate(pts)
        @test add_point!(up, p, i) == (i, true)
    end
    @test length(up) == n
    for i in (1, 500, 1000, 1500, n)
        @test search_in_radius(up, pts[i], 1.0e-8) == i
    end

    # Many coincident points trigger irreducible-degeneracy backoff in `clusters`.
    coincident = [ComplexF64[1.0, -2.0] for _ in 1:400]
    @test clusters(coincident) == [collect(1:400)]
end
