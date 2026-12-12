using Test, Random
using HomotopyContinuation

@testset "orbit closes the generators under composition" begin
    # Two transpositions generate the symmetric group, so the orbit of a point
    # with distinct coordinates has 3! points, the point itself first.
    t12(s) = [s[2], s[1], s[3]]
    t23(s) = [s[1], s[3], s[2]]
    O = orbit([1, 2, 3]; group_actions = (t12, t23))
    @test first(O) == [1, 2, 3]
    @test length(O) == 6
    @test Set(O) == Set(Vector{ComplexF64}.([[1, 2, 3], [2, 1, 3], [1, 3, 2], [2, 3, 1], [3, 1, 2], [3, 2, 1]]))

    # A fixed point is its own orbit; an exact repeat is found with zero tolerance.
    @test orbit([1, 1, 1]; group_actions = (t12, t23), atol = 0.0, rtol = 0.0) == [ComplexF64[1, 1, 1]]
    @test length(orbit([1, 2]; group_actions = s -> [s[2], s[1]], atol = 0.0, rtol = 0.0)) == 2

    # The fourth roots of unity: one generator of order four.
    @test length(orbit([2.0]; group_actions = s -> im .* s)) == 4

    # Images within the tolerance of a listed point are repeats.
    @test length(orbit([1.0]; group_actions = s -> s .+ 1.0e-12, atol = 1.0e-10)) == 1

    # Non-finite images are dropped rather than listed.
    @test orbit([0.0]; group_actions = s -> 1 ./ s) == [ComplexF64[0.0]]

    # A map of infinite order is stopped by the cap.
    @test_throws ArgumentError orbit([1.0]; group_actions = s -> s .+ 1)
    @test_throws ArgumentError orbit([1, 2, 3]; group_actions = (t12, t23), max_orbit_size = 5)
    @test_throws ArgumentError orbit([1.0]; group_actions = s -> -s, max_orbit_size = 0)
    @test_throws ArgumentError orbit([1.0, 2.0]; group_actions = s -> [s[1]])
end

@testset "a query matches every element of the closure" begin
    # The generator multiplies by i, so -2 is reached only by composing it twice.
    UP = UniquePoints(1; group_actions = s -> im .* s)
    @test add_point!(UP, [2.0 + 0im], 1; atol = 1.0e-10) == (1, true)
    @test search_in_radius(UP, [-2.0 + 0im], 1.0e-10) == 1
    @test search_in_radius(UP, [-2.0im], 1.0e-10) == 1
    @test add_point!(UP, [-2.0 + 0im], 2; atol = 1.0e-10) == (1, false)
    @test length(UP) == 1

    # A version-2 action returning a tuple of images is refused by name.
    @test_throws ArgumentError orbit([1.0, 2.0]; group_actions = s -> ([s[2], s[1]],))

    # An exact image is found with zero tolerance: "at most" includes equality.
    swap = UniquePoints(2; group_actions = s -> [s[2], s[1]])
    add_point!(swap, ComplexF64[1, 2], 1, 0.0)
    @test search_in_radius(swap, ComplexF64[2, 1], 0.0) == 1
end

@testset "recluster folds whole orbits from generators" begin
    @var x y z
    F = System([x^2 - 1, y^2 - 4, z^2 - 9]; variables = [x, y, z])
    r = solve(F; seed = UInt32(3), show_progress = false)
    @test nsolutions(r) == 8
    # Each generator flips one sign; together they generate all 8 sign changes.
    flips = (s -> [-s[1], s[2], s[3]], s -> [s[1], -s[2], s[3]], s -> [s[1], s[2], -s[3]])
    @test nsolutions(recluster(r; group_actions = flips)) == 1
    @test nsolutions(recluster(r; group_actions = flips[1])) == 4
end

@testset "UniquePoints with group actions" begin
    Random.seed!(42)
    sign_flip(s) = [-s[1], -s[2]]
    UP = UniquePoints(2; group_actions = sign_flip)
    a = [1.0 + 0im, 2.0 + 0im]
    @test add_point!(UP, a, 1; atol = 1.0e-10) |> last
    id, fresh = add_point!(UP, -a, 2; atol = 1.0e-10)
    @test !fresh && id == 1
    @test length(UP) == 1
end

@testset "multiplicities" begin
    Random.seed!(43)
    pts = [[1.0 + 0im, 2.0], [1.0 + 1.0e-12im, 2.0], [3.0 + 0im, 4.0]]
    m = multiplicities(pts; atol = 1.0e-8)
    @test length(m) == 1
    @test sort(only(m)) == [1, 2]

    base = [randn(ComplexF64, 3) for _ in 1:100]
    cloud = vcat(base, [-b for b in base], [b .+ 1.0e-13 .* randn(ComplexF64, 3) for b in base])
    classes = multiplicities(cloud; atol = 1.0e-8, group_actions = s -> -s)
    @test length(classes) == 100
    @test all(c -> length(c) == 3, classes)

    u = unique_points(pts; atol = 1.0e-8)
    @test length(u) == 2

    swap(s) = [s[2], s[1]]
    @test_throws ArgumentError orbit([1.0, 2.0]; group_actions = [swap])
    @test_throws ArgumentError orbit([1.0, NaN]; group_actions = swap)
    @test_throws ArgumentError orbit([1.0, 2.0]; group_actions = swap, atol = -1.0)
    @test_throws ArgumentError orbit([1.0, 2.0]; group_actions = swap, rtol = Inf)
    @test_throws ArgumentError UniquePoints(-1)
    up2 = UniquePoints(2)
    @test_throws ArgumentError add_point!(up2, [1.0], 1)
    @test_throws ArgumentError add_point!(up2, [1.0, NaN], 1)
    @test_throws ArgumentError add_point!(up2, [1.0, 2.0], 1; atol = -1.0)
end
