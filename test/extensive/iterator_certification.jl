using Test
using HomotopyContinuation
using HomotopyContinuation: init, fix_parameters
using HomotopyContinuationCertification:
    Certification, IteratorCertification, certify
using Random: MersenneTwister

isdefined(@__MODULE__, :steiner_system) || include("../helpers/test_systems.jl")

# Certification of a `ResultIterator` at a size where it is the point: 27072 paths
# and 3264 solutions, certified in leaves of at most 200 without ever holding more
# than one leaf's certificates. The counts must match what certifying the
# collected solutions gives, and the tracking must stay linear in the path count.
@testset "3264 conics through the iterator route" begin
    polys, vars, params = steiner_system()
    F = System(polys; variables = vars, parameters = params)
    p = randn(MersenneTwister(2), ComplexF64, 30)

    ri = init(
        fix_parameters(F, p), Polyhedral(); seed = 0x9a8b7c6d, show_progress = false,
    )
    res = certify(
        F, ri, p,
        IteratorCertification(
            Certification();
            leaf_size_bound = 200, boundaries = -10:0.5:10,
        ),
    )

    @test statistics(res).certified == 3264
    @test nsolutions(res) == 3264
    # The polyhedral solve also ends on endpoints that are not solutions; they
    # reach the certifier here, where the eagerly collected route never sees them,
    # and each one is reported uncertified rather than certified or thrown on.
    @test statistics(res).candidates == 3264 + statistics(res).uncertified
    @test statistics(res).max_leaf_size <= 200
    @test statistics(res).oversized_leaves == 0
    @test statistics(res).unsplittable_leaves == 0

    # One pass over the 27072 paths places the solutions, then each terminal leaf
    # is tracked once more, which together cover the certified ones exactly.
    # Refinement adds no pass of its own, so anything approaching a multiple of
    # 27072 here means the partition is being rebuilt by re-tracking.
    @test statistics(res).tracked == 27072 + statistics(res).certified
    # Balanced cuts keep the tree shallow: 3264 enclosures at 200 per leaf need
    # tens of leaves, not thousands.
    @test statistics(res).leaves <= 100
end
