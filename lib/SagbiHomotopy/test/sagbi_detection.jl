using Test
using HomotopyContinuationCore
using HomotopyContinuationCore: expand
using SagbiHomotopy
using SagbiHomotopy: SagbiWeightCode, grassmannian_sagbi, initial_form, is_monomial_initial,
    leading_monomial, weight, weight_deformation, weighted_degree

@testset "Weights and SAGBI detection" begin
    @testset "Initial forms and weight deformation" begin
        @var x y z t
        w = [-2, -2, -3]
        f = x * y + z^2
        @test weighted_degree([1, 1, 0], w) == -4
        @test weighted_degree([0, 0, 2], w) == -6
        @test is_monomial_initial(f, [x, y, z], w)
        @test leading_monomial(f, [x, y, z], w) == z^2
        @test initial_form(f, [x, y, z], w) == z^2

        # Tie detection: w = [-1, -1, -1] ties x*y and z^2 at -2
        @test !is_monomial_initial(f, [x, y, z], [-1, -1, -1])
        @test_throws ArgumentError leading_monomial(f, [x, y, z], [-1, -1, -1])

        def = weight_deformation(f, [x, y, z], w, t)
        @test expand(subs(def, t => 1)) == expand(f)
        @test expand(subs(def, t => 0)) == expand(z^2)
    end

    @testset "is_sagbi_basis and detect_sagbi_weight" begin
        # Example 4.1 (P3)
        @var x y z
        B1 = [x^2 + 1, y^2 + 1, x * y + z^2, Expression(1)]
        @test is_sagbi_basis(B1, [-2, -2, -3]; variables = [x, y, z])
        det1 = detect_sagbi_weight(B1; variables = [x, y, z])
        @test return_code(det1) == SagbiWeightCode.FOUND
        @test is_sagbi_basis(B1, weight(det1); variables = [x, y, z])

        # Example 4.2 (semimixed)
        B2 = [[x, y, x^2 + y^2, Expression(1)], [y, z, x^2 + y^2, x^3 + z^3]]
        det2 = detect_sagbi_weight(B2; variables = [x, y, z])
        @test return_code(det2) == SagbiWeightCode.FOUND
        @test is_sagbi_basis(B2, weight(det2); variables = [x, y, z])

        # Example 4.3 (chemical reaction network)
        B3 = [x * (x^2 + y^2 - 2 * x), x * (5 - 4 * y), y * (x^2 + y^2 - 2 * x), y * (5 - 4 * y)]
        @test is_sagbi_basis(B3, [-2, -1]; variables = [x, y])
        det3 = detect_sagbi_weight(B3; variables = [x, y])
        @test return_code(det3) == SagbiWeightCode.FOUND
        @test is_sagbi_basis(B3, weight(det3); variables = [x, y])

        # Grassmannian Gr(2, 5) Plucker coordinates with PBW weight
        gvars, gbasis, gw = grassmannian_sagbi(2, 5)
        @test is_sagbi_basis(gbasis, gw; variables = gvars)

        # Symmetric non-SAGBI basis: {x + y, x*y, x*y^2, x^2*y} has no SAGBI weight
        # in any orthant: when x wins, (xy)^2 - (x+y)(xy^2) = -x*y^3 fails to subduce;
        # when y wins, (xy)^2 - (x+y)(x^2*y) = -x^3*y fails to subduce.
        non_sagbi = [x + y, x * y, x * y^2, x^2 * y]
        @test !is_sagbi_basis(non_sagbi, [-2, -1]; variables = [x, y])
        @test !is_sagbi_basis(non_sagbi, [-1, -2]; variables = [x, y])
        det_ns = detect_sagbi_weight(non_sagbi; variables = [x, y])
        @test return_code(det_ns) == SagbiWeightCode.NOT_FOUND
        @test isempty(weight(det_ns))
    end
end
