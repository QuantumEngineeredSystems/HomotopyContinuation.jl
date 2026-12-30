using Test
using HomotopyContinuation
using HomotopyContinuation: npaths, start_solution

include("../helpers/test_systems.jl")

# Parameter pairs that drive continuation close to a singularity. These are
# end-to-end robustness scenarios: the public continuation route must reach the
# correct target accurately, independent of which internal precision mechanism
# makes that possible.

@testset "FourBar: near-singular parameter continuation" begin
    polys, vars, params = four_bar_system()
    F = System(polys; variables = vars, parameters = params)

    s = ComplexF64[
        -2.6370887 + 0.35329306im,
        -3.7223306 + 2.5267087im,
        -0.70272787 - 0.74162847im,
        -0.52112188 - 1.5249im,
        -0.29444549 + 0.2698171im,
        0.23877446 + 1.1593521im,
        -0.2226372 + 0.24523739im,
        -0.23666974 + 0.87507397im,
        2.5277031 - 6.3353057im,
        -0.88010494 + 1.3133313im,
        -0.73606124 + 0.15544107im,
        0.80744564 - 3.0613903im,
        -0.82122921 + 0.80545901im,
        0.68534751 - 2.5000172im,
        0.65872999 - 2.3719828im,
        -0.87767826 - 0.35435132im,
        -0.93290889 + 0.12048708im,
        -0.93106365 - 0.75512927im,
        1.8130785 - 1.6567022im,
        -0.85699423 + 0.24221833im,
        -0.73738109 - 1.1832401im,
        -0.81460307 + 0.2750148im,
        -0.80200623 + 0.28313097im,
        -0.12955283 + 2.5215805im,
    ]
    p = ComplexF64[
        7.297148065259444 - 3.7969299471707454im,
        0.06125202773860465 + 0.9251492821389162im,
        1.4586512320807385 + 0.641527879044937im,
        3.3162292880980537 - 2.979942348702623im,
        -0.6613217458488018 + 0.8321586519581641im,
        2.6212360706406703 - 2.6766427578876666im,
        2.4522388848243555 - 2.5938408784246976im,
        -1.7265529790073868 - 0.29337325907998707im,
        0.24011427062306998 + 1.375412535460542im,
        -0.19336068638852033 + 0.5669754468190339im,
        0.147943349839693 - 0.2784406507316879im,
        -0.01641513182688631 + 1.5963735195205522im,
        -0.33880136827427765 + 0.2772103200265199im,
        -0.19788506286822416 + 1.6632361622942196im,
        -0.26097545384785903 + 1.6764055030939693im,
        0.44012684131549085 + 1.0212717350758722im,
    ]
    q = ComplexF64[
        -0.35263257737537096 + 1.2598825875492277im,
        -0.5353479512983561 - 0.5963278468670689im,
        1.4096839876427854 - 1.2227632666172732im,
        -0.2550909822371234 - 0.641270846350799im,
        0.24180730168363096 - 0.46611650665985527im,
        0.29953332004980354 - 0.8469219548644632im,
        0.35386303195558433 - 0.3683866291866925im,
        1.2021910424897007 + 1.1148794002014533im,
        -0.35263257737537096 - 1.2598825875492277im,
        -0.5353479512983561 + 0.5963278468670689im,
        1.4096839876427854 + 1.2227632666172732im,
        -0.2550909822371234 + 0.641270846350799im,
        0.24180730168363096 + 0.46611650665985527im,
        0.29953332004980354 + 0.8469219548644632im,
        0.35386303195558433 + 0.3683866291866925im,
        1.2021910424897007 - 1.1148794002014533im,
    ]

    result = solve(
        F, Continuation([s], p => q); executor = SerialExecutor(), show_progress = false,
    )
    @test npaths(result) == 1
    @test statistics(result).failed == 0

    path = only(path_results(result))
    @test is_success(path)
    @test start_solution(path) ≈ s
    @test residual(path) < 1.0e-8
    @test maximum(abs.(evaluate(F, solution(path), q))) < 1.0e-8
end

@testset "Steiner: accurate and reversible near-singular continuation" begin
    polys, vars, params = steiner_system()
    F = System(polys; variables = vars, parameters = params)

    p = ComplexF64[
        -0.8760865081446109 - 0.8245161978967308im,
        -0.371989298448952 + 1.175807247192591im,
        -0.5889429565516365 - 0.6815249624614181im,
        0.05893625668644283 - 0.15242494424272904im,
        -0.04017905091825077 - 0.32922740646951476im,
        -1.1620912695313244 - 0.880462208384591im,
        -0.6128442732846304 + 0.2299959308120725im,
        0.04451305089395737 - 0.5613666038122553im,
        0.4275591895528981 - 0.4560517627610251im,
        -1.44959201510603 + 0.9148102094587954im,
        0.9642383181691287 - 1.028506672030121im,
        -0.04531547209868653 + 1.1658486088983617im,
        -0.7706473388214675 + 1.6213385645828058im,
        0.3905889030007126 - 0.837367437811382im,
        0.521976803491032 + 0.8715564019511688im,
        0.9913423747115939 - 0.9251461816473662im,
        -1.5976395911608239 - 0.6869570695244973im,
        0.3812500672931469 - 0.2640531551530478im,
        0.6050593029483629 + 1.0735839629840869im,
        0.24229108273519206 + 0.31651798241470175im,
        0.2343873046310603 + 0.9209493301878944im,
        -0.04243469809131875 + 0.2930962153305209im,
        -0.05095304883782437 - 0.07163754176755009im,
        0.055623959461651266 + 0.11458865587499502im,
        0.4749235468690426 + 1.3139464606178932im,
        -0.5340685054046019 - 0.05295858535911429im,
        0.6838868206371786 - 0.5368790063173585im,
        -0.6012500786841708 - 0.41545534317815064im,
        0.14315666179481693 + 0.7966975827842401im,
        0.06217289908817691 - 1.268704027512965im,
    ]
    q = ComplexF64[
        0.18802370367009363,
        -1.9260285280414342,
        0.6835970218915922,
        -0.5817725614568748,
        -0.5033365002810842,
        0.6894548688621689,
        0.03748633251693155,
        -0.12168863868778622,
        -1.6197914296308757,
        -2.2192790882018585,
        1.4133360740976828,
        1.6335108803709772,
        0.13316023698203722,
        0.6415334044239753,
        0.36899573610352765,
        -0.6026231774364099,
        1.086473021454091,
        -0.7385757989526022,
        1.4247229002869566,
        -0.2974094335738924,
        -0.2651970300878602,
        -1.0758341565830896,
        -0.2676109895616729,
        -1.0203047093858557,
        -0.2897673462238505,
        1.950855352655958,
        -1.3290748919968962,
        -0.6377519368264665,
        0.850257024568716,
        0.2844129100094346,
    ]
    s_p = ComplexF64[
        5.7580258277373275 - 4.533830475896814im,
        -4.471642985901334 + 11.790406705747543im,
        -3.1685796570857536 - 4.127973850160156im,
        -3.5677280267248253 - 1.4277434015840338im,
        1.0995526935530473 - 3.7157339191392107im,
        0.05304893282894325 - 8.310443430899932im,
        14.954165680284154 - 4.813664506429587im,
        -1.0940288937042102 + 1.525825504520944im,
        -1.008339359846099 + 0.3508156442116616im,
        0.07785841864101696 - 0.09487678203891686im,
        0.04803901724013503 - 0.35755534225201563im,
        -0.16148337320880576 + 0.09850690772683601im,
        -0.02859806047287574 - 0.3486320723561723im,
        -0.5931267530551303 - 0.49056820640225385im,
        -0.1700776249816018 - 1.1761079973154294im,
    ]
    s_q = ComplexF64[
        0.7971076145172316 + 0.5372402576809401im,
        0.2071466227304207 + 1.259009278293226im,
        -0.3398858196752808 + 0.3751960862136744im,
        -1.3675207743723174 - 0.09914031977945449im,
        -0.9246609053707422 - 1.25038329814984im,
        0.391715711840247 + 0.2299495066551252im,
        0.29477984269056495 - 0.26961698034518383im,
        1.0814832524360534 - 0.0564333571343061im,
        0.46580859060989904 + 0.5449535876793804im,
        -2.0668707771828707 + 4.099238639488696im,
        -1.2045014977210438 - 6.995994517223501im,
        0.6499685548019725 + 0.22568940175977828im,
        -1.094860871004778 - 2.07591025239193im,
        0.14092679017444423 - 0.6261846990179475im,
        0.8690167435198312 - 0.5157825273396847im,
    ]

    forward = solve(
        F, Continuation([s_p], p => q); executor = SerialExecutor(), show_progress = false,
    )
    @test npaths(forward) == 1
    @test statistics(forward).failed == 0

    forward_path = only(path_results(forward))
    @test is_success(forward_path)
    x_q = solution(forward_path)
    @test x_q ≈ s_q rtol = 1.0e-10
    @test maximum(abs.(evaluate(F, x_q, q))) < 1.0e-8

    reverse = solve(
        F, Continuation([x_q], q => p); executor = SerialExecutor(), show_progress = false,
    )
    @test npaths(reverse) == 1
    @test statistics(reverse).failed == 0

    reverse_path = only(path_results(reverse))
    @test is_success(reverse_path)
    @test solution(reverse_path) ≈ s_p rtol = 1.0e-10
    @test maximum(abs.(evaluate(F, solution(reverse_path), p))) < 1.0e-8
end

@testset "Invariant zero-coordinate paths with quartic terms" begin
    @var a_re a_im aa_re aa_im n_re Δ U G κ
    eqs = [
        -1 * (-Δ * a_im + 2 * U * n_re * a_im + U * a_im + aa_im * U * a_re + G * a_im - 0.5 * κ * a_re - 2 * U * a_im^3 - U * a_im * aa_re - 2 * U * a_re^2 * a_im),
        -1 * (-aa_im * U * a_im + a_re * G + 2 * U * a_im^2 * a_re - U * a_re * aa_re - U * a_re - 2 * U * n_re * a_re + Δ * a_re + 2 * U * a_re^3 - 0.5 * κ * a_im),
        -1 * (6 * aa_im * U * n_re - 8 * U * a_re * a_im^3 - 2 * aa_im * Δ - 8 * U * a_re^3 * a_im - κ * aa_re + 3 * aa_im * U),
        -1 * (2 * Δ * aa_re + 4 * U * a_re^4 - 4 * U * a_im^4 - aa_im * κ + 2 * n_re * G - 3 * U * aa_re - 6 * U * n_re * aa_re + G),
        -1 * (-κ * n_re + 2 * aa_im * G),
    ]
    F = System(eqs; variables = [a_re, a_im, aa_re, aa_im, n_re], parameters = [Δ, U, G, κ])
    p_start = ComplexF64[
        0.0344 - 0.0035im, 0.00112 + 4.8e-5im, 0.00849 + 0.00072im, 0.00202 - 0.00032im,
    ]
    start_res = solve(
        HomotopyContinuation.fix_parameters(F, p_start), Polyhedral(; only_torus = false);
        executor = SerialExecutor(), seed = 0x1234, show_progress = false,
    )
    starts = solutions(start_res)
    zero_starts = filter(s -> abs(s[1]) < 1.0e-6 && abs(s[2]) < 1.0e-6, starts)
    @test length(zero_starts) == 3

    # Target 1: regular endpoint where subnormal `a_re, a_im` previously triggered NaN in `a^4`
    # Target 2: near-bifurcation endpoint that enters the singular endgame with `|a_re| < 1e-170`
    for target_Δ in (-0.03, 0.017035175879396985)
        p_target = Float64[target_Δ, 0.001, 0.01, 0.002]
        res = solve(
            F, Continuation(zero_starts, p_start => p_target);
            executor = SerialExecutor(), seed = 0x1234, show_progress = false,
        )
        @test statistics(res).failed == 0
        for pr in path_results(res)
            @test is_success(pr)
            sol = solution(pr)
            @test abs(sol[1]) < 1.0e-12 && abs(sol[2]) < 1.0e-12
            @test maximum(abs.(evaluate(F, sol, p_target))) < 1.0e-10
        end
    end
end
