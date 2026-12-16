using Test
using DynamicPolynomials: @polyvar
using LinearAlgebra: norm
using HomotopyContinuationCore
using HomotopyContinuationCore: extrinsic, is_linear
using MonodromyHomotopy
using NumericalAlgebraicGeometry
using NumericalAlgebraicGeometry: WitnessSetCode, inconclusive_points, read_witness_data

# Format a synthetic Bertini witness_data file for testing all MPType modes and layouts.
function format_bertini_number(x::Float64, mp_type::Int)
    if mp_type == 2
        r = rationalize(BigInt, x; tol = 1.0e-15)
        return isone(denominator(r)) ? string(numerator(r)) :
            string(numerator(r), "/", denominator(r))
    end
    return string(x)
end

function format_bertini_complex(z::ComplexF64, mp_type::Int)
    return string(
        format_bertini_number(real(z), mp_type), " ",
        format_bertini_number(imag(z), mp_type),
    )
end

function write_mock_witness_data(
        path::AbstractString,
        num_vars::Int,
        blocks,
        mp_type::Int;
        A_mats = nothing,
    )
    open(path, "w") do io
        println(io, num_vars)
        println(io, length(blocks))
        for blk in blocks
            println(io, blk.codim)
            println(io, length(blk.points))
            for pt in blk.points
                prec = get(pt, :prec, mp_type == 1 ? 128 : 52)
                println(io, prec)
                for z in pt.coords
                    println(io, real(z), " ", imag(z))
                end
                println(io, prec)
                for z in pt.coords
                    println(io, real(z), " ", imag(z))
                end
                println(io, "1.000000000000000e+00")
                println(io, 0)
                println(io, "1.000000000000000e+00")
                println(io, "0.000000000000000e+00")
                println(io, get(pt, :type, 10))
                println(io, get(pt, :mult, 1))
                println(io, get(pt, :component, 0))
                println(io, get(pt, :deflations, 0))
            end
        end
        println(io, -1)
        println(io)
        println(io, mp_type)
        for (idx, blk) in enumerate(blocks)
            A_mat = A_mats === nothing ? zeros(ComplexF64, 1, 0) : A_mats[idx]
            ar, ac = size(A_mat)
            println(io, ar, " ", ac)
            for i in 1:ar, j in 1:ac
                println(io, format_bertini_complex(A_mat[i, j], mp_type))
            end
            println(io)
            for i in 1:ar, j in 1:ac
                println(io, i + j)
            end
            println(io, num_vars)
            for j in 1:num_vars
                println(io, format_bertini_complex(j == 1 ? 1.0 + 0.0im : 0.0 + 0.0im, mp_type))
            end
            println(io)
            println(io, format_bertini_complex(0.0 + 0.0im, mp_type))
            B = blk.B
            br, bc = size(B)
            println(io, br, " ", bc)
            for i in 1:br, j in 1:bc
                println(io, format_bertini_complex(B[i, j], mp_type))
            end
            println(io)
            println(io, num_vars)
            for j in 1:num_vars
                println(io, format_bertini_complex(1.0 + 0.0im, mp_type))
            end
            println(io)
        end
    end
    return path
end

# Real Bertini (MPType 2) witness_data output for f1 = x^2 + y^2 - 1.
const REAL_BERTINI_CIRCLE = """
3
1
1
2
52
7.084533409365066e-01 1.928246239199608e+00
4.754675001310835e-01 1.342201725286144e+00
5.257053011882560e-01 1.384614516289848e+00
52
7.084533409365014e-01 1.928246239199605e+00
4.754675001310878e-01 1.342201725286137e+00
5.257053011882604e-01 1.384614516289842e+00
1.000000000000000e+00
0
1.000000000000000e+00
0.000000000000000e+00
10
1
0
0
52
-1.252090095607513e+00 1.645371656949725e+00
7.829739432213567e-01 -1.297168015789600e+00
1.005051698479548e+00 -1.039254797038604e+00
52
-1.252090095607549e+00 1.645371656949691e+00
7.829739432213995e-01 -1.297168015789649e+00
1.005051698479591e+00 -1.039254797038647e+00
1.000000000000000e+00
0
1.000000000000000e+00
0.000000000000000e+00
10
1
0
0
-1

2
1 0

3
4978313775927186456567255404132538172964960198170288514707580168979054273966449338652355248446212221694388783459511209701762217047501300313651968434534088145413633459480296648838561436825009238535009125860199259170477183702249182589539524518346390738100307740918792193772315307867115184579619131799834258489677/5000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 0
-163456402044893605224531193683339566324988243678724644717166634550889858025778702319345429262425310597453924541270620286715586911341465210291143169319705587574129767384862787327676773381907743777183062330584285635868335777021934903045723091465057026656454256300398859157525682221211615974633303164479876489833/12500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 -4448387960076489426137680582819296762548327934280447321631354785746680803005942733956614373040422063972164037958176673533378954806508291067053437038332108537108025551552851306737074706742580493929309336064756234602271315238296434483403961128346652764515218054873544798250564216387111483298652470076605975875623/100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
881302820234108143425381060507772660524274866821145593836194952201968814335682543269825460786715685949902789339861042087813748507074101394108144864823782409780179421153760980638932972573820109076568438830120576031242776341624329604273376921238878144661344001597037774121476666863570404907422647014709584159619/50000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 2155194041670214233092956489249780920472800329494292322872816816731165996449130203193026143093891420710854212379540154779652742610156936140702842726502647421935925532971566638690986955504749598364507981342889670450875070922527130072235643469657989056663871011662491665838839417469577449284775820692995051141957/50000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000

0 0
1 3
-96294766468754141702039200163279655826756661197147776871668895932109820603085761282539857206832540129779387981088804522160538493217267181839284613035620197391121109543479393126891968167912682247443392650540918178743299367894570449974366062381145400372386259710130550195423508134515893439184278614149888829901/1250000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 -1100054227357916531417607502613662151293272475081476465588972847475395134086723967950994204881925425235848231034862432882591112060924818572124257852628182975899457802458584511520143237462065792372526296060596988841589558120494609348470638644816767958417043084131366220054668340754925643376778684610159805378593/20000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
3318637300244554844654649369350545636849264088328735461935984284775897844674446642259834078449632623177932689987306126621214243356285715399376773261760525686462437544311635399143813572328726975107388427525595203554936068765036506710558408619037717372686941671281590658168610100671165140793800303513979854443577/10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 -4779641961338866878580372874760690217129583759334062332499457487939150157241095755463214096624500741572870722458493825996113400033796356429426840612302395852339190814898116618238461146110963255023410176072619397403317585484134277571137549111482182643253548189462723367277516005552538132421456084382989647703537/5000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
-233556732769966898440343411814587075141277065759330794072933967056490784428993212696483068242673670561527035304229456709719994144846258817607084764158849384067156871934038787553305793164859244676770258003241690356868730198015873851701229770756301826720031885582572835395038145173108761789726559683235321938161/1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 2472781447323750833331989991241350147130136094024330719093810416409940209924246085111955036628959327462082125527290352933090196698048592465171975740982802520129224700442049283181214531913606245310986028500304916022868165435773482304268764824629548632424094646303524475893192713483652982383559982645036172020687/2500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000

3
-6690563740926768906527733647187528106726395625431758692127534735584338725007278868596529309767840453570626997252484621561783121720406448600703477248934182479477854121288657772382645948470744838187435134697609681387639704245186033832289351201595025449933570923199058720489872397951161781304448603760030845946867/1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 -3986227372810119541506089885172815977743686516302541632422932677583692380501331104909985902387162288706440958735167881225545112430564263426103711143576727125153400057578079860754875996153632088487804748798864874944092720896704744814154807745628695462103348560730095518880596887284703911777785189846337666652147/10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
203185264279741039845361773468033405205162056164543996270332339709596420837856197758744466394902523375315245501259267626918710475139885977550595141814175366142417045097531910015330931705524968883273150053826502499418725213308472072299901249675606348822303302539209914794682816624580400120763915077018901126037/2000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 3027868268485493682761854373448011670944602990286756751694338594219046592379614191648684272385922634021663479580757568198878654768609726703128697858048882889655861262398118168706674855173923883986366920405024061611903469322865088092626164971095037102880163701580485785425285556061383264147245612851435864332093/5000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
1583881894080935678043893283045682887213898230004505559316612979117454997364431555879152753207690386829649727365554604690998152599249857604086683462035852926309625995633078810107348688217967082128503824043958674309938281399051602490354117456090925260764736403134877354754272450801311348393447175369068403653399/10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 -6625162776704336009926148636593366840316312200358355445633375487804107363464632910138329350877968879343587536295789871395543585741760728556602436198705374857614015729141399602959062213517490289323896685511719648084060288787234014722191279217705389136603793635101124327455519124273930677430564174024961532063731/10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"""

@testset "read_witness_data" begin
    dir = mktempdir()

    @testset "real Bertini MPType 2 witness_data for circle" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1]; variables = [x, y])
        path = joinpath(dir, "circle_witness_data")
        write(path, REAL_BERTINI_CIRCLE)

        W = read_witness_data(path, F)
        @test W isa WitnessSet
        @test dim(W) == 1
        @test codim(W) == 1
        @test degree(W) == 2
        @test return_code(W) == WitnessSetCode.SUCCESS
        @test irreducibility(W) == Irreducibility.UNKNOWN
        @test isempty(inconclusive_points(W))
        @test statistics(W) == (;
            lost_paths = 0, inconclusive_queries = 0, from_run = false, seed = UInt32(0),
        )

        E = extrinsic(subspace(W))
        for p in solutions(W)
            @test length(p) == 2
            @test norm(F(p)) < 1.0e-12
            @test norm(E.A * p - E.b) < 1.0e-12
        end

        tt = trace_test(W; executor = SerialExecutor(), seed = UInt32(1))
        @test return_code(tt) == TraceTestCode.COMPLETE

        m_in = membership(
            W, ComplexF64[1.0, 0.0];
            executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test return_code(m_in) == MembershipCode.MEMBER

        m_out = membership(
            W, ComplexF64[2.0, 0.0];
            executor = SerialExecutor(), seed = UInt32(2), show_progress = false,
        )
        @test return_code(m_out) == MembershipCode.NOT_MEMBER

        W_moved = move_slice(
            W, rand_subspace(2; codim = 1, seed = UInt32(3));
            executor = SerialExecutor(), seed = UInt32(3), show_progress = false,
        )
        @test degree(W_moved) == 2
        @test return_code(W_moved) == WitnessSetCode.SUCCESS
    end

    @testset "all MPType modes (0, 1, 2)" begin
        @polyvar x y
        F = System([x^2 + y^2 - 1]; variables = [x, y])
        # Slice 3 - 4x + 3y = 0 -> (x, y) = (0.6, -0.8) and... wait:
        # Use slice 4x - 3y = 0 -> (0.6, 0.8) and (-0.6, -0.8).
        h1 = 1.5 - 0.5im
        h2 = -0.25 + 1.25im
        B = ComplexF64[0.0 4.0 -3.0]
        blocks = [
            (;
                codim = 1,
                B,
                points = [
                    (; coords = h1 .* ComplexF64[1.0, 0.6, 0.8], component = 0),
                    (; coords = h2 .* ComplexF64[1.0, -0.6, -0.8], component = 0),
                ],
            ),
        ]
        for mp_type in (0, 1, 2)
            path = write_mock_witness_data(
                joinpath(dir, "circle_mp_$mp_type"), 3, blocks, mp_type,
            )
            W = read_witness_data(path, F)
            @test dim(W) == 1
            @test degree(W) == 2
            E = extrinsic(subspace(W))
            for p in solutions(W)
                @test norm(F(p)) < 1.0e-12
                @test norm(E.A * p - E.b) < 1.0e-12
            end
            @test isapprox(solutions(W)[1], ComplexF64[0.6, 0.8]; atol = 1.0e-12)
            @test isapprox(solutions(W)[2], ComplexF64[-0.6, -0.8]; atol = 1.0e-12)
        end
    end

    @testset "multi-dimension, multi-component, dim 0, and singularity filter" begin
        @polyvar x y z
        # Union of plane z = 0 (dim 2), two lines (x = 1, y = 2) and (x = -1, y = 2) (dim 1),
        # and isolated point (0, 0, 5) (dim 0).
        F = System(
            [
                z * (x^2 - 1) * x,
                z * (y - 2) * y,
                z * (x^2 - 1) * (z - 5),
            ];
            variables = [x, y, z],
        )

        # dim 2 (codim 1): slice x - 1 = 0, y - 2 = 0 -> (1, 2, 0)
        B_dim2 = ComplexF64[-1.0 1.0 0.0 0.0; -2.0 0.0 1.0 0.0]
        # dim 1 (codim 2): slice z - 3 = 0 -> (1, 2, 3) [comp 0, nonsing], (-1, 2, 3) [comp 1, nonsing],
        # plus a singular point on comp 1.
        B_dim1 = ComplexF64[-3.0 0.0 0.0 1.0]
        # dim 0 (codim 3): no slice rows (0 x 4) -> (0, 0, 5)
        B_dim0 = zeros(ComplexF64, 0, 4)

        blocks = [
            (;
                codim = 1,
                B = B_dim2,
                points = [(; coords = ComplexF64[2.0, 2.0, 4.0, 0.0], component = 0, type = 10)],
            ),
            (;
                codim = 2,
                B = B_dim1,
                points = [
                    (; coords = ComplexF64[1.0, 1.0, 2.0, 3.0], component = 0, type = 10),
                    (; coords = ComplexF64[3.0, -3.0, 6.0, 9.0], component = 1, type = 10),
                    (; coords = ComplexF64[1.0, -1.0, 2.0, 3.0], component = 1, type = 15),
                ],
            ),
            (;
                codim = 3,
                B = B_dim0,
                points = [(; coords = ComplexF64[0.5, 0.0, 0.0, 2.5], component = 0, type = 10)],
            ),
        ]
        # Include non-empty randomization matrices A and exponent matrices W to exercise skipping.
        A_mats = [
            ComplexF64[1.0 + 2.0im -3.0 + 0.5im],
            ComplexF64[2.0 0.0; 0.0 -1.0im],
            zeros(ComplexF64, 3, 0),
        ]
        path = write_mock_witness_data(joinpath(dir, "multi_dim"), 4, blocks, 2; A_mats)

        # Multiple dimensions without dim/codim must fail clearly.
        @test_throws ArgumentError read_witness_data(path, F)

        W2 = read_witness_data(path, F; dim = 2)
        @test dim(W2) == 2 && codim(W2) == 1 && degree(W2) == 1
        @test isapprox(solutions(W2)[1], ComplexF64[1.0, 2.0, 0.0]; atol = 1.0e-12)

        W2_by_codim = read_witness_data(path, F; codim = 1)
        @test dim(W2_by_codim) == 2 && degree(W2_by_codim) == 1

        # Default singularity = NONSINGULAR drops the type-15 point.
        W1 = read_witness_data(path, F; dim = 1)
        @test dim(W1) == 1 && codim(W1) == 2 && degree(W1) == 2

        W1_any = read_witness_data(path, F; dim = 1, singularity = Singularity.ANY)
        @test degree(W1_any) == 3

        W1_sing = read_witness_data(path, F; dim = 1, singularity = Singularity.SINGULAR)
        @test degree(W1_sing) == 1
        @test isapprox(solutions(W1_sing)[1], ComplexF64[-1.0, 2.0, 3.0]; atol = 1.0e-12)

        # Component selection.
        W1_c0 = read_witness_data(path, F; dim = 1, component = 0)
        @test degree(W1_c0) == 1
        @test isapprox(solutions(W1_c0)[1], ComplexF64[1.0, 2.0, 3.0]; atol = 1.0e-12)

        W1_c1 = read_witness_data(path, F; dim = 1, component = 1, singularity = Singularity.ANY)
        @test degree(W1_c1) == 2

        @test_throws ArgumentError read_witness_data(path, F; dim = 1, component = 5)

        # Dimension 0 (0-row slice).
        W0 = read_witness_data(path, F; dim = 0)
        @test dim(W0) == 0 && codim(W0) == 3 && degree(W0) == 1
        @test isapprox(solutions(W0)[1], ComplexF64[0.0, 0.0, 5.0]; atol = 1.0e-12)
    end

    @testset "projective hom_variable_group and affine cone of homogeneous system" begin
        @polyvar x y z w
        F = System([x^2 + y^2 + z^2 - w^2]; variables = [x, y, z, w])

        # Projective: num_vars == 4, codim = 1 -> dim = 2, slice B is 2 x 4 linear (y = 0, z = 0).
        # Points on F = 0, y = 0, z = 0: [1, 0, 0, 1] and [1, 0, 0, -1].
        B_proj = ComplexF64[
            0.0 1.0 0.0 0.0
            0.0 0.0 1.0 0.0
        ]
        proj_blocks = [
            (;
                codim = 1,
                B = B_proj,
                points = [
                    (; coords = ComplexF64[1.0, 0.0, 0.0, 1.0], component = 0),
                    (; coords = ComplexF64[1.0, 0.0, 0.0, -1.0], component = 0),
                ],
            ),
        ]
        proj_path = write_mock_witness_data(joinpath(dir, "proj_sphere"), 4, proj_blocks, 0)
        Wp = read_witness_data(proj_path, F)
        @test dim(Wp) == 2
        @test codim(Wp) == 1
        @test degree(Wp) == 2
        @test is_linear(subspace(Wp))
        for p in solutions(Wp)
            @test length(p) == 4
            @test norm(F(p)) < 1.0e-12
            @test norm(extrinsic(subspace(Wp)).A * p) < 1.0e-12
        end
        @test return_code(
            trace_test(Wp; executor = SerialExecutor(), seed = UInt32(5))
        ) == TraceTestCode.COMPLETE

        # Affine cone of homogeneous F: num_vars == 5, codim = 1 -> affine dim = 3.
        B_cone = ComplexF64[
            0.0 0.0 1.0 0.0 0.0
            0.0 0.0 0.0 1.0 0.0
            -1.0 0.0 0.0 0.0 1.0
        ]
        cone_blocks = [
            (;
                codim = 1,
                B = B_cone,
                points = [
                    (; coords = ComplexF64[2.0, 2.0, 0.0, 0.0, 2.0], component = 0),
                    (; coords = ComplexF64[2.0, -2.0, 0.0, 0.0, 2.0], component = 0),
                ],
            ),
        ]
        cone_path = write_mock_witness_data(joinpath(dir, "cone_sphere"), 5, cone_blocks, 2)
        Wc = read_witness_data(cone_path, F)
        @test dim(Wc) == 3
        @test codim(Wc) == 1
        @test degree(Wc) == 2
        @test !is_linear(subspace(Wc))
    end

    @testset "validation and error cases" begin
        @polyvar x y p
        F = System([x^2 + y^2 - 1]; variables = [x, y])
        Fp = System([x^2 + y^2 - p]; variables = [x, y], parameters = [p])
        path = joinpath(dir, "circle_ok")
        write(path, REAL_BERTINI_CIRCLE)

        # Mutually exclusive dim/codim, negative options, parametric system.
        @test_throws ArgumentError read_witness_data(path, F; dim = 1, codim = 1)
        @test_throws ArgumentError read_witness_data(path, F; dim = -1)
        @test_throws ArgumentError read_witness_data(path, F; codim = -1)
        @test_throws ArgumentError read_witness_data(path, F; component = -1)
        @test_throws ArgumentError read_witness_data(path, Fp)
        @test_throws ArgumentError read_witness_data(path, F; dim = 2)
        @test_throws ArgumentError read_witness_data(path, F; codim = 2)

        # Affine F cannot use projective num_vars == nvariables(F).
        proj_bad = write_mock_witness_data(
            joinpath(dir, "affine_without_hom"),
            2,
            [(; codim = 1, B = zeros(ComplexF64, 0, 2), points = [(; coords = ComplexF64[1.0, 0.0])])],
            0,
        )
        @test_throws ArgumentError read_witness_data(proj_bad, F)

        # Wrong variable count.
        wrong_vars = write_mock_witness_data(
            joinpath(dir, "wrong_vars"),
            5,
            [(; codim = 1, B = zeros(ComplexF64, 3, 5), points = [(; coords = ones(ComplexF64, 5))])],
            0,
        )
        @test_throws ArgumentError read_witness_data(wrong_vars, F)

        # Zero homogenizing coordinate (point at infinity).
        inf_path = write_mock_witness_data(
            joinpath(dir, "at_infinity"),
            3,
            [
                (;
                    codim = 1,
                    B = ComplexF64[0.0 1.0 0.0],
                    points = [(; coords = ComplexF64[0.0, 1.0, 0.0])],
                ),
            ],
            0,
        )
        @test_throws ArgumentError read_witness_data(inf_path, F)

        # Non-finite coordinate.
        nan_path = write_mock_witness_data(
            joinpath(dir, "nan_pt"),
            3,
            [
                (;
                    codim = 1,
                    B = ComplexF64[0.0 1.0 0.0],
                    points = [(; coords = ComplexF64[1.0, NaN, 0.0])],
                ),
            ],
            0,
        )
        @test_throws ArgumentError read_witness_data(nan_path, F)

        # Empty file, 0 codimensions, bad sentinel, bad MPType.
        bad_path = joinpath(dir, "malformed")
        write(bad_path, "")
        @test_throws ArgumentError read_witness_data(bad_path, F)

        write(bad_path, "3\n0\n-1\n0\n")
        @test_throws ArgumentError read_witness_data(bad_path, F)

        write(bad_path, replace(REAL_BERTINI_CIRCLE, "\n-1\n" => "\n99\n"; count = 1))
        @test_throws ArgumentError read_witness_data(bad_path, F)

        write(bad_path, replace(REAL_BERTINI_CIRCLE, "-1\n\n2\n" => "-1\n\n7\n"; count = 1))
        @test_throws ArgumentError read_witness_data(bad_path, F)
    end
end
