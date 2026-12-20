# SAGBI homotopy algorithm and solver integration with HomotopyContinuationCore.

"""
    SagbiCode

Scoped status enum returned by [`return_code`](@ref) on a [`SagbiResult`](@ref):
* `SagbiCode.SUCCESS`: tracking completed with no degree mismatch detected.
* `SagbiCode.DEGREE_DROP`: `check_degree = true` found `map_degree < monomial_map_degree`.
* `SagbiCode.NON_OPTIMAL_DEGREE`: `check_degree = true` found `map_degree > monomial_map_degree`.
"""
@enumx SagbiCode begin
    SUCCESS
    DEGREE_DROP
    NON_OPTIMAL_DEGREE
end

"""
    Sagbi(; weight = Int[], check_degree = false, include_base_locus = false,
          vary_linear_part = false, only_torus = true,
          compile = CompileMode.INTERPRETED,
          tracker_options = TrackerOptions(), endgame_options = EndgameOptions())

Algorithm that solves a [`SagbiSystem`](@ref) by deforming its basis polynomials
to their `weight`-leading monomials, solving the resulting sparse toric system
with `Polyhedral`, and tracking those start solutions along a smooth complex
deformation arc back to the target system.

## Options
* `weight = Int[]`: integer weight vector (min-convention). When empty, a SAGBI
  weight is detected automatically via [`detect_sagbi_weight`](@ref).
* `check_degree = false`: when `true`, compares [`map_degree`](@ref) and
  [`monomial_map_degree`](@ref) and records `SagbiCode.DEGREE_DROP` or
  `SagbiCode.NON_OPTIMAL_DEGREE` if they differ.
* `include_base_locus = false`: when `true`, also solves the base locus
  `B_r(x) = 0` of each block and merges verified isolated solutions.
* `vary_linear_part = false`: when `true`, randomizes the linear equations at
  the start system `t = 1` and linearly interpolates to the target equations at
  `t = 0`. Useful for special (non-generic) linear sections.
* `only_torus = true`: whether the toric start system tracks only torus
  solutions (`mixed_volume` paths).
* `compile = CompileMode.INTERPRETED`: evaluation backend passed to `System`,
  `Homotopy`, and the shared basis evaluator.
"""
struct Sagbi <: AbstractAlgorithm
    weight::Vector{Int}
    check_degree::Bool
    include_base_locus::Bool
    vary_linear_part::Bool
    only_torus::Bool
    compile::CompileMode.T
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

function Sagbi(;
        weight::AbstractVector{<:Integer} = Int[],
        check_degree::Bool = false,
        include_base_locus::Bool = false,
        vary_linear_part::Bool = false,
        only_torus::Bool = true,
        compile::CompileMode.T = CompileMode.INTERPRETED,
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
    )::Sagbi
    return Sagbi(
        Int[Int(w) for w in weight],
        check_degree,
        include_base_locus,
        vary_linear_part,
        only_torus,
        compile,
        tracker_options,
        endgame_options,
    )
end

algorithm_tracker_options(alg::Sagbi)::TrackerOptions = alg.tracker_options
algorithm_endgame_options(alg::Sagbi)::EndgameOptions = alg.endgame_options

"""
    SagbiResult

Result of solving a [`SagbiSystem`](@ref) with [`Sagbi`](@ref).
Access solutions with [`solutions`](@ref), the underlying homotopy tracking
result with [`homotopy_result`](@ref), the weight vector with [`weight`](@ref),
base-locus solutions with [`base_locus_solutions`](@ref), and the status code
with [`return_code`](@ref).
"""
struct SagbiResult
    result::Result
    weight::Vector{Int}
    base_locus_solutions::Vector{Vector{ComplexF64}}
    map_degree::Int
    monomial_map_degree::Int
    code::SagbiCode.T
end

"""
    homotopy_result(r::SagbiResult) -> Result

Return the underlying `HomotopyContinuationCore.Result` from tracking the SAGBI homotopy.
"""
homotopy_result(r::SagbiResult)::Result = r.result

weight(r::SagbiResult)::Vector{Int} = r.weight

"""
    base_locus_solutions(r::SagbiResult) -> Vector{Vector{ComplexF64}}

Return isolated solutions recovered from the base locus (empty unless
`include_base_locus = true`).
"""
base_locus_solutions(r::SagbiResult)::Vector{Vector{ComplexF64}} = r.base_locus_solutions

return_code(r::SagbiResult)::SagbiCode.T = r.code

function solutions(
        r::SagbiResult;
        only_real::Bool = false,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Vector{Vector{ComplexF64}}
    sols = solutions(r.result; only_real = only_real, real_tol = real_tol)
    isempty(r.base_locus_solutions) && return sols
    if only_real
        bl = Vector{ComplexF64}[
            x for x in r.base_locus_solutions if all(z -> isfinite(z) && abs(imag(z)) <= real_tol, x)
        ]
        return vcat(sols, bl)
    end
    return vcat(sols, r.base_locus_solutions)
end

function nsolutions(
        r::SagbiResult;
        only_real::Bool = false,
        real_tol::Float64 = DEFAULT_REAL_TOL,
    )::Int
    return length(solutions(r; only_real = only_real, real_tol = real_tol))
end

function Base.show(io::IO, r::SagbiResult)
    print(
        io, "SagbiResult(", r.code, ", ", nsolutions(r),
        " solution(s), weight = ", r.weight, ")",
    )
    return nothing
end

solve(S::SagbiSystem, run::RunSettings)::SagbiResult = solve(S, Sagbi(), run)

function build_linear_block(
        A::Matrix{ComplexF64}, B::Vector{Expression},
    )::Vector{Expression}
    d, k = size(A)
    eqs = Vector{Expression}(undef, d)
    for i in 1:d
        acc = Expression(0)
        first_term = true
        for j in 1:k
            c = A[i, j]
            iszero(c) && continue
            c_expr = isreal(c) ? Expression(real(c)) : Expression(c)
            term = c_expr * B[j]
            if first_term
                acc = term
                first_term = false
            else
                acc = acc + term
            end
        end
        eqs[i] = acc
    end
    return eqs
end

function solve(S::SagbiSystem, alg::Sagbi, run::RunSettings)::SagbiResult
    n = nvariables(S)
    m = nblocks(S)

    # Deduplicate symbolic `exponents_coefficients` across weight detection,
    # degree checks, toric start construction, and homotopy deformation.
    ec_cache = Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}}()

    # 1. Resolve weight vector
    w = if isempty(alg.weight)
        det = detect_sagbi_weight_from_cache(S.basis, S.variables, ec_cache, true)
        return_code(det) == SagbiWeightCode.FOUND || throw(
            ArgumentError("no weight vector realizing a SAGBI basis was found for the given basis."),
        )
        weight(det)
    else
        check_weight_length(S.variables, alg.weight)
        copy(alg.weight)
    end

    rng = Random.MersenneTwister(seed(run))

    # 2. Optional degree check
    d_map = -1
    d_mon = -1
    code = SagbiCode.SUCCESS
    if alg.check_degree
        d_mon = monomial_map_degree_from_cache(S.basis, w, S.variables, ec_cache)
        d_map = map_degree_run(S.basis, S.variables, RunSettings(run; seed = rand(rng, UInt32), show_progress = false, nested = true))
        if d_mon < d_map
            code = SagbiCode.DEGREE_DROP
        elseif d_mon > d_map
            code = SagbiCode.NON_OPTIMAL_DEGREE
        end
    end

    # 3. Construct toric start system F0 (at t = 1) and SAGBI homotopy H(x, t).
    #    Use a well-conditioned imaginary arc u(t) = (1 - t)(1 + i*eta*t) with
    #    |eta| in [0.4, 0.7] so |u'(0)|, |u'(1)| >= 1.07 and Im(u(t)) != 0 on (0, 1).
    @unique_var u_var
    η = (rand(rng, Bool) ? 1.0 : -1.0) * (0.4 + 0.3 * rand(rng))
    γ = ComplexF64(0.0, η)
    ζ = alg.vary_linear_part ? random_gamma(rng) : complex(1.0)

    # Count unique basis elements and total linear nonzeros to choose between:
    # - Direct `Homotopy` (uses Core's `ParameterHomotopy` + CSE;
    #   up to 8x faster on sparse / multi-block systems)
    # - `SharedSagbiHomotopy` (avoids n-fold basis duplication on dense systems like Gr(k, m))
    uniq_basis = Set{Expression}()
    nnz_linear = 0
    for r in 1:m
        for p in S.basis[r]
            push!(uniq_basis, p)
        end
        nnz_linear += alg.vary_linear_part ? length(S.coefficients[r]) : count(!iszero, S.coefficients[r])
    end
    use_direct_homotopy = nnz_linear <= 6 * length(uniq_basis) ||
        (executor(run) isa GPUExecutor && n <= 64)

    lead_cache = Dict{Expression, Expression}()
    start_eqs = Expression[]
    A0_blocks = Vector{Matrix{ComplexF64}}(undef, m)
    A1_blocks = Vector{Matrix{ComplexF64}}(undef, m)
    for r in 1:m
        B_r = S.basis[r]
        A_r = S.coefficients[r]
        init_r = Expression[
            get!(lead_cache, p) do
                E, C = get!(ec_cache, p) do
                    exponents_coefficients(p, S.variables)
                end
                leading_monomial_from_ec(E, C, S.variables, w, p)
            end for p in B_r
        ]
        if alg.vary_linear_part
            A0_r = randn(rng, ComplexF64, size(A_r)...)
            A1_r = ζ .* A_r
            A0_blocks[r] = A0_r
            A1_blocks[r] = A1_r
            append!(start_eqs, build_linear_block(A0_r, init_r))
        else
            A0_blocks[r] = A_r
            A1_blocks[r] = A_r
            append!(start_eqs, build_linear_block(A_r, init_r))
        end
    end

    F0 = System(start_eqs; variables = S.variables, compile = alg.compile)
    start_seed = rand(rng, UInt32)
    start_res = HomotopyContinuationCore.solve(
        F0,
        Polyhedral(;
            only_torus = alg.only_torus,
            tracker_options = alg.tracker_options,
            endgame_options = alg.endgame_options,
        ),
        RunSettings(run; seed = start_seed, show_progress = false, nested = true),
    )
    start_sols = Vector{ComplexF64}[
        solution(pr) for pr in results(start_res; singularity = Singularity.ANY)
    ]

    track_seed = rand(rng, UInt32)
    res = if use_direct_homotopy
        @unique_var t_var
        u_arc = (Expression(1) - t_var) * (Expression(1) + Expression(γ) * t_var)
        deformed_cache = Dict{Expression, Expression}()
        direct_eqs = Expression[]
        for r in 1:m
            B_r = S.basis[r]
            B_def_r = Expression[
                get!(deformed_cache, p) do
                    E, C = get!(ec_cache, p) do
                        exponents_coefficients(p, S.variables)
                    end
                    weight_deformation_from_ec(E, C, S.variables, w, u_arc)
                end for p in B_r
            ]
            if alg.vary_linear_part
                eq0 = build_linear_block(A0_blocks[r], B_def_r)
                eq1 = build_linear_block(A1_blocks[r], B_def_r)
                for i in eachindex(eq0)
                    push!(direct_eqs, t_var * eq0[i] + (Expression(1) - t_var) * eq1[i])
                end
            else
                append!(direct_eqs, build_linear_block(A0_blocks[r], B_def_r))
            end
        end
        H_direct = Homotopy(direct_eqs, t_var; variables = S.variables, compile = alg.compile)
        HomotopyContinuationCore.solve(
            H_direct,
            Continuation(
                start_sols;
                tracker_options = alg.tracker_options,
                endgame_options = alg.endgame_options,
            ),
            RunSettings(run; seed = track_seed),
        )
    else
        kernels, block_basis_indices = build_shared_basis(S, w, u_var, alg.compile, ec_cache)
        k_uniq = size(kernels)[1]
        blocks = Vector{LinearBlock}(undef, m)
        row_off = 0
        for r in 1:m
            A0_r = A0_blocks[r]
            A1_r = A1_blocks[r]
            nr = size(A0_r, 1)
            dA_r = alg.vary_linear_part ? (A0_r .- A1_r) : zeros(ComplexF64, size(A0_r))
            blocks[r] = LinearBlock(
                row_off, nr, block_basis_indices[r], A0_r, A1_r, dA_r, n, k_uniq,
            )
            row_off += nr
        end
        H = SharedSagbiHomotopy(n, γ, kernels, blocks, alg.vary_linear_part)
        HomotopyContinuationCore.solve(
            H,
            Continuation(
                start_sols;
                tracker_options = alg.tracker_options,
                endgame_options = alg.endgame_options,
            ),
            RunSettings(run; seed = track_seed),
        )
    end

    # 6. Optional base-locus recovery with deduplication via UniquePoints
    base_sols = Vector{ComplexF64}[]
    if alg.include_base_locus
        F_target = System(S)
        F_eval = system_evaluator(F_target)
        x_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
        r_buf = FSVec{ComplexF64}(zeros(ComplexF64, size(F_eval)[1]))
        up = UniquePoints(n)
        next_id = 0
        for pr in results(res; singularity = Singularity.ANY)
            _, added = add_point!(up, solution(pr), next_id + 1, 1.0e-6)
            added && (next_id += 1)
        end
        for r in 1:m
            length(S.basis[r]) < n && continue
            B_sys = System(S.basis[r]; variables = S.variables)
            bl_seed = rand(rng, UInt32)
            bl_res = HomotopyContinuationCore.solve(
                B_sys,
                Polyhedral(;
                    only_torus = alg.only_torus,
                    excess_residual_tol = 1.0e-6,
                    tracker_options = alg.tracker_options,
                    endgame_options = alg.endgame_options,
                ),
                RunSettings(run; seed = bl_seed, show_progress = false, nested = true),
            )
            for pr in results(bl_res; singularity = Singularity.ANY)
                x = solution(pr)
                all(isfinite, x) || continue
                if alg.only_torus && any(z -> abs(z) < 1.0e-10, x)
                    continue
                end
                copyto!(x_buf, x)
                evaluate!(r_buf, F_eval, x_buf, EMPTY_PARAMS)
                res_norm = maximum(abs, r_buf)
                isfinite(res_norm) && res_norm < 1.0e-8 || continue
                _, added = add_point!(up, x, next_id + 1, 1.0e-6)
                if added
                    next_id += 1
                    push!(base_sols, x)
                end
            end
        end
    end

    return SagbiResult(res, w, base_sols, d_map, d_mon, code)
end
