"""
    DeflationResult

Result of [`deflate`](@ref) at a singular point `x₀` of a polynomial system `F`:
a deflated system whose solution set projects onto the component of `V(F)` through
`x₀`, together with the lifted point `solution(d)`.

Inspect with [`system`](@ref), [`solution`](@ref), [`dim`](@ref),
[`deflations`](@ref), [`is_success`](@ref) and
[`statistics`](@ref). The first `nvariables(F)` entries of `solution(d)` are the
original ambient coordinates.
"""
struct DeflationResult
    system::System
    solution::Vector{ComplexF64}
    dim::Int
    deflations::Int
    regular::Bool
    seed::UInt32
end

system(d::DeflationResult)::System = d.system
solution(d::DeflationResult)::Vector{ComplexF64} = d.solution
dim(d::DeflationResult)::Int = d.dim
is_success(d::DeflationResult)::Bool = d.regular
statistics(d::DeflationResult)::@NamedTuple{seed::UInt32} = (; seed = d.seed)

"""
    deflations(d::DeflationResult) -> Int

The number of Leykin-Verschelde-Zhao deflation steps applied to obtain `d`.
"""
deflations(d::DeflationResult)::Int = d.deflations

function Base.show(io::IO, d::DeflationResult)
    status = d.regular ? "regular" : "singular"
    print(
        io, "DeflationResult ($status after $(d.deflations) deflation",
        d.deflations == 1 ? "" : "s", ", dim $(d.dim), ",
        nvariables(d.system), " variables)",
    )
    return nothing
end

function numerical_rank(J::AbstractMatrix{ComplexF64}, tol::Float64)::Int
    any(!isfinite, J) && return 0
    sv = LA.svdvals(J)
    isempty(sv) && return 0
    scale = max(1.0, sv[1])
    return count(σ -> σ > tol * scale, sv)
end

function lift_subspace(L::AffineSubspace, target_dim::Int)::AffineSubspace{ComplexF64}
    E = extrinsic(L)
    k, n = size(E.A)
    A = zeros(ComplexF64, k, target_dim)
    @inbounds A[:, 1:n] .= E.A
    return AffineSubspace(ExtrinsicDescription(A, ComplexF64.(E.b); orthonormal = true))
end

# Samples dense affine slices in the original `1:ambient_vars` coordinates and lifts
# them with zero multiplier columns so intermediate monodromy slices never constrain
# `λ(x)` even when the user's base slice has sparse or zero entries.
struct LiftedSubspaceSampler
    ambient_vars::Int
    total_vars::Int
end

function (s::LiftedSubspaceSampler)(
        rng::Random.AbstractRNG, L::AffineSubspace,
    )::AffineSubspace{ComplexF64}
    L_orig = rand_subspace(rng, s.ambient_vars; codim = codim(L), linear = false)
    return lift_subspace(L_orig, s.total_vars)
end

function lvz_deflation_step(
        F::System, z::Vector{ComplexF64}, J::Matrix{ComplexF64}, r::Int,
        stage::Int, rng::Random.MersenneTwister,
    )::Tuple{Bool, System, Vector{ComplexF64}}
    N = nvariables(F)
    r < N || return (false, F, z)
    k = r + 1
    # Structured multiplier matrix `B = P * [I_k; R]` (`B = I_N` for corank 1): preserves
    # Zariski-open genericity while preventing O(N^s) dense expression blowup across stages.
    if k == N
        JB = J
        perm = Int[]
        R = Matrix{ComplexF64}(undef, 0, 0)
    else
        perm = Random.randperm(rng, N)
        R = Matrix{ComplexF64}(undef, N - k, k)
        Random.randn!(rng, R)
        JB = J[:, @view perm[1:k]]
        LA.mul!(JB, (@view J[:, @view perm[(k + 1):N]]), R, one(ComplexF64), one(ComplexF64))
    end
    any(!isfinite, JB) && return (false, F, z)

    svd_JB = LA.svd(JB; full = size(JB, 1) < k)
    v = Vector{ComplexF64}(svd_JB.V[:, end])

    h = Vector{ComplexF64}(undef, k)
    denom = zero(ComplexF64)
    for _ in 1:5
        Random.randn!(rng, h)
        acc = zero(ComplexF64)
        for j in 1:k
            acc += h[j] * v[j]
        end
        denom = acc
        abs(denom) > 1.0e-12 && break
    end
    (isfinite(denom) && abs(denom) > 1.0e-12) || return (false, F, z)
    λ₀ = v ./ denom
    all(isfinite, λ₀) || return (false, F, z)

    vars = collect(variables(F))
    eqs = collect(expressions(F))
    λ_vars = Expression[]
    sizehint!(λ_vars, k)
    for j in 1:k
        push!(λ_vars, unique_variable(Symbol("λ_", stage, "_", j), vars, λ_vars))
    end

    Bλ = Vector{Expression}(undef, N)
    if k == N
        @inbounds for j in 1:N
            Bλ[j] = λ_vars[j]
        end
    else
        @inbounds for l in 1:k
            Bλ[perm[l]] = λ_vars[l]
        end
        @inbounds for row_idx in 1:(N - k)
            acc = Expression(0)
            for l in 1:k
                acc += R[row_idx, l] * λ_vars[l]
            end
            Bλ[perm[k + row_idx]] = acc
        end
    end

    all_eqs = Expression[]
    sizehint!(all_eqs, 2 * length(eqs) + 1)
    append!(all_eqs, eqs)
    for f in eqs
        row = Expression(0)
        for j in 1:N
            df = differentiate(f, vars[j])
            iszero(df) && continue
            row += df * Bλ[j]
        end
        push!(all_eqs, row)
    end
    h_eq = Expression(-1)
    for l in 1:k
        h_eq += h[l] * λ_vars[l]
    end
    push!(all_eqs, h_eq)

    all_vars = Expression[]
    sizehint!(all_vars, N + k)
    append!(all_vars, vars)
    append!(all_vars, λ_vars)

    F_next = System(all_eqs; variables = all_vars)
    z_next = copy(z)
    append!(z_next, λ₀)
    return (true, F_next, z_next)
end

function refine_deflated_point(
        F::System,
        z::Vector{ComplexF64},
        L::AffineSubspace{ComplexF64},
        d::Int,
    )::Tuple{Bool, Vector{ComplexF64}}
    N = nvariables(F)
    S = if d == 0
        F
    else
        L_lifted = ambient_dim(L) == N ? L : lift_subspace(L, N)
        rebuild_sliced(F, L_lifted, AffineChart())
    end
    ev = system_evaluator(S)
    m, n = size(ev)
    x_buf = FSVec{ComplexF64}(zeros(ComplexF64, n))
    r_buf = FSVec{ComplexF64}(zeros(ComplexF64, m))
    cache = NewtonCache(S)
    copyto!(x_buf, z)
    evaluate!(r_buf, ev, x_buf, EMPTY_PARAMS)
    z_best = z
    res_best = LA.norm(r_buf)
    converged = false
    for _ in 1:5
        nr = newton(cache, z_best; atol = 1.0e-12, max_iters = 30, extended_precision = true)
        z_ref = Vector{ComplexF64}(solution(nr))
        res_ref = if all(isfinite, z_ref)
            copyto!(x_buf, z_ref)
            evaluate!(r_buf, ev, x_buf, EMPTY_PARAMS)
            LA.norm(r_buf)
        else
            Inf
        end
        improved = isfinite(res_ref) && (!isfinite(res_best) || res_ref < 0.5 * res_best)
        if isfinite(res_ref) && (!isfinite(res_best) || res_ref <= res_best)
            z_best = z_ref
            res_best = res_ref
        end
        if is_success(nr) && isfinite(res_best) && res_best < 1.0e-8
            converged = true
            break
        end
        improved || break
    end
    return (converged, z_best)
end

function deflate_core(
        F::System,
        x₀::Vector{ComplexF64},
        L_ref::AffineSubspace{ComplexF64},
        d::Int,
        max_deflations::Int,
        tol::Float64,
        rng::Random.MersenneTwister,
        s::UInt32,
    )::DeflationResult
    F_curr = F
    z_curr = copy(x₀)

    for stage in 0:max_deflations
        J = jacobian(F_curr, z_curr)
        r = numerical_rank(J, tol)
        target_rank = nvariables(F_curr) - d
        if r >= target_rank
            # Refine on the affine slice before accepting regularity: a noisy
            # starting point near a singular component can look full-rank until
            # Newton moves it onto the singular locus, whereas a non-root critical
            # point stays full-rank after deflation with a non-zero residual.
            converged, z_curr = refine_deflated_point(F_curr, z_curr, L_ref, d)
            J = jacobian(F_curr, z_curr)
            r = numerical_rank(J, tol)
            if r >= target_rank
                return DeflationResult(F_curr, z_curr, d, stage, converged, s)
            end
        end
        stage == max_deflations && break
        ok, F_next, z_next = lvz_deflation_step(F_curr, z_curr, J, r, stage + 1, rng)
        ok || return DeflationResult(F_curr, z_curr, d, stage, false, s)
        F_curr = F_next
        z_curr = z_next
    end

    return DeflationResult(F_curr, z_curr, d, max_deflations, false, s)
end

"""
    deflate(F, x₀; dim = 0, max_deflations = 5, rank_tol = 1e-6, run...) -> DeflationResult
    deflate(F, L::AffineSubspace, x₀; max_deflations = 5, rank_tol = 1e-6, tracker_options = TrackerOptions(), monodromy_options = MonodromyOptions(), run...) -> WitnessSet

Regularize the polynomial system `F` at a singular point `x₀` by
Leykin-Verschelde-Zhao deflation.

With a point `x₀` alone, applies up to `max_deflations` deflation stages until
the Jacobian of the deflated system has rank `nvariables - dim` at the lifted
point, and returns a [`DeflationResult`](@ref).

With an affine linear slice `L` of complementary dimension (`dim = codim(L)`),
deflates `F` at the singular witness point `x₀ ∈ V(F) ∩ L`, lifts `L` to the
deflated ambient space, refines the lifted point on the slice, and computes a
regular [`WitnessSet`](@ref) for the deflated component via [`Monodromy`](@ref)
when `dim > 0`.
"""
function deflate(
        F_in::SystemInput,
        x₀::AbstractVector{<:Number};
        dim::Integer = 0,
        max_deflations::Integer = 5,
        rank_tol::Real = 1.0e-6,
        run...,
    )::DeflationResult
    F = as_system(F_in)
    check_witness_system(F, "`deflate`")
    n = nvariables(F)
    length(x₀) == n || throw(
        ArgumentError("`x₀` has length $(length(x₀)), but the system has $n variables."),
    )
    all(isfinite, x₀) || throw(ArgumentError("`x₀` must have finite coordinates."))
    check_option(0 <= dim < n, :dim, dim, "in 0:$(n - 1)")
    check_option(max_deflations >= 0, :max_deflations, max_deflations, "non-negative")
    check_option(0 < rank_tol < 1, :rank_tol, rank_tol, "in (0, 1)")

    rs = RunSettings(; run...)
    s = seed(rs)
    rng = Random.MersenneTwister(s)
    d = Int(dim)
    x = ComplexF64[ComplexF64(v) for v in x₀]
    L_ref = if d == 0
        full_subspace(n)
    else
        A = randn(rng, ComplexF64, d, n)
        AffineSubspace(A, A * x)
    end
    return deflate_core(F, x, L_ref, d, Int(max_deflations), Float64(rank_tol), rng, s)
end

function deflate(
        F_in::SystemInput,
        L::AffineSubspace,
        x₀::AbstractVector{<:Number};
        max_deflations::Integer = 5,
        rank_tol::Real = 1.0e-6,
        tracker_options::TrackerOptions = TrackerOptions(),
        monodromy_options::MonodromyOptions = MonodromyOptions(),
        run...,
    )::WitnessSet
    F = as_system(F_in)
    check_witness_system(F, "`deflate`")
    n = nvariables(F)
    ambient_dim(L) == n || throw(
        ArgumentError("the slice has ambient dimension $(ambient_dim(L)), but the system has $n variables."),
    )
    E = extrinsic(L)
    (all(isfinite, E.A) && all(isfinite, E.b)) || throw(
        ArgumentError("the slice must have finite full-rank extrinsic equations."),
    )
    (is_homogeneous(F) && is_linear(L)) && throw(
        ArgumentError("`deflate` operates in affine coordinates; pass a non-linear affine slice for a homogeneous system."),
    )
    length(x₀) == n || throw(
        ArgumentError("`x₀` has length $(length(x₀)), but the system has $n variables."),
    )
    all(isfinite, x₀) || throw(ArgumentError("`x₀` must have finite coordinates."))
    d = codim(L)
    check_option(0 <= d < n, :L, d, "codim in 0:$(n - 1)")
    check_option(max_deflations >= 0, :max_deflations, max_deflations, "non-negative")
    check_option(0 < rank_tol < 1, :rank_tol, rank_tol, "in (0, 1)")

    rs = RunSettings(; run...)
    s = seed(rs)
    rng = Random.MersenneTwister(s)
    x = ComplexF64[ComplexF64(v) for v in x₀]
    L_c = convert(AffineSubspace{ComplexF64}, L)

    res = deflate_core(F, x, L_c, d, Int(max_deflations), Float64(rank_tol), rng, s)
    F_def = system(res)
    N_def = nvariables(F_def)
    L_def = lift_subspace(L_c, N_def)
    if !is_success(res)
        return as_run_output(
            WitnessSet(
                F_def, L_def, Vector{Vector{ComplexF64}}();
                ambient_vars = n, geometry = Geometry.AFFINE, lost_paths = 1,
            ),
            s,
        )
    end

    z₀ = copy(solution(res))
    if d == 0
        return as_run_output(
            WitnessSet(F_def, L_def, [z₀]; ambient_vars = n, geometry = Geometry.AFFINE),
            s,
        )
    end

    sampler = LiftedSubspaceSampler(n, N_def)
    mr = solve(
        F_def,
        Monodromy(
            [z₀], L_def;
            tracker_options, monodromy_options,
            parameter_sampler = sampler,
            stop_on_trace_test = true,
            trace_tol = 1.0e-10,
            trace_vars = n,
        ),
        RunSettings(rs; seed = rand(rng, UInt32), show_progress = false, nested = true),
    )
    pts = solutions(mr)
    isempty(pts) && (pts = [z₀])
    if return_code(mr) == MonodromyCode.SUCCESS
        stopped = false
    else
        tt_opts, tt_run = trace_test_settings(;
            trace_tol = 1.0e-10,
            tracker_options,
            monodromy_options,
            executor = executor(rs),
            seed = rand(rng, UInt32),
            show_progress = false,
        )
        tt = trace_test_on_slice(F_def, L_def, pts, AffineChart(), rng, tt_opts, tt_run; trace_vars = n)
        stopped = return_code(tt) != TraceTestCode.COMPLETE
        !is_nested(rs) && stopped && @warn(
            "Deflated witness-set monodromy finished without passing its ambient trace test " *
                "(residual $(trace_residual(tt))): the witness set may be incomplete."
        )
    end
    return as_run_output(
        WitnessSet(
            F_def, L_def, pts;
            ambient_vars = n,
            geometry = Geometry.AFFINE,
            monodromy_stopped = stopped,
        ),
        s,
    )
end
