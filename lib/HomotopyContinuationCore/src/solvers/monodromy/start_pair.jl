# `p` is empty for a parameter-free system.
struct StartPair
    found::Bool
    x::Vector{ComplexF64}
    p::Vector{ComplexF64}
end

StartPair() = StartPair(false, ComplexF64[], ComplexF64[])
StartPair(x::Vector{ComplexF64}) = StartPair(true, x, ComplexF64[])
StartPair(x::Vector{ComplexF64}, p::Vector{ComplexF64}) = StartPair(true, x, p)

is_parameterized(pair::StartPair)::Bool = !isempty(pair.p)

"""
    find_start_pair(F; seed, max_tries = 1_000, atol = 1e-12, rtol = 1e-12) -> (; x, p)

A point `x` and parameters `p` with `F(x; p) = 0`, for a [`System`](@ref) or a
[`CompositionSystem`](@ref) `F`: a random `x` and the parameters solving the
linear system in them when `F` is linear in its parameters, otherwise a Newton
solve of the joint system in `(x, p)`. `p` is empty for a parameter-free `F`.
Every draw descends from `seed`, an integer in `0:typemax(UInt32)` drawn from the
system's entropy when not given. `atol` and `rtol` are the tolerances of the
Newton refinement of a found pair; `atol` is positive. Throws an `ErrorException`
when `max_tries` draws find no pair.
"""
function find_start_pair(
        F::Union{System, CompositionSystem};
        seed::Integer = random_seed(),
        max_tries::Int = 1_000,
        atol::Float64 = 1.0e-12,
        rtol::Float64 = 1.0e-12,
    )::@NamedTuple{x::Vector{ComplexF64}, p::Vector{ComplexF64}}
    s = checked_seed(seed)
    check_option(atol > 0, :atol, atol, "positive")
    pair = monodromy_start_pair(
        F, Random.MersenneTwister(s), max_tries, atol, rtol,
    )
    return (; pair.x, pair.p)
end

search_start_pair(
    F::System, rng::Random.AbstractRNG, max_tries::Int, atol::Float64, rtol::Float64,
)::StartPair = nparameters(F) == 0 ?
    parameter_free_start_pair(F, rng, max_tries, atol, rtol) :
    parameterized_start_pair(F, rng, max_tries, atol, rtol, system_evaluator(F))

search_start_pair(
    F::System, rng::Random.AbstractRNG, max_tries::Int, atol::Float64, rtol::Float64,
    ev::SystemEvaluator,
)::StartPair = nparameters(F) == 0 ?
    parameter_free_start_pair(F, rng, max_tries, atol, rtol) :
    parameterized_start_pair(F, rng, max_tries, atol, rtol, ev)

# A composition keeps no equations, so Newton runs on the joint system.
search_start_pair(
    C::CompositionSystem, rng::Random.AbstractRNG, max_tries::Int, atol::Float64,
    rtol::Float64,
)::StartPair = nparameters(C) == 0 ?
    parameter_free_start_pair(C, rng, max_tries, atol, rtol) :
    composition_start_pair(C, rng, max_tries, atol, rtol)

@noinline function monodromy_start_pair(
        F, rng::Random.AbstractRNG, max_tries::Int = 1_000, atol::Float64 = 1.0e-12,
        rtol::Float64 = 1.0e-12,
    )::StartPair
    pair = search_start_pair(F, rng, max_tries, atol, rtol)
    pair.found || error(
        "Cannot compute a start pair (x, p) for the system in $max_tries tries. " *
            "Pass start solutions and their parameters to `Monodromy(starts, p)`.",
    )
    return pair
end

@noinline function monodromy_start_pair(
        F::System, rng::Random.AbstractRNG, ev::SystemEvaluator,
        max_tries::Int = 1_000, atol::Float64 = 1.0e-12, rtol::Float64 = 1.0e-12,
    )::StartPair
    pair = search_start_pair(F, rng, max_tries, atol, rtol, ev)
    pair.found || error(
        "Cannot compute a start pair (x, p) for the system in $max_tries tries. " *
            "Pass start solutions and their parameters to `Monodromy(starts, p)`.",
    )
    return pair
end

@noinline function composition_start_pair(
        C::CompositionSystem, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
    )::StartPair
    n = nvariables(C)
    np = nparameters(C)
    joint_cache = newton_cache(
        SystemEvaluator(StartPairSystem(system_evaluator(C))),
    )
    cache = NewtonCache(C)
    for _ in 1:max_tries
        xp₀ = randn(rng, ComplexF64, n + np)
        res = newton_iterate(
            joint_cache, xp₀, EMPTY_PARAMS, 1.0e-8, 1.0e-8, 20, false,
            1.0, typemax(Int), Inf, Inf,
        )
        if res.return_code == NewtonCode.SUCCESS
            x = res.x[1:n]
            p = res.x[(n + 1):end]
            refined = newton(
                cache, x, p; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonCode.SUCCESS
                return StartPair(refined.x, p)
            end
        end
    end
    return StartPair()
end

@noinline function parameter_free_start_pair(
        F::SystemLike, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
    )::StartPair
    nvars = nvariables(F)
    cache = NewtonCache(F)
    for _ in 1:max_tries
        x₀ = randn(rng, ComplexF64, nvars)
        res = newton(cache, x₀; atol = 1.0e-8)
        if res.return_code == NewtonCode.SUCCESS
            refined = newton(
                cache, res.x; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonCode.SUCCESS
                return StartPair(refined.x)
            end
        end
    end
    return StartPair()
end

function is_linear_in_parameters(F::System)::Bool
    length(F.polys) <= nparameters(F) || return false
    params = collect(F.parameters)
    for f in F.polys
        is_polynomial(f, params) && degree(f, params) == 1 || return false
    end
    return true
end

@noinline function parameterized_start_pair(
        F::System, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
        ev::SystemEvaluator = system_evaluator(F),
    )::StartPair

    if is_linear_in_parameters(F)
        # Each attempt draws a fresh x₀, so a bad draw retries the fast path.
        for _ in 1:3
            pair = linear_in_params_start_pair(F, rng, ev)
            pair.found && return pair
        end
    end

    return joint_newton_start_pair(F, rng, max_tries, refine_atol, rtol)
end

@noinline function joint_newton_start_pair(
        F::System, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
    )::StartPair
    nvars = nvariables(F)
    np = nparameters(F)
    G = System(
        collect(F.polys);
        variables = [collect(F.variables); collect(F.parameters)],
    )
    cache = NewtonCache(G)
    F_cache = NewtonCache(F)
    for _ in 1:max_tries
        xp₀ = randn(rng, ComplexF64, nvars + np)
        res = newton(cache, xp₀; atol = 1.0e-8)
        if res.return_code == NewtonCode.SUCCESS
            x = res.x[1:nvars]
            p = res.x[(nvars + 1):end]
            refined = newton(
                F_cache, x, p; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonCode.SUCCESS
                return StartPair(refined.x, p)
            end
        end
    end
    return StartPair()
end

function symbolic_linear_row!(
        A::Matrix{ComplexF64}, b::Vector{ComplexF64}, i::Int, f::Expression,
        vars::Vector{Expression}, params::Vector{Expression}, x₀::Vector{ComplexF64},
    )::Bool
    g = subs(f, vars => x₀)
    is_polynomial(g, params) && degree(g, params) == 1 || return false
    E, c = exponents_coefficients(g, params)
    @inbounds for j in axes(A, 2)
        A[i, j] = zero(ComplexF64)
    end
    b[i] = zero(ComplexF64)
    has_param_term = false
    for k in eachindex(c)
        iszero(c[k]) && continue
        d = sum(view(E, :, k))
        if d == 0
            b[i] -= ComplexF64(c[k])
        elseif d == 1
            A[i, findfirst(!iszero, view(E, :, k))] += ComplexF64(c[k])
            has_param_term = true
        else
            return false
        end
    end
    return has_param_term
end

function linear_in_params_start_pair(
        F::System, rng::Random.AbstractRNG, ev::SystemEvaluator,
    )::StartPair
    nvars = nvariables(F)
    np = nparameters(F)
    m = length(F.polys)

    x₀ = randn(rng, ComplexF64, nvars)
    x_fs = FSVec{ComplexF64}(copy(x₀))
    p_zero = FSVec{ComplexF64}(zeros(ComplexF64, np))
    u = FSVec{ComplexF64}(zeros(ComplexF64, m))

    evaluate!(u, ev, x_fs, p_zero)
    b = Vector{ComplexF64}(undef, m)
    nonfinite = false
    @inbounds for i in 1:m
        if isfinite(u[i])
            b[i] = -u[i]
        else
            nonfinite = true
        end
    end

    A = Matrix{ComplexF64}(undef, m, np)
    if !nonfinite
        tx1 = TaylorVector{2, ComplexF64}(nvars)
        @inbounds for i in 1:nvars
            tx1.data[1, i] = x₀[i]
            tx1.data[2, i] = zero(ComplexF64)
        end
        tp1 = TaylorVector{2, ComplexF64}(np)
        fill!(tp1.data, zero(ComplexF64))

        @inbounds for j in 1:np
            tp1.data[2, j] = one(ComplexF64)
            taylor!(u, Val(1), ev, tx1, tp1)
            tp1.data[2, j] = zero(ComplexF64)
            for i in 1:m
                if isfinite(u[i])
                    A[i, j] = u[i]
                else
                    nonfinite = true
                end
            end
        end
    end

    if nonfinite
        vars = collect(F.variables)
        params = collect(F.parameters)
        for i in 1:m
            symbolic_linear_row!(A, b, i, F.polys[i], vars, params, x₀) || return StartPair()
        end
    end

    @inbounds for i in 1:m
        has_param_term = false
        for j in 1:np
            if !iszero(A[i, j])
                has_param_term = true
                break
            end
        end
        has_param_term || return StartPair()
    end

    p₀ = if iszero(b)
        m == np && return StartPair()
        N = LA.nullspace(A)
        size(N, 2) == 0 && return StartPair()
        Vector{ComplexF64}(N * randn(rng, ComplexF64, size(N, 2)))
    elseif m == np
        luF = LA.lu(A; check = false)
        if LA.issuccess(luF)
            cand = luF \ b
            tol = 1.0e-10 * (LA.opnorm(A, Inf) * LA.norm(cand, Inf) + LA.norm(b, Inf))
            (all(isfinite, cand) && LA.norm(A * cand - b, Inf) <= tol) ?
                cand : Vector{ComplexF64}(LA.qr!(A, LA.ColumnNorm()) \ b)
        else
            Vector{ComplexF64}(LA.qr!(A, LA.ColumnNorm()) \ b)
        end
    else
        Vector{ComplexF64}(LA.qr!(A, LA.ColumnNorm()) \ b)
    end
    all(isfinite, p₀) || return StartPair()
    return StartPair(x₀, p₀)
end
