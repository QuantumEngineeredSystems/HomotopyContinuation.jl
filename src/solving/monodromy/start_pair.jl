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
        seed::Integer = rand(Random.RandomDevice(), UInt32),
        max_tries::Int = 1_000,
        atol::Float64 = 1.0e-12,
        rtol::Float64 = 1.0e-12,
    )::@NamedTuple{x::Vector{ComplexF64}, p::Vector{ComplexF64}}
    check_option(0 <= seed <= typemax(UInt32), :seed, seed, "in 0:typemax(UInt32)")
    check_option(atol > 0, :atol, atol, "positive")
    pair = monodromy_start_pair(
        F, Random.MersenneTwister(UInt32(seed)), max_tries, atol, rtol,
    )
    return (; pair.x, pair.p)
end

search_start_pair(
    F::System, rng::Random.AbstractRNG, max_tries::Int, atol::Float64, rtol::Float64,
)::StartPair = nparameters(F) == 0 ?
    parameter_free_start_pair(F, rng, max_tries, atol, rtol) :
    parameterized_start_pair(F, rng, max_tries, atol, rtol)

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

@noinline function composition_start_pair(
        C::CompositionSystem, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
    )::StartPair
    n = nvariables(C)
    np = nparameters(C)
    joint_cache = newton_cache(
        SystemEvaluator(StartPairSystem(clone_system_evaluator(C))),
    )
    cache = NewtonCache(C)
    for _ in 1:max_tries
        xp₀ = randn(rng, ComplexF64, n + np)
        res = newton_iterate(
            joint_cache, xp₀, EMPTY_PARAMS, 1.0e-8, 1.0e-8, 20, false,
            1.0, typemax(Int), Inf, Inf,
        )
        if res.return_code == NewtonReturnCode.NEWTON_SUCCESS
            x = res.x[1:n]
            p = res.x[(n + 1):end]
            refined = newton(
                cache, x, p; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonReturnCode.NEWTON_SUCCESS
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
        if res.return_code == NewtonReturnCode.NEWTON_SUCCESS
            refined = newton(
                cache, res.x; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonReturnCode.NEWTON_SUCCESS
                return StartPair(refined.x)
            end
        end
    end
    return StartPair()
end

@noinline function parameterized_start_pair(
        F::System, rng::Random.AbstractRNG, max_tries::Int,
        refine_atol::Float64, rtol::Float64,
    )::StartPair

    # Each attempt draws a fresh x₀, so a bad draw retries the fast path.
    for _ in 1:3
        pair = linear_in_params_start_pair(F, rng)
        pair.found && return pair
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
        if res.return_code == NewtonReturnCode.NEWTON_SUCCESS
            x = res.x[1:nvars]
            p = res.x[(nvars + 1):end]
            refined = newton(
                F_cache, x, p; atol = refine_atol, rtol = rtol,
            )
            if refined.return_code == NewtonReturnCode.NEWTON_SUCCESS
                return StartPair(refined.x, p)
            end
        end
    end
    return StartPair()
end

function linear_in_params_start_pair(
        F::System, rng::Random.AbstractRNG,
    )::StartPair
    nvars = nvariables(F)
    np = nparameters(F)
    m = length(F.polys)
    m <= np || return StartPair()

    x₀ = randn(rng, ComplexF64, nvars)
    vars = collect(F.variables)
    params = collect(F.parameters)

    A = zeros(ComplexF64, m, np)
    b = zeros(ComplexF64, m)
    for (i, f) in enumerate(F.polys)
        g = subs(f, vars => x₀)
        is_polynomial(g, params) && degree(g, params) == 1 || return StartPair()
        E, c = exponents_coefficients(g, params)
        has_param_term = false
        for k in eachindex(c)
            iszero(c[k]) && continue
            d = sum(view(E, :, k))
            if d == 0
                b[i] -= c[k]
            elseif d == 1
                A[i, findfirst(!iszero, view(E, :, k))] += c[k]
                has_param_term = true
            else
                return StartPair()
            end
        end
        has_param_term || return StartPair()
    end

    p₀ = if iszero(b)
        m == np && return StartPair()
        N = LA.nullspace(A)
        size(N, 2) == 0 && return StartPair()
        Vector{ComplexF64}(N * randn(rng, ComplexF64, size(N, 2)))
    else
        Vector{ComplexF64}(LA.qr(A, LA.ColumnNorm()) \ b)
    end
    all(isfinite, p₀) || return StartPair()
    return StartPair(x₀, p₀)
end
