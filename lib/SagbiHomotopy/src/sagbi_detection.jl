# Exact SAGBI basis criterion (Robbiano-Sweedler / Sturmfels Theorem 11.4 via
# toric ideal Markov basis + multigraded subduction) and fast SAGBI weight
# detection via deduplicated shifted supports + Chebyshev-center LP backtracking.

"""
    SagbiWeightCode

Scoped status enum returned by [`return_code`](@ref) on a [`SagbiWeightResult`](@ref):
* `SagbiWeightCode.FOUND`: a finite SAGBI weight vector was found and verified.
* `SagbiWeightCode.NOT_FOUND`: no SAGBI weight vector was found within the search budget.
"""
@enumx SagbiWeightCode begin
    FOUND
    NOT_FOUND
end

"""
    SagbiWeightResult

Result of [`detect_sagbi_weight`](@ref): holds `code::SagbiWeightCode.T`
(`SagbiWeightCode.FOUND` or `SagbiWeightCode.NOT_FOUND`) and `weight::Vector{Int}`
(empty when `NOT_FOUND`).
"""
struct SagbiWeightResult
    code::SagbiWeightCode.T
    weight::Vector{Int}
end

return_code(r::SagbiWeightResult)::SagbiWeightCode.T = r.code

"""
    weight(r::SagbiWeightResult) -> Vector{Int}
    weight(r::SagbiResult) -> Vector{Int}

Return the detected or used integer SAGBI weight vector (empty when
`return_code(r) == SagbiWeightCode.NOT_FOUND`).
"""
weight(r::SagbiWeightResult)::Vector{Int} = r.weight

function Base.show(io::IO, r::SagbiWeightResult)
    if r.code == SagbiWeightCode.FOUND
        print(io, "SagbiWeightResult(FOUND, ", r.weight, ")")
    else
        print(io, "SagbiWeightResult(NOT_FOUND)")
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Sparse polynomial representation for exact / numeric subduction
# ---------------------------------------------------------------------------

struct SparsePoly{C <: Number}
    terms::Dict{Vector{Int}, C}
end

function poly_zero(::Type{C}) where {C <: Number}
    return SparsePoly{C}(Dict{Vector{Int}, C}())
end

function poly_one(::Type{C}, n::Int) where {C <: Number}
    return SparsePoly{C}(Dict{Vector{Int}, C}(zeros(Int, n) => one(C)))
end

function poly_add!(
        a::SparsePoly{C}, b::SparsePoly{C}, scale::C, tol::Float64,
    )::SparsePoly{C} where {C <: Number}
    for (exp, c) in b.terms
        val = get(a.terms, exp, zero(C)) + scale * c
        if is_poly_zero(val, tol)
            delete!(a.terms, exp)
        else
            a.terms[exp] = val
        end
    end
    return a
end

is_poly_zero(x::Rational{Int64}, ::Float64)::Bool = iszero(x)
is_poly_zero(x::Rational{BigInt}, ::Float64)::Bool = iszero(x)
is_poly_zero(x::ComplexF64, tol::Float64)::Bool = abs(x) <= tol

function poly_mul(a::SparsePoly{C}, b::SparsePoly{C}, tol::Float64)::SparsePoly{C} where {C <: Number}
    out = Dict{Vector{Int}, C}()
    for (ea, ca) in a.terms
        for (eb, cb) in b.terms
            e = ea .+ eb
            val = get(out, e, zero(C)) + ca * cb
            if is_poly_zero(val, tol)
                delete!(out, e)
            else
                out[e] = val
            end
        end
    end
    return SparsePoly{C}(out)
end

function poly_pow(p::SparsePoly{C}, k::Int, n::Int, tol::Float64)::SparsePoly{C} where {C <: Number}
    k == 0 && return poly_one(C, n)
    k == 1 && return SparsePoly{C}(copy(p.terms))
    acc = poly_one(C, n)
    base = p
    e = k
    while e > 0
        if isodd(e)
            acc = poly_mul(acc, base, tol)
        end
        e >>= 1
        if e > 0
            base = poly_mul(base, base, tol)
        end
    end
    return acc
end

function poly_monomial_product(
        polys::Vector{SparsePoly{C}}, exps::Vector{Int}, n::Int, tol::Float64,
    )::SparsePoly{C} where {C <: Number}
    acc = poly_one(C, n)
    for i in eachindex(exps)
        e = exps[i]
        e == 0 && continue
        acc = poly_mul(acc, poly_pow(polys[i], e, n, tol), tol)
    end
    return acc
end

function try_rationalize_exact(c::ComplexF64)::Tuple{Bool, Rational{BigInt}}
    (isfinite(c) && abs(imag(c)) <= 1.0e-12) || return false, zero(Rational{BigInt})
    r = real(c)
    if abs(r - round(r)) <= 1.0e-12 && abs(r) <= 1.0e15
        return true, Rational{BigInt}(round(Int64, r))
    end
    q = rationalize(Int64, r; tol = 1.0e-12)
    if abs(r - Float64(q)) <= 1.0e-12 && denominator(q) <= 10^6
        return true, Rational{BigInt}(numerator(q), denominator(q))
    end
    return false, zero(Rational{BigInt})
end

function build_rational_polys(
        flat_E::Vector{Matrix{Int32}}, flat_C::Vector{Vector{ComplexF64}},
    )::Tuple{Bool, Vector{SparsePoly{Rational{BigInt}}}}
    polys = Vector{SparsePoly{Rational{BigInt}}}(undef, length(flat_E))
    for i in eachindex(flat_E)
        E = flat_E[i]
        ci = flat_C[i]
        d = Dict{Vector{Int}, Rational{BigInt}}()
        for j in axes(E, 2)
            ok, q = try_rationalize_exact(ci[j])
            ok || return false, SparsePoly{Rational{BigInt}}[]
            iszero(q) && continue
            d[Int.(E[:, j])] = q
        end
        polys[i] = SparsePoly{Rational{BigInt}}(d)
    end
    return true, polys
end

function build_complex_polys(
        flat_E::Vector{Matrix{Int32}}, flat_C::Vector{Vector{ComplexF64}},
    )::Tuple{Vector{SparsePoly{ComplexF64}}, Float64}
    polys = Vector{SparsePoly{ComplexF64}}(undef, length(flat_E))
    max_c = 1.0
    for i in eachindex(flat_E)
        E = flat_E[i]
        ci = flat_C[i]
        d = Dict{Vector{Int}, ComplexF64}()
        for j in axes(E, 2)
            iszero(ci[j]) && continue
            max_c = max(max_c, abs(ci[j]))
            d[Int.(E[:, j])] = ci[j]
        end
        polys[i] = SparsePoly{ComplexF64}(d)
    end
    return polys, 1.0e-9 * max_c
end

# ---------------------------------------------------------------------------
# Bit-packed sorted polynomial representation for fast subduction (n <= 16)
# ---------------------------------------------------------------------------

struct PackedPoly{C <: Number}
    wdegs::Vector{Int}
    exps::Vector{UInt128}
    coeffs::Vector{C}
end

@inline function pack_exp128(exp::AbstractVector{<:Integer}, n::Int)::UInt128
    key = UInt128(0)
    @inbounds for k in 1:n
        key = (key << 8) | UInt128(exp[k])
    end
    return key
end

@inline function try_pack_exp128(exp::AbstractVector{<:Integer}, n::Int)::Tuple{Bool, UInt128}
    key = UInt128(0)
    @inbounds for k in 1:n
        ek = exp[k]
        (ek < 0 || ek > 255) && return false, UInt128(0)
        key = (key << 8) | UInt128(ek)
    end
    return true, key
end

@inline function unpack_exp128!(dst::Vector{Int}, key::UInt128, n::Int)::Vector{Int}
    @inbounds for k in n:-1:1
        dst[k] = Int(key & UInt128(0xff))
        key >>= 8
    end
    return dst
end

@inline function safe_inv(q::Rational{Int64})::Rational{Int64}
    numerator(q) == typemin(Int64) && throw(OverflowError("Rational{Int64} inversion overflow"))
    return inv(q)
end
@inline safe_inv(q::C) where {C <: Number} = inv(q)

@inline function safe_neg(q::Rational{Int64})::Rational{Int64}
    numerator(q) == typemin(Int64) && throw(OverflowError("Rational{Int64} negation overflow"))
    return -q
end
@inline safe_neg(q::C) where {C <: Number} = -q

function packed_zero(::Type{C})::PackedPoly{C} where {C <: Number}
    return PackedPoly{C}(Int[], UInt128[], C[])
end

function packed_one(::Type{C})::PackedPoly{C} where {C <: Number}
    return PackedPoly{C}(Int[0], UInt128[UInt128(0)], C[one(C)])
end

function packed_linear_comb!(
        dst::PackedPoly{C},
        a::PackedPoly{C},
        sa::C,
        b::PackedPoly{C},
        sb::C,
        tol::Float64,
    )::PackedPoly{C} where {C <: Number}
    empty!(dst.wdegs)
    empty!(dst.exps)
    empty!(dst.coeffs)
    na = length(a.exps)
    nb = length(b.exps)
    i = 1
    j = 1
    @inbounds while i <= na && j <= nb
        wa = a.wdegs[i]
        wb = b.wdegs[j]
        if wa < wb || (wa == wb && a.exps[i] < b.exps[j])
            val = sa * a.coeffs[i]
            if !is_poly_zero(val, tol)
                push!(dst.wdegs, wa)
                push!(dst.exps, a.exps[i])
                push!(dst.coeffs, val)
            end
            i += 1
        elseif wb < wa || b.exps[j] < a.exps[i]
            val = sb * b.coeffs[j]
            if !is_poly_zero(val, tol)
                push!(dst.wdegs, wb)
                push!(dst.exps, b.exps[j])
                push!(dst.coeffs, val)
            end
            j += 1
        else
            val = sa * a.coeffs[i] + sb * b.coeffs[j]
            if !is_poly_zero(val, tol)
                push!(dst.wdegs, wa)
                push!(dst.exps, a.exps[i])
                push!(dst.coeffs, val)
            end
            i += 1
            j += 1
        end
    end
    @inbounds while i <= na
        val = sa * a.coeffs[i]
        if !is_poly_zero(val, tol)
            push!(dst.wdegs, a.wdegs[i])
            push!(dst.exps, a.exps[i])
            push!(dst.coeffs, val)
        end
        i += 1
    end
    @inbounds while j <= nb
        val = sb * b.coeffs[j]
        if !is_poly_zero(val, tol)
            push!(dst.wdegs, b.wdegs[j])
            push!(dst.exps, b.exps[j])
            push!(dst.coeffs, val)
        end
        j += 1
    end
    return dst
end

function packed_add!(
        dst::PackedPoly{C},
        a::PackedPoly{C},
        b::PackedPoly{C},
        scale::C,
        tol::Float64,
    )::PackedPoly{C} where {C <: Number}
    empty!(dst.wdegs)
    empty!(dst.exps)
    empty!(dst.coeffs)
    na = length(a.exps)
    nb = length(b.exps)
    i = 1
    j = 1
    @inbounds while i <= na && j <= nb
        wa = a.wdegs[i]
        wb = b.wdegs[j]
        if wa < wb || (wa == wb && a.exps[i] < b.exps[j])
            push!(dst.wdegs, wa)
            push!(dst.exps, a.exps[i])
            push!(dst.coeffs, a.coeffs[i])
            i += 1
        elseif wb < wa || b.exps[j] < a.exps[i]
            val = scale * b.coeffs[j]
            if !is_poly_zero(val, tol)
                push!(dst.wdegs, wb)
                push!(dst.exps, b.exps[j])
                push!(dst.coeffs, val)
            end
            j += 1
        else
            val = a.coeffs[i] + scale * b.coeffs[j]
            if !is_poly_zero(val, tol)
                push!(dst.wdegs, wa)
                push!(dst.exps, a.exps[i])
                push!(dst.coeffs, val)
            end
            i += 1
            j += 1
        end
    end
    @inbounds while i <= na
        push!(dst.wdegs, a.wdegs[i])
        push!(dst.exps, a.exps[i])
        push!(dst.coeffs, a.coeffs[i])
        i += 1
    end
    @inbounds while j <= nb
        val = scale * b.coeffs[j]
        if !is_poly_zero(val, tol)
            push!(dst.wdegs, b.wdegs[j])
            push!(dst.exps, b.exps[j])
            push!(dst.coeffs, val)
        end
        j += 1
    end
    return dst
end

function packed_mul_monomial(
        w0::Int, e0::UInt128, c0::C, b::PackedPoly{C}, tol::Float64,
    )::PackedPoly{C} where {C <: Number}
    nb = length(b.exps)
    wdegs = Vector{Int}(undef, nb)
    exps = Vector{UInt128}(undef, nb)
    coeffs = Vector{C}(undef, nb)
    k = 0
    @inbounds for j in 1:nb
        val = c0 * b.coeffs[j]
        if !is_poly_zero(val, tol)
            k += 1
            wdegs[k] = w0 + b.wdegs[j]
            exps[k] = e0 + b.exps[j]
            coeffs[k] = val
        end
    end
    if k < nb
        resize!(wdegs, k)
        resize!(exps, k)
        resize!(coeffs, k)
    end
    return PackedPoly{C}(wdegs, exps, coeffs)
end

function packed_mul(a::PackedPoly{C}, b::PackedPoly{C}, tol::Float64)::PackedPoly{C} where {C <: Number}
    na = length(a.exps)
    nb = length(b.exps)
    (na == 0 || nb == 0) && return packed_zero(C)
    na == 1 && return packed_mul_monomial(a.wdegs[1], a.exps[1], a.coeffs[1], b, tol)
    nb == 1 && return packed_mul_monomial(b.wdegs[1], b.exps[1], b.coeffs[1], a, tol)

    ntot = na * nb
    buf = Vector{Tuple{Int, UInt128, C}}(undef, ntot)
    pos = 0
    @inbounds for i in 1:na
        wi = a.wdegs[i]
        ei = a.exps[i]
        ci = a.coeffs[i]
        for j in 1:nb
            pos += 1
            buf[pos] = (wi + b.wdegs[j], ei + b.exps[j], ci * b.coeffs[j])
        end
    end
    sort!(buf; lt = (x, y) -> x[1] < y[1] || (x[1] == y[1] && x[2] < y[2]))

    wdegs = Int[]
    exps = UInt128[]
    coeffs = C[]
    sizehint!(wdegs, ntot)
    sizehint!(exps, ntot)
    sizehint!(coeffs, ntot)
    @inbounds begin
        cur_w, cur_e, cur_c = buf[1]
        for idx in 2:ntot
            w_i, e_i, c_i = buf[idx]
            if w_i == cur_w && e_i == cur_e
                cur_c += c_i
            else
                if !is_poly_zero(cur_c, tol)
                    push!(wdegs, cur_w)
                    push!(exps, cur_e)
                    push!(coeffs, cur_c)
                end
                cur_w = w_i
                cur_e = e_i
                cur_c = c_i
            end
        end
        if !is_poly_zero(cur_c, tol)
            push!(wdegs, cur_w)
            push!(exps, cur_e)
            push!(coeffs, cur_c)
        end
    end
    return PackedPoly{C}(wdegs, exps, coeffs)
end

function packed_pow!(
        pow_cache::Vector{Dict{Int, PackedPoly{C}}},
        polys::Vector{PackedPoly{C}},
        i::Int,
        k::Int,
        tol::Float64,
    )::PackedPoly{C} where {C <: Number}
    k == 0 && return packed_one(C)
    k == 1 && return polys[i]
    ci = pow_cache[i]
    haskey(ci, k) && return ci[k]
    half = k >> 1
    p_half = packed_pow!(pow_cache, polys, i, half, tol)
    res = packed_mul(p_half, p_half, tol)
    if isodd(k)
        res = packed_mul(res, polys[i], tol)
    end
    ci[k] = res
    return res
end

function packed_monomial_product!(
        pow_cache::Vector{Dict{Int, PackedPoly{C}}},
        polys::Vector{PackedPoly{C}},
        exps::Vector{Int},
        tol::Float64,
    )::PackedPoly{C} where {C <: Number}
    has_acc = false
    acc = packed_one(C)
    @inbounds for i in eachindex(exps)
        e = exps[i]
        e == 0 && continue
        fac = packed_pow!(pow_cache, polys, i, e, tol)
        if !has_acc
            acc = fac
            has_acc = true
        else
            acc = packed_mul(acc, fac, tol)
        end
    end
    return acc
end

function build_packed_polys(
        polys::Vector{SparsePoly{C}}, w::Vector{Int}, n::Int,
    )::Vector{PackedPoly{C}} where {C <: Number}
    K = length(polys)
    out = Vector{PackedPoly{C}}(undef, K)
    for i in 1:K
        terms = polys[i].terms
        nt = length(terms)
        buf = Vector{Tuple{Int, UInt128, C}}(undef, nt)
        pos = 0
        for (exp, c) in terms
            pos += 1
            buf[pos] = (weighted_degree(exp, w), pack_exp128(exp, n), c)
        end
        sort!(buf; lt = (x, y) -> x[1] < y[1] || (x[1] == y[1] && x[2] < y[2]))
        wdegs = Vector{Int}(undef, nt)
        exps = Vector{UInt128}(undef, nt)
        coeffs = Vector{C}(undef, nt)
        @inbounds for j in 1:nt
            wdegs[j], exps[j], coeffs[j] = buf[j]
        end
        out[i] = PackedPoly{C}(wdegs, exps, coeffs)
    end
    return out
end

function try_packed_rat64(
        polys::Vector{PackedPoly{Rational{BigInt}}},
        lead_coeffs::Vector{Rational{BigInt}},
    )::Tuple{Bool, Vector{PackedPoly{Rational{Int64}}}, Vector{Rational{Int64}}}
    lo = BigInt(typemin(Int64) + 1)
    hi = BigInt(typemax(Int64))
    K = length(polys)
    lc64 = Vector{Rational{Int64}}(undef, K)
    for i in 1:K
        q = lead_coeffs[i]
        (lo <= numerator(q) <= hi && lo <= denominator(q) <= hi) ||
            return false, PackedPoly{Rational{Int64}}[], Rational{Int64}[]
        lc64[i] = Int64(numerator(q)) // Int64(denominator(q))
    end
    out = Vector{PackedPoly{Rational{Int64}}}(undef, K)
    for i in 1:K
        pi = polys[i]
        nt = length(pi.coeffs)
        c64 = Vector{Rational{Int64}}(undef, nt)
        for j in 1:nt
            q = pi.coeffs[j]
            (lo <= numerator(q) <= hi && lo <= denominator(q) <= hi) ||
                return false, PackedPoly{Rational{Int64}}[], Rational{Int64}[]
            c64[j] = Int64(numerator(q)) // Int64(denominator(q))
        end
        out[i] = PackedPoly{Rational{Int64}}(pi.wdegs, pi.exps, c64)
    end
    return true, out, lc64
end

# ---------------------------------------------------------------------------
# Multigraded leading-exponent representation search for subduction:
# Find e in Z_{>=0}^K such that sum_{j in block r} e[j] == degs[r] for all r
# and sum_i e[i] * alpha[i] == target.
# ---------------------------------------------------------------------------

struct FactorizationIndex
    n::Int
    K::Int
    block_ranges::Vector{UnitRange{Int}}
    alphas::Vector{Vector{Int}}
    packed_ok::Bool
    block_packed::Vector{Dict{UInt128, Int}}
    block_vec::Vector{Dict{Vector{Int}, Int}}
    suffix_max::Vector{Matrix{Int}}
    block_max::Matrix{Int}
end

function FactorizationIndex(
        block_ranges::Vector{UnitRange{Int}},
        alphas::Vector{Vector{Int}},
        n::Int,
        K::Int,
    )::FactorizationIndex
    m = length(block_ranges)
    packed_ok = n <= 16
    if packed_ok
        @inbounds for i in 1:K
            α = alphas[i]
            for k in 1:n
                if α[k] < 0 || α[k] > 255
                    packed_ok = false
                    break
                end
            end
            packed_ok || break
        end
    end

    block_packed = [Dict{UInt128, Int}() for _ in 1:m]
    block_vec = [Dict{Vector{Int}, Int}() for _ in 1:m]
    suffix_max = Vector{Matrix{Int}}(undef, m)
    block_max = zeros(Int, n, m)

    for r in 1:m
        rng = block_ranges[r]
        first_i = first(rng)
        last_i = last(rng)
        len = length(rng)
        smax = zeros(Int, n, len)
        if len > 0
            α_last = alphas[last_i]
            @inbounds for k in 1:n
                smax[k, len] = α_last[k]
            end
            @inbounds for off in (len - 1):-1:1
                α = alphas[first_i + off - 1]
                for k in 1:n
                    smax[k, off] = max(α[k], smax[k, off + 1])
                end
            end
            @inbounds for k in 1:n
                block_max[k, r] = smax[k, 1]
            end
        end
        suffix_max[r] = smax

        if packed_ok
            d = block_packed[r]
            sizehint!(d, len)
            for i in rng
                key = pack_exp128(alphas[i], n)
                haskey(d, key) || (d[key] = i)
            end
        else
            d = block_vec[r]
            sizehint!(d, len)
            for i in rng
                α = alphas[i]
                haskey(d, α) || (d[α] = i)
            end
        end
    end

    return FactorizationIndex(
        n, K, block_ranges, alphas, packed_ok, block_packed, block_vec, suffix_max, block_max,
    )
end

function build_later_cap(degs::Vector{Int}, fidx::FactorizationIndex)::Tuple{Int, Matrix{Int}}
    m = length(fidx.block_ranges)
    n = fidx.n
    last_active = 0
    for r in 1:m
        degs[r] > 0 && (last_active = r)
    end
    later_cap = zeros(Int, n, m)
    @inbounds for r in (m - 1):-1:1
        d_next = degs[r + 1]
        for k in 1:n
            later_cap[k, r] = later_cap[k, r + 1] + d_next * fidx.block_max[k, r + 1]
        end
    end
    return last_active, later_cap
end

@inline function lookup_last_alpha!(
        e::Vector{Int}, rem::Vector{Int}, r::Int, fidx::FactorizationIndex,
    )::Bool
    j = 0
    if fidx.packed_ok
        ok_p, key = try_pack_exp128(rem, fidx.n)
        ok_p || return false
        j = get(fidx.block_packed[r], key, 0)
    else
        j = get(fidx.block_vec[r], rem, 0)
    end
    j == 0 && return false
    @inbounds e[j] += 1
    return true
end

function find_leading_factorization(
        target::Vector{Int},
        degs::Vector{Int},
        fidx::FactorizationIndex,
        last_active::Int,
        later_cap::Matrix{Int},
    )::Tuple{Bool, Vector{Int}}
    e = zeros(Int, fidx.K)
    rem = copy(target)
    ok = search_block!(e, rem, 1, degs, fidx, last_active, later_cap)
    return ok, e
end

function find_leading_factorization(
        target::Vector{Int},
        degs::Vector{Int},
        block_ranges::Vector{UnitRange{Int}},
        alphas::Vector{Vector{Int}},
        n::Int,
        K::Int,
    )::Tuple{Bool, Vector{Int}}
    fidx = FactorizationIndex(block_ranges, alphas, n, K)
    last_active, later_cap = build_later_cap(degs, fidx)
    return find_leading_factorization(target, degs, fidx, last_active, later_cap)
end

function search_block!(
        e::Vector{Int},
        rem::Vector{Int},
        r::Int,
        degs::Vector{Int},
        fidx::FactorizationIndex,
        last_active::Int,
        later_cap::Matrix{Int},
    )::Bool
    n = fidx.n
    if r > last_active
        @inbounds for k in 1:n
            rem[k] == 0 || return false
        end
        return true
    end
    dr = degs[r]
    dr == 0 && return search_block!(e, rem, r + 1, degs, fidx, last_active, later_cap)
    if r == last_active && dr == 1
        return lookup_last_alpha!(e, rem, r, fidx)
    end
    rng = fidx.block_ranges[r]
    return choose_in_block!(
        e, rem, first(rng), first(rng), last(rng), dr, r, degs, fidx, last_active, later_cap,
    )
end

function choose_in_block!(
        e::Vector{Int},
        rem::Vector{Int},
        idx::Int,
        first_idx::Int,
        last_idx::Int,
        left::Int,
        r::Int,
        degs::Vector{Int},
        fidx::FactorizationIndex,
        last_active::Int,
        later_cap::Matrix{Int},
    )::Bool
    if left == 0
        return search_block!(e, rem, r + 1, degs, fidx, last_active, later_cap)
    end
    if idx > last_idx
        return false
    end
    if r == last_active && left == 1
        return lookup_last_alpha!(e, rem, r, fidx)
    end

    n = fidx.n
    smax = fidx.suffix_max[r]
    off = idx - first_idx + 1
    @inbounds for k in 1:n
        if rem[k] > left * smax[k, off] + later_cap[k, r]
            return false
        end
    end

    α = fidx.alphas[idx]
    # Maximum multiplicity of alpha[idx] that fits in rem (all exponents >= 0)
    max_take = left
    @inbounds for k in 1:n
        ak = α[k]
        if ak > 0
            cap = div(rem[k], ak)
            if cap < max_take
                max_take = cap
            end
        end
    end

    if idx == last_idx
        max_take < left && return false
        e[idx] = left
        @inbounds for k in 1:n
            rem[k] -= left * α[k]
        end
        ok = search_block!(e, rem, r + 1, degs, fidx, last_active, later_cap)
        if !ok
            @inbounds for k in 1:n
                rem[k] += left * α[k]
            end
            e[idx] = 0
        end
        return ok
    end

    for take in max_take:-1:0
        e[idx] = take
        if take > 0
            @inbounds for k in 1:n
                rem[k] -= take * α[k]
            end
        end
        if choose_in_block!(
                e, rem, idx + 1, first_idx, last_idx, left - take, r, degs,
                fidx, last_active, later_cap,
            )
            return true
        end
        if take > 0
            @inbounds for k in 1:n
                rem[k] += take * α[k]
            end
        end
        e[idx] = 0
    end
    return false
end

function min_weight_term(
        h::SparsePoly{C}, w::Vector{Int},
    )::Tuple{Vector{Int}, C, Int} where {C <: Number}
    best_exp = Int[]
    best_coeff = zero(C)
    best_w = typemax(Int)
    first_item = true
    for (exp, c) in h.terms
        d = weighted_degree(exp, w)
        if first_item || d < best_w || (d == best_w && exp < best_exp)
            best_w = d
            best_exp = exp
            best_coeff = c
            first_item = false
        end
    end
    return best_exp, best_coeff, best_w
end

function subduce_tete_a_tete_packed(
        u::Vector{Int},
        v::Vector{Int},
        degs::Vector{Int},
        polys::Vector{PackedPoly{C}},
        lead_coeffs::Vector{C},
        fidx::FactorizationIndex,
        last_active::Int,
        later_cap::Matrix{Int},
        pow_cache::Vector{Dict{Int, PackedPoly{C}}},
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(polys)
    n = fidx.n
    cu = one(C)
    cv = one(C)
    for i in 1:K
        u[i] > 0 && (cu *= lead_coeffs[i]^u[i])
        v[i] > 0 && (cv *= lead_coeffs[i]^v[i])
    end

    pu = packed_monomial_product!(pow_cache, polys, u, tol)
    pv = packed_monomial_product!(pow_cache, polys, v, tol)

    h = packed_zero(C)
    scratch = packed_zero(C)
    packed_linear_comb!(h, pu, safe_inv(cu), pv, safe_neg(safe_inv(cv)), tol)

    cache = Dict{UInt128, Tuple{Bool, Vector{Int}}}()
    beta_buf = Vector{Int}(undef, n)
    max_steps = 50_000
    steps = 0

    while !isempty(h.exps)
        steps += 1
        steps > max_steps && return false

        @inbounds begin
            beta_key = h.exps[1]
            coeff = h.coeffs[1]
        end
        found, e = get!(cache, beta_key) do
            unpack_exp128!(beta_buf, beta_key, n)
            find_leading_factorization(beta_buf, degs, fidx, last_active, later_cap)
        end
        found || return false

        ce = one(C)
        for i in 1:K
            e[i] > 0 && (ce *= lead_coeffs[i]^e[i])
        end
        ge = packed_monomial_product!(pow_cache, polys, e, tol)
        packed_add!(scratch, h, ge, safe_neg(coeff / ce), tol)
        h, scratch = scratch, h
    end
    return true
end

function subduce_tete_a_tete_sparse(
        u::Vector{Int},
        v::Vector{Int},
        degs::Vector{Int},
        polys::Vector{SparsePoly{C}},
        lead_coeffs::Vector{C},
        fidx::FactorizationIndex,
        last_active::Int,
        later_cap::Matrix{Int},
        w::Vector{Int},
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(polys)
    n = fidx.n
    cu = one(C)
    cv = one(C)
    for i in 1:K
        u[i] > 0 && (cu *= lead_coeffs[i]^u[i])
        v[i] > 0 && (cv *= lead_coeffs[i]^v[i])
    end

    pu = poly_monomial_product(polys, u, n, tol)
    pv = poly_monomial_product(polys, v, n, tol)

    h = poly_zero(C)
    poly_add!(h, pu, inv(cu), tol)
    poly_add!(h, pv, -inv(cv), tol)

    cache = Dict{Vector{Int}, Tuple{Bool, Vector{Int}}}()
    max_steps = 50_000
    steps = 0

    while !isempty(h.terms)
        steps += 1
        steps > max_steps && return false

        beta, coeff, _ = min_weight_term(h, w)
        found, e = get!(cache, beta) do
            find_leading_factorization(beta, degs, fidx, last_active, later_cap)
        end
        found || return false

        ce = one(C)
        for i in 1:K
            e[i] > 0 && (ce *= lead_coeffs[i]^e[i])
        end
        ge = poly_monomial_product(polys, e, n, tol)
        poly_add!(h, ge, -(coeff / ce), tol)
    end
    return true
end

function subduce_tete_a_tete(
        u::Vector{Int},
        v::Vector{Int},
        polys::Vector{SparsePoly{C}},
        lead_coeffs::Vector{C},
        alphas::Vector{Vector{Int}},
        block_ranges::Vector{UnitRange{Int}},
        w::Vector{Int},
        n::Int,
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(polys)
    has_nonmonomial = false
    @inbounds for i in 1:K
        if (u[i] > 0 || v[i] > 0) && length(polys[i].terms) > 1
            has_nonmonomial = true
            break
        end
    end
    has_nonmonomial || return true

    m = length(block_ranges)
    degs = Vector{Int}(undef, m)
    for r in 1:m
        s = 0
        for j in block_ranges[r]
            s += u[j]
        end
        degs[r] = s
    end
    fidx = FactorizationIndex(block_ranges, alphas, n, K)
    last_active, later_cap = build_later_cap(degs, fidx)
    return subduce_tete_a_tete_sparse(
        u, v, degs, polys, lead_coeffs, fidx, last_active, later_cap, w, tol,
    )
end

# ---------------------------------------------------------------------------
# Normalization of basis input: accepts Vector{Expression} (unmixed) or
# Vector{Vector{Expression}} (semimixed / multiprojective), or DynamicPolynomials.
# ---------------------------------------------------------------------------

function normalize_basis(basis::AbstractVector)::Vector{Vector{Expression}}
    isempty(basis) && throw(ArgumentError("basis cannot be empty."))
    first_el = first(basis)
    if first_el isa AbstractVector
        groups = Vector{Vector{Expression}}(undef, length(basis))
        for (i, grp) in enumerate(basis)
            grp isa AbstractVector || throw(
                ArgumentError("basis must be either a vector of polynomials or a vector of vectors of polynomials."),
            )
            isempty(grp) && throw(ArgumentError("basis block $i cannot be empty."))
            groups[i] = Expression[convert(Expression, p) for p in grp]
        end
        return groups
    else
        return Vector{Expression}[Expression[convert(Expression, p) for p in basis]]
    end
end

function infer_basis_variables(
        groups::Vector{Vector{Expression}}, vars::AbstractVector,
    )::Vector{Expression}
    if !isempty(vars)
        return collect(Expression, as_variables(vars))
    end
    flat = Expression[]
    for g in groups
        append!(flat, g)
    end
    return collect(Expression, variables(flat))
end

function extract_basis_exponents(
        groups::Vector{Vector{Expression}},
        vars::Vector{Expression},
        ec_cache::Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}} = Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}}(),
    )::Tuple{Vector{Matrix{Int32}}, Vector{Vector{ComplexF64}}, Vector{UnitRange{Int}}}
    flat_E = Matrix{Int32}[]
    flat_C = Vector{ComplexF64}[]
    block_ranges = UnitRange{Int}[]
    offset = 0
    for grp in groups
        start_i = offset + 1
        for p in grp
            E, C = get!(ec_cache, p) do
                exponents_coefficients(p, vars)
            end
            push!(flat_E, E)
            push!(flat_C, C)
            offset += 1
        end
        push!(block_ranges, start_i:offset)
    end
    return flat_E, flat_C, block_ranges
end

function check_sagbi_binomial(
        u::Vector{Int},
        v::Vector{Int},
        degs::Vector{Int},
        block_ranges::Vector{UnitRange{Int}},
        polys::Vector{SparsePoly{C}},
        lead_coeffs::Vector{C},
        fidx::FactorizationIndex,
        can_pack_base::Bool,
        packed_polys::Vector{PackedPoly{C}},
        pow_cache::Vector{Dict{Int, PackedPoly{C}}},
        use_rat64::Bool,
        packed_polys64::Vector{PackedPoly{Rational{Int64}}},
        lead_coeffs64::Vector{Rational{Int64}},
        pow_cache64::Vector{Dict{Int, PackedPoly{Rational{Int64}}}},
        max_exp_block::Matrix{Int},
        max_abs_wdeg_block::Vector{Int},
        w::Vector{Int},
        n::Int,
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(polys)
    m = length(block_ranges)
    wdeg_lim = typemax(Int) ÷ 4
    has_nonmonomial = false
    @inbounds for i in 1:K
        if (u[i] > 0 || v[i] > 0) && length(polys[i].terms) > 1
            has_nonmonomial = true
            break
        end
    end
    has_nonmonomial || return true

    for r in 1:m
        s = 0
        @inbounds for j in block_ranges[r]
            s += u[j]
        end
        degs[r] = s
    end
    last_active, later_cap = build_later_cap(degs, fidx)

    can_pack = can_pack_base
    if can_pack
        @inbounds for k in 1:n
            ub = 0
            for r in 1:m
                dr = degs[r]
                mkr = max_exp_block[k, r]
                if mkr > 0
                    if dr > 255 || dr > div(255 - ub, mkr)
                        can_pack = false
                        break
                    end
                    ub += dr * mkr
                end
            end
            can_pack || break
        end
    end
    if can_pack
        w_ub = 0
        @inbounds for r in 1:m
            dr = degs[r]
            dr == 0 && continue
            mr = max_abs_wdeg_block[r]
            if mr > 0 && (dr > div(wdeg_lim - w_ub, mr))
                can_pack = false
                break
            end
            w_ub += dr * mr
        end
    end

    if can_pack
        if use_rat64
            try
                return subduce_tete_a_tete_packed(
                    u, v, degs, packed_polys64, lead_coeffs64, fidx,
                    last_active, later_cap, pow_cache64, 0.0,
                )
            catch err
                err isa OverflowError || rethrow()
            end
        end
        return subduce_tete_a_tete_packed(
            u, v, degs, packed_polys, lead_coeffs, fidx,
            last_active, later_cap, pow_cache, tol,
        )
    end

    return subduce_tete_a_tete_sparse(
        u, v, degs, polys, lead_coeffs, fidx, last_active, later_cap, w, tol,
    )
end

function check_sagbi_compiled(
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        w::Vector{Int},
        n::Int,
        tol::Float64,
    )::Bool where {C <: Number}
    K = length(flat_E)
    m = length(block_ranges)

    # 1. Verify every basis polynomial has a unique w-leading monomial, and record
    #    per-block max exponents / weighted degrees to decide packed subduction safety.
    alphas = Vector{Vector{Int}}(undef, K)
    lead_coeffs = Vector{C}(undef, K)
    max_exp_block = zeros(Int, n, m)
    max_abs_wdeg_block = zeros(Int, m)
    all_nonneg_exp = true
    all_wdeg_safe = true
    for r in 1:m
        for i in block_ranges[r]
            E = flat_E[i]
            nterms = size(E, 2)
            nterms == 0 && return false
            min_w = typemax(Int)
            min_j = 0
            count = 0
            for j in 1:nterms
                @inbounds for k in 1:n
                    ek = Int(E[k, j])
                    if ek < 0
                        all_nonneg_exp = false
                    elseif ek > max_exp_block[k, r]
                        max_exp_block[k, r] = ek
                    end
                end
                d = weighted_degree(@view(E[:, j]), w)
                if d == typemin(Int)
                    all_wdeg_safe = false
                else
                    ad = abs(d)
                    ad > max_abs_wdeg_block[r] && (max_abs_wdeg_block[r] = ad)
                end
                if d < min_w
                    min_w = d
                    min_j = j
                    count = 1
                elseif d == min_w
                    count += 1
                end
            end
            count == 1 || return false
            α = Int.(E[:, min_j])
            alphas[i] = α
            lc = get(polys[i].terms, α, zero(C))
            is_poly_zero(lc, tol) && return false
            lead_coeffs[i] = lc
        end
    end

    # 2. Form the (m + n) x K multigraded leading-exponent matrix A_hat.
    A_hat = zeros(Int, m + n, K)
    for r in 1:m
        for i in block_ranges[r]
            A_hat[r, i] = 1
            α = alphas[i]
            @inbounds for k in 1:n
                A_hat[m + k, i] = α[k]
            end
        end
    end

    lat_bins = reduced_kernel_binomials(A_hat)
    isempty(lat_bins) && return true

    fidx = FactorizationIndex(block_ranges, alphas, n, K)
    can_pack_base = (n <= 16) && all_nonneg_exp && all_wdeg_safe && all(x -> x <= 255, max_exp_block)
    packed_polys = can_pack_base ? build_packed_polys(polys, w, n) : PackedPoly{C}[]
    pow_cache = [Dict{Int, PackedPoly{C}}() for _ in 1:K]

    use_rat64, packed_polys64, lead_coeffs64, pow_cache64 = if C === Rational{BigInt} && can_pack_base
        ok64, p64, lc64 = try_packed_rat64(packed_polys, lead_coeffs)
        if ok64
            (true, p64, lc64, [Dict{Int, PackedPoly{Rational{Int64}}}() for _ in 1:K])
        else
            (false, PackedPoly{Rational{Int64}}[], Rational{Int64}[], Dict{Int, PackedPoly{Rational{Int64}}}[])
        end
    else
        (false, PackedPoly{Rational{Int64}}[], Rational{Int64}[], Dict{Int, PackedPoly{Rational{Int64}}}[])
    end

    degs = Vector{Int}(undef, m)

    # 3. Fast-fail: subduce low-degree kernel binomials before full saturation.
    for (u, v) in lat_bins
        sum(u) <= 3 || continue
        check_sagbi_binomial(
            u, v, degs, block_ranges, polys, lead_coeffs, fidx,
            can_pack_base, packed_polys, pow_cache,
            use_rat64, packed_polys64, lead_coeffs64, pow_cache64,
            max_exp_block, max_abs_wdeg_block, w, n, tol,
        ) || return false
    end

    # 4. Compute full Markov basis of the toric ideal I_{A_hat} and subduce.
    markov = toric_ideal_generators_from_binomials(lat_bins, size(A_hat, 2))
    for (u, v) in markov
        check_sagbi_binomial(
            u, v, degs, block_ranges, polys, lead_coeffs, fidx,
            can_pack_base, packed_polys, pow_cache,
            use_rat64, packed_polys64, lead_coeffs64, pow_cache64,
            max_exp_block, max_abs_wdeg_block, w, n, tol,
        ) || return false
    end
    return true
end

"""
    is_sagbi_basis(basis, weight; variables = Expression[]) -> Bool

Return `true` if `s * basis` (the multigraded subalgebra generators) forms a
SAGBI basis with respect to `weight` under the min-convention.

`basis` may be a vector of polynomials (single projective block) or a vector of
vectors of polynomials (multiprojective blocks).
"""
function is_sagbi_basis(
        basis::AbstractVector,
        weight::AbstractVector{<:Integer};
        variables::AbstractVector = Expression[],
    )::Bool
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    check_weight_length(vars, weight)
    w = Int[Int(wi) for wi in weight]
    flat_E, flat_C, block_ranges = extract_basis_exponents(groups, vars)
    ok_rat, rat_polys = build_rational_polys(flat_E, flat_C)
    if ok_rat
        return check_sagbi_compiled(flat_E, rat_polys, block_ranges, w, length(vars), 0.0)
    end
    cplx_polys, tol = build_complex_polys(flat_E, flat_C)
    return check_sagbi_compiled(flat_E, cplx_polys, block_ranges, w, length(vars), tol)
end

# ---------------------------------------------------------------------------
# Fast SAGBI weight detection via deduplicated shifted supports + LP backtracking
# ---------------------------------------------------------------------------

function deduplicated_shifted_supports(flat_E::Vector{Matrix{Int32}})::Vector{Vector{Vector{Int}}}
    seen = Set{Vector{Vector{Int}}}()
    supports = Vector{Vector{Int}}[]
    for E in flat_E
        nterms = size(E, 2)
        nterms <= 1 && continue
        cols = [Int.(E[:, j]) for j in 1:nterms]
        sort!(cols)
        base = cols[1]
        shifted = [c .- base for c in cols]
        if !(shifted in seen)
            push!(seen, shifted)
            push!(supports, shifted)
        end
    end
    sort!(supports; by = length)
    return supports
end

function strictly_satisfies_range(
        w::Vector{Int}, rows::Vector{Vector{Int}}, first_idx::Int, last_idx::Int,
    )::Bool
    isempty(w) && return false
    @inbounds for i in first_idx:last_idx
        r = rows[i]
        s = 0
        for j in eachindex(w)
            s += r[j] * w[j]
        end
        s > 0 || return false
    end
    return true
end

function search_sagbi_cones(
        supports::Vector{Vector{Vector{Int}}},
        idx::Int,
        rows::Vector{Vector{Int}},
        w_parent::Vector{Int},
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        n::Int,
        tol::Float64,
    )::Tuple{Bool, Vector{Int}} where {C <: Number}
    if idx > length(supports)
        if !isempty(w_parent) && is_strict_interior(w_parent, rows)
            ok, w = true, w_parent
        else
            ok, w = find_cone_interior_point(rows, n)
        end
        ok || return false, Int[]
        if check_sagbi_compiled(flat_E, polys, block_ranges, w, n, tol)
            return true, w
        end
        return false, Int[]
    end

    S = supports[idx]
    m_terms = length(S)
    base_len = length(rows)

    for q in 1:m_terms
        sq = S[q]
        for p in 1:m_terms
            p == q && continue
            diff = S[p] .- sq
            push!(rows, diff)
        end

        if strictly_satisfies_range(w_parent, rows, base_len + 1, length(rows))
            ok, w = true, w_parent
        else
            ok, w = find_cone_interior_point(rows, n)
        end
        if ok
            if idx == length(supports)
                if check_sagbi_compiled(flat_E, polys, block_ranges, w, n, tol)
                    resize!(rows, base_len)
                    return true, w
                end
            else
                found, w_sol = search_sagbi_cones(
                    supports, idx + 1, rows, w, flat_E, polys, block_ranges, n, tol,
                )
                if found
                    resize!(rows, base_len)
                    return true, w_sol
                end
            end
        end
        resize!(rows, base_len)
    end
    return false, Int[]
end

function detect_sagbi_weight_from_cache(
        groups::Vector{Vector{Expression}},
        vars::Vector{Expression},
        ec_cache::Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}},
        search_all_orthants::Bool,
    )::SagbiWeightResult
    n = length(vars)
    flat_E, flat_C, block_ranges = extract_basis_exponents(groups, vars, ec_cache)
    supports = deduplicated_shifted_supports(flat_E)

    ok_rat, rat_polys = build_rational_polys(flat_E, flat_C)
    if ok_rat
        return detect_sagbi_weight_compiled(
            supports, flat_E, rat_polys, block_ranges, n, 0.0, search_all_orthants,
        )
    end
    cplx_polys, tol = build_complex_polys(flat_E, flat_C)
    return detect_sagbi_weight_compiled(
        supports, flat_E, cplx_polys, block_ranges, n, tol, search_all_orthants,
    )
end

"""
    detect_sagbi_weight(basis; variables = Expression[], search_all_orthants = true) -> SagbiWeightResult

Search for an integer weight vector `w` such that `s * basis` is a SAGBI basis
with respect to `w` (min-convention).

Searches the negative orthant `w < 0` first (matching global term orders), and
when `search_all_orthants = true`, falls back to searching all maximal cones of
the common refinement of the Newton polytopes of `basis`.
"""
function detect_sagbi_weight(
        basis::AbstractVector;
        variables::AbstractVector = Expression[],
        search_all_orthants::Bool = true,
    )::SagbiWeightResult
    groups = normalize_basis(basis)
    vars = infer_basis_variables(groups, variables)
    ec_cache = Dict{Expression, Tuple{Matrix{Int32}, Vector{ComplexF64}}}()
    return detect_sagbi_weight_from_cache(groups, vars, ec_cache, search_all_orthants)
end

function detect_sagbi_weight_compiled(
        supports::Vector{Vector{Vector{Int}}},
        flat_E::Vector{Matrix{Int32}},
        polys::Vector{SparsePoly{C}},
        block_ranges::Vector{UnitRange{Int}},
        n::Int,
        tol::Float64,
        search_all_orthants::Bool,
    )::SagbiWeightResult where {C <: Number}
    w_init = fill(-1, n)
    # First search the negative orthant: -w_j > 0 for all j = 1..n.
    neg_rows = Vector{Vector{Int}}(undef, n)
    for j in 1:n
        r = zeros(Int, n)
        r[j] = -1
        neg_rows[j] = r
    end
    found, w = search_sagbi_cones(
        supports, 1, neg_rows, w_init, flat_E, polys, block_ranges, n, tol,
    )
    found && return SagbiWeightResult(SagbiWeightCode.FOUND, w)

    if search_all_orthants
        all_rows = Vector{Int}[]
        found, w = search_sagbi_cones(
            supports, 1, all_rows, w_init, flat_E, polys, block_ranges, n, tol,
        )
        found && return SagbiWeightResult(SagbiWeightCode.FOUND, w)
    end

    return SagbiWeightResult(SagbiWeightCode.NOT_FOUND, Int[])
end
