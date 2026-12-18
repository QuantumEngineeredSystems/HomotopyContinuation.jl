struct MultiHomogeneousStartSystem <: AbstractSystem
    D::Matrix{Int}
    k::Vector{Int}
    groups::Vector{Vector{Int}}
    C::Vector{Matrix{ComplexF64}}
    is_proj::Vector{Bool}
    id_prefix::Vector{Bool}
    n::Int
    m::Int
    b_f64::FSVec{ComplexF64}
    db_f64::FSVec{ComplexF64}
    f_f64::FSVec{ComplexF64}
    pref_f64::FSVec{ComplexF64}
    b_df64::FSVec{ComplexDF64}
    db_df64::FSVec{ComplexDF64}
    f_df64::FSVec{ComplexDF64}
    pref_df64::FSVec{ComplexDF64}
end

function MultiHomogeneousStartSystem(
        D::Matrix{Int}, k::Vector{Int}, groups::Vector{Vector{Int}},
        C::Vector{Matrix{ComplexF64}}, is_proj::Vector{Bool}, n::Int,
    )::MultiHomogeneousStartSystem
    M = length(groups)
    N = size(D, 2)
    m = N + count(is_proj)
    id_prefix = Vector{Bool}(undef, M)
    @inbounds for j in 1:M
        kj = k[j]
        Cj = C[j]
        ok = true
        for i in 1:min(kj, N), l in 1:kj
            if Cj[l, i] != (l == i ? one(ComplexF64) : zero(ComplexF64))
                ok = false
                break
            end
        end
        id_prefix[j] = ok
    end
    return MultiHomogeneousStartSystem(
        D, k, groups, C, is_proj, id_prefix, n, m,
        FSVec{ComplexF64}(zeros(ComplexF64, M)),
        FSVec{ComplexF64}(zeros(ComplexF64, M)),
        FSVec{ComplexF64}(zeros(ComplexF64, M)),
        FSVec{ComplexF64}(zeros(ComplexF64, M)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, M)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, M)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, M)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, M)),
    )
end

clone_system(F::MultiHomogeneousStartSystem)::MultiHomogeneousStartSystem =
    MultiHomogeneousStartSystem(F.D, F.k, F.groups, F.C, F.is_proj, F.n)

Base.size(F::MultiHomogeneousStartSystem)::Tuple{Int, Int} = (F.m, F.n)

@inline mh_buffers(F::MultiHomogeneousStartSystem, ::Type{ComplexF64}) =
    (F.b_f64, F.db_f64, F.f_f64, F.pref_f64)
@inline mh_buffers(F::MultiHomogeneousStartSystem, ::Type{ComplexDF64}) =
    (F.b_df64, F.db_df64, F.f_df64, F.pref_df64)

@inline function mh_pow_and_deriv(x::T, d::Int)::Tuple{T, T} where {T}
    d == 1 && return (x, one(T))
    d == 2 && return (x * x, 2.0 * x)
    if d == 3
        x2 = x * x
        return (x2 * x, 3.0 * x2)
    end
    xm1 = td_pow(x, d - 1)
    return (xm1 * x, d * xm1)
end

# Division-free truncated Taylor powers for orders 1..3 so near-zero hyperplanes
# `b_j(x) ≈ 0` never divide by `b_0`.
@inline function mh_mul_t2(a0::T, a1::T, b0::T, b1::T)::Tuple{T, T} where {T}
    return (a0 * b0, a0 * b1 + a1 * b0)
end

@inline function mh_mul_t3(
        a0::T, a1::T, a2::T, b0::T, b1::T, b2::T,
    )::Tuple{T, T, T} where {T}
    return (
        a0 * b0,
        a0 * b1 + a1 * b0,
        a0 * b2 + a1 * b1 + a2 * b0,
    )
end

@inline function mh_mul_t4(
        a0::T, a1::T, a2::T, a3::T, b0::T, b1::T, b2::T, b3::T,
    )::Tuple{T, T, T, T} where {T}
    return (
        a0 * b0,
        a0 * b1 + a1 * b0,
        a0 * b2 + a1 * b1 + a2 * b0,
        a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
    )
end

@inline function mh_pow_t2(a0::T, a1::T, d::Int)::Tuple{T, T} where {T}
    d == 1 && return (a0, a1)
    d == 2 && return (a0 * a0, 2.0 * (a0 * a1))
    if d == 3
        a02 = a0 * a0
        return (a02 * a0, 3.0 * (a02 * a1))
    end
    r0, r1 = one(T), zero(T)
    b0, b1 = a0, a1
    e = d
    while e > 0
        if isodd(e)
            r0, r1 = mh_mul_t2(r0, r1, b0, b1)
        end
        e >>= 1
        e > 0 && (b0, b1 = (b0 * b0, 2.0 * (b0 * b1)))
    end
    return (r0, r1)
end

@inline function mh_pow_t3(a0::T, a1::T, a2::T, d::Int)::Tuple{T, T, T} where {T}
    d == 1 && return (a0, a1, a2)
    d == 2 && return (a0 * a0, 2.0 * (a0 * a1), 2.0 * (a0 * a2) + a1 * a1)
    if d == 3
        a02 = a0 * a0
        return (a02 * a0, 3.0 * (a02 * a1), 3.0 * (a02 * a2 + a0 * (a1 * a1)))
    end
    r0, r1, r2 = one(T), zero(T), zero(T)
    b0, b1, b2 = a0, a1, a2
    e = d
    while e > 0
        if isodd(e)
            r0, r1, r2 = mh_mul_t3(r0, r1, r2, b0, b1, b2)
        end
        e >>= 1
        e > 0 && (b0, b1, b2 = (b0 * b0, 2.0 * (b0 * b1), 2.0 * (b0 * b2) + b1 * b1))
    end
    return (r0, r1, r2)
end

@inline function mh_pow_t4(
        a0::T, a1::T, a2::T, a3::T, d::Int,
    )::Tuple{T, T, T, T} where {T}
    d == 1 && return (a0, a1, a2, a3)
    if d == 2
        return (
            a0 * a0,
            2.0 * (a0 * a1),
            2.0 * (a0 * a2) + a1 * a1,
            2.0 * (a0 * a3 + a1 * a2),
        )
    end
    if d == 3
        a02 = a0 * a0
        a12 = a1 * a1
        return (
            a02 * a0,
            3.0 * (a02 * a1),
            3.0 * (a02 * a2 + a0 * a12),
            3.0 * (a02 * a3 + 2.0 * (a0 * a1 * a2)) + a12 * a1,
        )
    end
    r0, r1, r2, r3 = one(T), zero(T), zero(T), zero(T)
    b0, b1, b2, b3 = a0, a1, a2, a3
    e = d
    while e > 0
        if isodd(e)
            r0, r1, r2, r3 = mh_mul_t4(r0, r1, r2, r3, b0, b1, b2, b3)
        end
        e >>= 1
        if e > 0
            b0, b1, b2, b3 = (
                b0 * b0,
                2.0 * (b0 * b1),
                2.0 * (b0 * b2) + b1 * b1,
                2.0 * (b0 * b3 + b1 * b2),
            )
        end
    end
    return (r0, r1, r2, r3)
end

@inline function mh_eval_equation(
        F::MultiHomogeneousStartSystem, x::FSVec{T}, i::Int,
    )::T where {T <: Union{ComplexF64, ComplexDF64}}
    D = F.D
    groups = F.groups
    C = F.C
    k = F.k
    is_proj = F.is_proj
    id_prefix = F.id_prefix
    M = length(groups)
    val = one(T)
    first_factor = true
    @inbounds for j in 1:M
        d = D[j, i]
        d == 0 && continue
        gj = groups[j]
        kj = k[j]
        b = if id_prefix[j] && i <= kj
            x[gj[i]]
        else
            Cj = C[j]
            s = zero(T)
            for l in 1:kj
                s += convert(T, Cj[l, i]) * x[gj[l]]
            end
            s
        end
        fj = is_proj[j] ? td_pow(b, d) - td_pow(x[gj[end]], d) : td_pow(b, d) - one(T)
        if first_factor
            val = fj
            first_factor = false
        else
            val *= fj
        end
    end
    return val
end

function evaluate!(
        u::FSVec{U}, F::MultiHomogeneousStartSystem,
        x::FSVec{T}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {U <: Union{ComplexF64, ComplexDF64}, T <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    @inbounds for i in 1:N
        u[i] = convert(U, mh_eval_equation(F, x, i))
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        u[row] = convert(U, x[groups[j][end]] - one(T))
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{T}, U::FSMat{T},
        F::MultiHomogeneousStartSystem, x::FSVec{T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    fill!(U, zero(T))
    D = F.D
    groups = F.groups
    C = F.C
    k = F.k
    is_proj = F.is_proj
    id_prefix = F.id_prefix
    M = length(groups)
    N = size(D, 2)
    _, db_buf, f_buf, pref_buf = mh_buffers(F, T)

    @inbounds for i in 1:N
        acc = one(T)
        for j in 1:M
            d = D[j, i]
            pref_buf[j] = acc
            d == 0 && continue
            gj = groups[j]
            kj = k[j]
            b = if id_prefix[j] && i <= kj
                x[gj[i]]
            else
                Cj = C[j]
                s = zero(T)
                for l in 1:kj
                    s += convert(T, Cj[l, i]) * x[gj[l]]
                end
                s
            end
            bd, dbd = mh_pow_and_deriv(b, d)
            db_buf[j] = dbd
            fj = if is_proj[j]
                bd - td_pow(x[gj[end]], d)
            else
                bd - one(T)
            end
            f_buf[j] = fj
            acc *= fj
        end
        u[i] = acc

        suff = one(T)
        for j in M:-1:1
            d = D[j, i]
            d == 0 && continue
            cof = pref_buf[j] * suff
            suff *= f_buf[j]
            db = cof * db_buf[j]
            gj = groups[j]
            kj = k[j]
            if id_prefix[j] && i <= kj
                U[i, gj[i]] += db
            else
                Cj = C[j]
                for l in 1:kj
                    U[i, gj[l]] += db * convert(T, Cj[l, i])
                end
            end
            if is_proj[j]
                w_idx = gj[end]
                U[i, w_idx] -= cof * total_degree_jacobian_entry(x[w_idx], d)
            end
        end
    end

    row = N
    @inbounds for j in 1:M
        is_proj[j] || continue
        row += 1
        w_idx = groups[j][end]
        u[row] = x[w_idx] - one(T)
        U[row, w_idx] = one(T)
    end
    return nothing
end

function taylor!(
        u::FSVec{T}, ::Val{1}, ::MultiHomogeneousStartSystem,
        ::FSVec{T}, ::TaylorVector{2, P},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    fill!(u, zero(T))
    return nothing
end

@inline function mh_taylor_eq_t2(
        F::MultiHomogeneousStartSystem, data::FSMat{T}, i::Int,
    )::Tuple{T, T} where {T}
    D = F.D
    groups = F.groups
    C = F.C
    k = F.k
    is_proj = F.is_proj
    id_prefix = F.id_prefix
    M = length(groups)
    a0, a1 = one(T), zero(T)
    first_factor = true
    @inbounds for j in 1:M
        d = D[j, i]
        d == 0 && continue
        gj = groups[j]
        kj = k[j]
        b0, b1 = if id_prefix[j] && i <= kj
            g = gj[i]
            (data[1, g], data[2, g])
        else
            Cj = C[j]
            s0, s1 = zero(T), zero(T)
            for l in 1:kj
                c = convert(T, Cj[l, i])
                g = gj[l]
                s0 += c * data[1, g]
                s1 += c * data[2, g]
            end
            (s0, s1)
        end
        f0, f1 = mh_pow_t2(b0, b1, d)
        if is_proj[j]
            gw = gj[end]
            w0, w1 = mh_pow_t2(data[1, gw], data[2, gw], d)
            f0 -= w0
            f1 -= w1
        else
            f0 -= one(T)
        end
        if first_factor
            a0, a1 = f0, f1
            first_factor = false
        else
            a0, a1 = mh_mul_t2(a0, a1, f0, f1)
        end
    end
    return (a0, a1)
end

@inline function mh_taylor_eq_t3(
        F::MultiHomogeneousStartSystem, data::FSMat{T}, i::Int,
    )::Tuple{T, T, T} where {T}
    D = F.D
    groups = F.groups
    C = F.C
    k = F.k
    is_proj = F.is_proj
    id_prefix = F.id_prefix
    M = length(groups)
    a0, a1, a2 = one(T), zero(T), zero(T)
    first_factor = true
    @inbounds for j in 1:M
        d = D[j, i]
        d == 0 && continue
        gj = groups[j]
        kj = k[j]
        b0, b1, b2 = if id_prefix[j] && i <= kj
            g = gj[i]
            (data[1, g], data[2, g], data[3, g])
        else
            Cj = C[j]
            s0, s1, s2 = zero(T), zero(T), zero(T)
            for l in 1:kj
                c = convert(T, Cj[l, i])
                g = gj[l]
                s0 += c * data[1, g]
                s1 += c * data[2, g]
                s2 += c * data[3, g]
            end
            (s0, s1, s2)
        end
        f0, f1, f2 = mh_pow_t3(b0, b1, b2, d)
        if is_proj[j]
            gw = gj[end]
            w0, w1, w2 = mh_pow_t3(data[1, gw], data[2, gw], data[3, gw], d)
            f0 -= w0
            f1 -= w1
            f2 -= w2
        else
            f0 -= one(T)
        end
        if first_factor
            a0, a1, a2 = f0, f1, f2
            first_factor = false
        else
            a0, a1, a2 = mh_mul_t3(a0, a1, a2, f0, f1, f2)
        end
    end
    return (a0, a1, a2)
end

@inline function mh_taylor_eq_t4(
        F::MultiHomogeneousStartSystem, data::FSMat{T}, i::Int,
    )::Tuple{T, T, T, T} where {T}
    D = F.D
    groups = F.groups
    C = F.C
    k = F.k
    is_proj = F.is_proj
    id_prefix = F.id_prefix
    M = length(groups)
    a0, a1, a2, a3 = one(T), zero(T), zero(T), zero(T)
    first_factor = true
    @inbounds for j in 1:M
        d = D[j, i]
        d == 0 && continue
        gj = groups[j]
        kj = k[j]
        b0, b1, b2, b3 = if id_prefix[j] && i <= kj
            g = gj[i]
            (data[1, g], data[2, g], data[3, g], data[4, g])
        else
            Cj = C[j]
            s0, s1, s2, s3 = zero(T), zero(T), zero(T), zero(T)
            for l in 1:kj
                c = convert(T, Cj[l, i])
                g = gj[l]
                s0 += c * data[1, g]
                s1 += c * data[2, g]
                s2 += c * data[3, g]
                s3 += c * data[4, g]
            end
            (s0, s1, s2, s3)
        end
        f0, f1, f2, f3 = mh_pow_t4(b0, b1, b2, b3, d)
        if is_proj[j]
            gw = gj[end]
            w0, w1, w2, w3 = mh_pow_t4(data[1, gw], data[2, gw], data[3, gw], data[4, gw], d)
            f0 -= w0
            f1 -= w1
            f2 -= w2
            f3 -= w3
        else
            f0 -= one(T)
        end
        if first_factor
            a0, a1, a2, a3 = f0, f1, f2, f3
            first_factor = false
        else
            a0, a1, a2, a3 = mh_mul_t4(a0, a1, a2, a3, f0, f1, f2, f3)
        end
    end
    return (a0, a1, a2, a3)
end

function taylor!(
        u::FSVec{T}, ::Val{1}, F::MultiHomogeneousStartSystem,
        tx::TaylorVector{2, T},
        ::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    data = tx.data
    @inbounds for i in 1:N
        _, a1 = mh_taylor_eq_t2(F, data, i)
        u[i] = a1
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        u[row] = data[2, groups[j][end]]
    end
    return nothing
end

function taylor!(
        u::FSVec{T}, ::Val{2}, F::MultiHomogeneousStartSystem,
        tx::TaylorVector{3, T},
        ::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    data = tx.data
    @inbounds for i in 1:N
        _, _, a2 = mh_taylor_eq_t3(F, data, i)
        u[i] = a2
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        u[row] = data[3, groups[j][end]]
    end
    return nothing
end

function taylor!(
        u::FSVec{T}, ::Val{3}, F::MultiHomogeneousStartSystem,
        tx::TaylorVector{4, T},
        ::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    data = tx.data
    @inbounds for i in 1:N
        _, _, _, a3 = mh_taylor_eq_t4(F, data, i)
        u[i] = a3
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        u[row] = data[4, groups[j][end]]
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, ::Val{2},
        F::MultiHomogeneousStartSystem, tx::TaylorVector{3, T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    data = tx.data
    @inbounds for i in 1:N
        _, a1, a2 = mh_taylor_eq_t3(F, data, i)
        u_prev[i] = a1
        u_curr[i] = a2
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        gw = groups[j][end]
        u_prev[row] = data[2, gw]
        u_curr[row] = data[3, gw]
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, ::Val{3},
        F::MultiHomogeneousStartSystem, tx::TaylorVector{4, T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    N = size(F.D, 2)
    data = tx.data
    @inbounds for i in 1:N
        _, _, a2, a3 = mh_taylor_eq_t4(F, data, i)
        u_prev[i] = a2
        u_curr[i] = a3
    end
    row = N
    groups = F.groups
    is_proj = F.is_proj
    @inbounds for j in eachindex(groups)
        is_proj[j] || continue
        row += 1
        gw = groups[j][end]
        u_prev[row] = data[3, gw]
        u_curr[row] = data[4, gw]
    end
    return nothing
end
