struct TruncatedTaylorSeries{N, T}
    val::NTuple{N, T}

    function TruncatedTaylorSeries{N, T}(val::Tuple{T, Vararg{T}}) where {N, T}
        return new{N, T}(val)
    end

    function TruncatedTaylorSeries(val::Tuple{T, Vararg{T}}) where {T}
        return new{length(val), T}(val)
    end
end
const TTS{N, T} = TruncatedTaylorSeries{N, T}

TTS(v::Tuple) = TTS(promote(v...))

TTS(x::Number) = TTS((x,))

function TTS{N, T}(x::S) where {N, T, S <: Number}
    return convert(TTS{N, T}, x)
end

@inline TTS{3, T}(x::TTS{2, T}) where {T} = TTS{3, T}((x.val[1], x.val[2], zero(T)))
@inline TTS{4, T}(x::TTS{2, T}) where {T} = TTS{4, T}((x.val[1], x.val[2], zero(T), zero(T)))

Base.show(io::IO, x::TruncatedTaylorSeries) = show(io, x.val)
Base.eltype(::TTS{N, T}) where {N, T} = T
Base.length(::TTS{N, T}) where {N, T} = N

Base.getindex(x::TTS{N, T}, k::Integer) where {N, T} = x.val[k + 1]

Base.iterate(x::TruncatedTaylorSeries) = iterate(x.val)
Base.iterate(x::TruncatedTaylorSeries, s) = iterate(x.val, s)

Base.:(==)(tx::TruncatedTaylorSeries, ty::TruncatedTaylorSeries) = tx.val == ty.val

Base.zero(::TTS{N, T}) where {N, T} = convert(TTS{N, T}, zero(T))
Base.zero(::Type{TTS{N, T}}) where {N, T} = convert(TTS{N, T}, zero(T))
Base.one(::TTS{N, T}) where {N, T} = convert(TTS{N, T}, one(T))
Base.one(::Type{TTS{N, T}}) where {N, T} = convert(TTS{N, T}, one(T))

function Base.convert(
        ::Type{TTS{N, T}},
        x::TTS{K, S},
    ) where {N, T, K, S}
    return TTS(
        ntuple(Val(N)) do i
            if i <= K
                convert(T, x.val[i])
            else
                zero(T)
            end
        end
    )
end

function Base.convert(
        ::Type{TTS{N, T}},
        x::S,
    ) where {N, T, S <: Number}
    return TTS(
        ntuple(Val(N)) do i
            if i == 1
                convert(T, x)
            else
                zero(T)
            end
        end
    )
end

function Base.convert(
        ::Type{TTS{N, T}},
        x::Tuple,
    ) where {N, T}
    return convert(TTS{N, T}, TTS(x))
end

Base.:*(c::Number, x::TTS{N, T}) where {N, T} = TTS(ntuple(i -> c * x.val[i], Val(N)))
Base.:*(x::TTS{N, T}, c::Number) where {N, T} = TTS(ntuple(i -> x.val[i] * c, Val(N)))
Base.:+(x::TTS{N, T}, y::TTS{N, T}) where {N, T} = TTS(ntuple(i -> x.val[i] + y.val[i], Val(N)))
Base.:-(x::TTS{N, T}, y::TTS{N, T}) where {N, T} = TTS(ntuple(i -> x.val[i] - y.val[i], Val(N)))
Base.:-(x::TTS{N, T}) where {N, T} = TTS(ntuple(i -> -x.val[i], Val(N)))


@noinline throw_taylor_vector_rows() =
    throw(DimensionMismatch("TaylorVector backing matrix has fewer than N rows"))

"""
    TaylorVector{N,T}(n::Integer)

A vector of `n` truncated Taylor series with `N` coefficients of type `T`, the
input and output type of [`taylor!`](@ref). `tv[i] = (x₀, x₁, …)` sets the
coefficients of entry `i`, and `tv[i][k]` returns its order-`k` coefficient for
`k = 0, …, N-1`. A new `TaylorVector` is zero.
"""
struct TaylorVector{N, T} <: AbstractVector{TTS{N, T}}
    data::FSMat{T}
    function TaylorVector{N, T}(data::FSMat{T}) where {N, T}
        size(data, 1) >= N || throw_taylor_vector_rows()
        return new{N, T}(data)
    end
end

function TaylorVector{N, T}(n::Integer) where {N, T}
    return TaylorVector{N, T}(FSMat{T}(zeros(T, N, n)))
end

Base.length(tv::TaylorVector) = size(tv.data, 2)
Base.size(tv::TaylorVector) = (length(tv),)
Base.eltype(::Type{TaylorVector{N, T}}) where {N, T} = TTS{N, T}
Base.IndexStyle(::Type{<:TaylorVector}) = IndexLinear()
Base.fill!(tv::TaylorVector, x) = (fill!(tv.data, x); tv)

"""
    vectors(tv::TaylorVector{N}) -> NTuple{N}

The coefficient vectors `x₀, …, x_{N-1}` of `tv`, as views.
"""
@generated function vectors(tv::TaylorVector{N}) where {N}
    return Expr(:tuple, (:(view(tv.data, $k, :)) for k in 1:N)...)
end

@generated function Base.getindex(tv::TaylorVector{N, T}, i::Integer) where {N, T}
    return quote
        Base.@_propagate_inbounds_meta
        @boundscheck checkbounds(tv, i)
        x = tv.data
        mem = x.mem
        base = (i - 1) * size(x, 1)
        TTS($(Expr(:tuple, (:(mem[base + $k]) for k in 1:N)...)))
    end
end

function Base.setindex!(tv::TaylorVector{N, T}, x, i::Integer) where {N, T}
    return setindex!(tv, convert(TTS{N, T}, x), i)
end

@generated function Base.setindex!(
        tv::TaylorVector{N, T},
        x::TTS{N, T},
        i::Integer,
    ) where {N, T}
    return quote
        Base.@_propagate_inbounds_meta
        @boundscheck checkbounds(tv, i)
        d = tv.data
        mem = d.mem
        base = (i - 1) * size(d, 1)
        $((:(mem[base + $k] = x.val[$k]) for k in 1:N)...)
        x
    end
end

@inline function taylor_op_identity(a::TTS{N, T}) where {N, T}
    return a
end

@generated function taylor_op_neg(a::TTS{N, T}) where {N, T}
    terms = Expr[:(-(a.val[$k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_add(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    terms = Expr[:(a.val[$k] + b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_add(a::TTS{N, T}, b::T) where {N, T <: Number}
    terms = Expr[k == 1 ? :(a.val[1] + b) : :(a.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_add(a::T, b::TTS{N, T}) where {N, T <: Number}
    terms = Expr[k == 1 ? :(a + b.val[1]) : :(b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@inline taylor_op_add(a::TTS{2, T}, b::TTS{3, T}) where {T <: Number} =
    TTS((a.val[1] + b.val[1], a.val[2] + b.val[2], b.val[3]))
@inline taylor_op_add(a::TTS{3, T}, b::TTS{2, T}) where {T <: Number} =
    TTS((a.val[1] + b.val[1], a.val[2] + b.val[2], a.val[3]))
@inline taylor_op_add(a::TTS{2, T}, b::TTS{4, T}) where {T <: Number} =
    TTS((a.val[1] + b.val[1], a.val[2] + b.val[2], b.val[3], b.val[4]))
@inline taylor_op_add(a::TTS{4, T}, b::TTS{2, T}) where {T <: Number} =
    TTS((a.val[1] + b.val[1], a.val[2] + b.val[2], a.val[3], a.val[4]))

@generated function taylor_op_sub(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    terms = Expr[:(a.val[$k] - b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_sub(a::TTS{N, T}, b::T) where {N, T <: Number}
    terms = Expr[k == 1 ? :(a.val[1] - b) : :(a.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_sub(a::T, b::TTS{N, T}) where {N, T <: Number}
    terms = Expr[k == 1 ? :(a - b.val[1]) : :(-(b.val[$k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@inline taylor_op_sub(a::TTS{2, T}, b::TTS{3, T}) where {T <: Number} =
    TTS((a.val[1] - b.val[1], a.val[2] - b.val[2], -b.val[3]))
@inline taylor_op_sub(a::TTS{3, T}, b::TTS{2, T}) where {T <: Number} =
    TTS((a.val[1] - b.val[1], a.val[2] - b.val[2], a.val[3]))
@inline taylor_op_sub(a::TTS{2, T}, b::TTS{4, T}) where {T <: Number} =
    TTS((a.val[1] - b.val[1], a.val[2] - b.val[2], -b.val[3], -b.val[4]))
@inline taylor_op_sub(a::TTS{4, T}, b::TTS{2, T}) where {T <: Number} =
    TTS((a.val[1] - b.val[1], a.val[2] - b.val[2], a.val[3], a.val[4]))

function expr_sum(terms::Vector{Expr})::Expr
    acc = terms[1]
    for i in 2:length(terms)
        acc = Expr(:call, :+, acc, terms[i])
    end
    return acc
end

function cauchy_product_exprs(N::Int)::Vector{Expr}
    exprs = Vector{Expr}(undef, N)
    for k in 1:N
        terms = Expr[:(a.val[$j] * b.val[$(k + 1 - j)]) for j in 1:k]
        exprs[k] = expr_sum(terms)
    end
    return exprs
end

@generated function taylor_op_mul(a::TTS{N, T}, b::TTS{N, T}) where {N, T}
    exprs = cauchy_product_exprs(N)
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mul(a::T, b::TTS{N, T}) where {N, T <: Number}
    terms = Expr[:(a * b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@generated function taylor_op_mul(a::TTS{N, T}, b::T) where {N, T <: Number}
    terms = Expr[:(a.val[$k] * b) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, terms...)))
    end
end

@inline taylor_op_mul(a::TTS{2, T}, b::TTS{3, T}) where {T <: Number} = TTS(
    (
        a.val[1] * b.val[1],
        a.val[1] * b.val[2] + a.val[2] * b.val[1],
        a.val[1] * b.val[3] + a.val[2] * b.val[2],
    ),
)
@inline taylor_op_mul(a::TTS{3, T}, b::TTS{2, T}) where {T <: Number} = TTS(
    (
        a.val[1] * b.val[1],
        a.val[1] * b.val[2] + a.val[2] * b.val[1],
        a.val[2] * b.val[2] + a.val[3] * b.val[1],
    ),
)
@inline taylor_op_mul(a::TTS{2, T}, b::TTS{4, T}) where {T <: Number} = TTS(
    (
        a.val[1] * b.val[1],
        a.val[1] * b.val[2] + a.val[2] * b.val[1],
        a.val[1] * b.val[3] + a.val[2] * b.val[2],
        a.val[1] * b.val[4] + a.val[2] * b.val[3],
    ),
)
@inline taylor_op_mul(a::TTS{4, T}, b::TTS{2, T}) where {T <: Number} = TTS(
    (
        a.val[1] * b.val[1],
        a.val[1] * b.val[2] + a.val[2] * b.val[1],
        a.val[2] * b.val[2] + a.val[3] * b.val[1],
        a.val[3] * b.val[2] + a.val[4] * b.val[1],
    ),
)

# c[k] = -(Σ_{j<k} c[j] a[k-j]) / a[0] for k ≥ 1
@generated function taylor_op_inv(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    push!(stmts, :(c1 = op_inv(a.val[1])))
    for k in 2:N
        sum_terms = Expr[]
        for j in 1:(k - 1)
            push!(sum_terms, :($(Symbol(:c, j)) * a.val[$(k + 1 - j)]))
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:c, k)) = -($sum_expr * c1)))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# c[k] = 2 Σ_{j ≤ (k-1)/2} a[j] a[k-j] + (iseven(k) ? a[k/2]² : 0)
@generated function taylor_op_sqr(a::TTS{N, T}) where {N, T}
    return taylor_sqr_body(N)
end

@generated function taylor_op_cb(a::TTS{N, T}) where {N, T}
    N <= 4 && return taylor_cb_body(N)
    return quote
        Base.@_inline_meta
        taylor_op_mul(taylor_op_sqr(a), a)
    end
end

# c[k] = (a[k] - Σ_{j=1}^{k-1} c[j] c[k-j]) / (2c[0]) for k ≥ 1
@generated function taylor_op_sqrt(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    push!(stmts, :(c1 = sqrt(a.val[1])))
    if N >= 2
        push!(stmts, :(i2c1 = op_inv(c1 + c1)))
        push!(stmts, :(c2 = a.val[2] * i2c1))
    end
    for k in 3:N
        sum_terms = Expr[]
        for j in 2:(k - 1)
            push!(sum_terms, :($(Symbol(:c, j)) * $(Symbol(:c, k + 1 - j))))
        end
        sum_expr = expr_sum(sum_terms)
        push!(stmts, :($(Symbol(:c, k)) = (a.val[$k] - $sum_expr) * i2c1))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# Positive integer exponents use division-free binomial formulas (orders <= 3) or
# binary exponentiation, avoiding `inv(a[0])` overflow on subnormals and premature
# underflow of `a[0]^r` corrupting higher coefficients. Negative exponents at `a[0] = 0`
# are genuine poles.
@inline pow_int_to_real(::Type{RT}, r::Integer) where {RT} = RT(r)
@inline pow_int_to_real(
    ::Type{RT}, r::Union{Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32},
) where {RT} = RT(Int64(r))

@inline pow_binomial_c1(::Type{T}, r::Integer) where {T} = pow_int_to_real(float(real(T)), r)

@inline function pow_binomial_c12(::Type{T}, r::Integer) where {T}
    RT = float(real(T))
    if r <= 2_000_000
        r64 = Int64(r)
        c2 = iseven(r64) ? (r64 >> 1) * (r64 - 1) : r64 * ((r64 - 1) >> 1)
        return (RT(r64), RT(c2))
    end
    rf = pow_int_to_real(RT, r)
    return (rf, rf * (rf - one(RT)) / 2)
end

@inline function pow_binomial_c123(::Type{T}, r::Integer) where {T}
    RT = float(real(T))
    if r <= 2_000_000
        r64 = Int64(r)
        c2 = iseven(r64) ? (r64 >> 1) * (r64 - 1) : r64 * ((r64 - 1) >> 1)
        c3 = c2 % 3 == 0 ? div(c2, 3) * (r64 - 2) : c2 * div(r64 - 2, 3)
        return (RT(r64), RT(c2), RT(c3))
    end
    rf = pow_int_to_real(RT, r)
    c2 = rf * (rf - one(RT)) / 2
    return (rf, c2, c2 * (rf - RT(2)) / 3)
end

@generated function taylor_op_pow_int_pos(
        a::TTS{N, T}, r::I,
    ) where {N, T, I <: Integer}
    return taylor_pow_pos_body(N)
end

"""
    taylor_op_pow_int(a::TruncatedTaylorSeries, r::Integer) -> TruncatedTaylorSeries

The truncated series of `a^r`.
"""
@inline function taylor_op_pow_int(a::TTS{N, T}, r::I) where {N, T, I <: Integer}
    if iszero(r)
        w0 = isnan(a.val[1]) ? a.val[1] : one(T)
        return TTS(
            ntuple(
                k -> k == 1 ? w0 : (isnan(w0) ? w0 : zero(T) * a.val[k]),
                Val(N),
            ),
        )
    elseif r > 0
        r == 1 && return a
        r == 2 && return taylor_op_sqr(a)
        r == 3 && return taylor_op_cb(a)
        return taylor_op_pow_int_pos(a, r)
    end
    return taylor_op_pow_int_recurrence(a, r)
end

function taylor_pow_by_squaring(a::TTS{N, T}, r::I) where {N, T, I <: Integer}
    n = r
    base = a
    result = one(TTS{N, T})
    while n > 0
        if isodd(n)
            result = taylor_op_mul(result, base)
        end
        n >>= 1
        n > 0 && (base = taylor_op_sqr(base))
    end
    return result
end

# Griewank & Walther, Ch. 13: w[k] = Σ_{j=1}^{k} (r j - (k-j)) a[j] w[k-j] / (k a[0]);
# only w[0] depends on whether `r` is an integer.
function taylor_pow_recurrence_expr(N::Int, w0_call::Symbol)::Expr
    return taylor_pow_typed_body(N, w0_call, false)
end

@generated function taylor_op_pow_int_recurrence(
        a::TTS{N, T}, r::I,
    ) where {N, T, I <: Integer}
    is_f64 = T === Float64 || T === ComplexF64
    return is_f64 ? taylor_pow_typed_body(N, :op_pow_int, true) :
        taylor_pow_recurrence_expr(N, :op_pow_int)
end

@generated function taylor_op_pow_recurrence(
        a::TTS{N, T}, r::R,
    ) where {N, T, R <: Number}
    is_f64 = T === Float64 || T === ComplexF64
    return is_f64 ? taylor_pow_typed_body(N, :op_pow, true) :
        taylor_pow_recurrence_expr(N, :op_pow)
end

# Only the order-0 coefficient of the constant exponent matters; a vanishing `a[0]`
# is a branch point, reported as non-finite.
@inline taylor_op_pow(a::TTS{N, T}, r::TTS{N, S}) where {N, T, S} =
    taylor_op_pow_recurrence(a, r.val[1])

# s[k] = Σ_{j=1}^{k} j a[j] c[k-j] / k,  c[k] = -Σ_{j=1}^{k} j a[j] s[k-j] / k
@generated function taylor_op_sin(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    if N == 1
        push!(stmts, :(s1 = sin(a.val[1])))
    else
        push!(stmts, :((s1, c1) = sincos(a.val[1])))
        for k in 2:N
            sum_terms = Expr[]
            for j in 1:(k - 1)
                push!(sum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))))
            end
            sum_expr = expr_sum(sum_terms)
            push!(stmts, :($(Symbol(:s, k)) = ($sum_expr) / $(k - 1)))
            csum_terms = Expr[]
            for j in 1:(k - 1)
                push!(csum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))))
            end
            csum_expr = expr_sum(csum_terms)
            push!(stmts, :($(Symbol(:c, k)) = -($csum_expr) / $(k - 1)))
        end
    end
    svars = Symbol[Symbol(:s, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, svars...)))
    end
end

@generated function taylor_op_cos(a::TTS{N, T}) where {N, T}
    stmts = Expr[]
    if N == 1
        push!(stmts, :(c1 = cos(a.val[1])))
    else
        push!(stmts, :((s1, c1) = sincos(a.val[1])))
        for k in 2:N
            sum_terms = Expr[]
            for j in 1:(k - 1)
                push!(sum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))))
            end
            sum_expr = expr_sum(sum_terms)
            push!(stmts, :($(Symbol(:s, k)) = ($sum_expr) / $(k - 1)))
            csum_terms = Expr[]
            for j in 1:(k - 1)
                push!(csum_terms, :($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))))
            end
            csum_expr = expr_sum(csum_terms)
            push!(stmts, :($(Symbol(:c, k)) = -($csum_expr) / $(k - 1)))
        end
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# e[k] = Σ_{j=1}^{k} j a[j] e[k-j] / k
@generated function taylor_op_exp(a::TTS{N, T}) where {N, T}
    stmts = Expr[:(e1 = exp(a.val[1]))]
    for k in 2:N
        terms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:e, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:e, k)) = ($(expr_sum(terms))) / $(k - 1)))
    end
    evars = Symbol[Symbol(:e, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, evars...)))
    end
end

# l[k] = Σ_{j=1}^{k} j a[j] b[k-j] / k with b = 1/a, on the principal branch.
@generated function taylor_op_log(a::TTS{N, T}) where {N, T}
    stmts = Expr[:(l1 = log(a.val[1]))]
    if N >= 2
        push!(stmts, :(b = taylor_op_inv(a)))
        for k in 1:(N - 1)
            terms = Expr[
                :($j * a.val[$(j + 1)] * b.val[$(k - j + 1)]) for j in 1:k
            ]
            push!(stmts, :($(Symbol(:l, k + 1)) = ($(expr_sum(terms))) / $k))
        end
    end
    lvars = Symbol[Symbol(:l, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, lvars...)))
    end
end

# s[k] = Σ_{j=1}^{k} j a[j] c[k-j] / k,  c[k] = Σ_{j=1}^{k} j a[j] s[k-j] / k
function taylor_hyperbolic_stmts(N::Int)::Vector{Expr}
    stmts = Expr[:(s1 = sinh(a.val[1])), :(c1 = cosh(a.val[1]))]
    for k in 2:N
        sterms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:c, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:s, k)) = ($(expr_sum(sterms))) / $(k - 1)))
        cterms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:s, k - j))) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:c, k)) = ($(expr_sum(cterms))) / $(k - 1)))
    end
    return stmts
end

@generated function taylor_op_sinh(a::TTS{N, T}) where {N, T}
    stmts = N == 1 ? Expr[:(s1 = sinh(a.val[1]))] : taylor_hyperbolic_stmts(N)
    svars = Symbol[Symbol(:s, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, svars...)))
    end
end

@generated function taylor_op_cosh(a::TTS{N, T}) where {N, T}
    stmts = N == 1 ? Expr[:(c1 = cosh(a.val[1]))] : taylor_hyperbolic_stmts(N)
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

# t' = u a' with u = 1 ± t² for tan and tanh: t[k] = Σ_{j=1}^{k} j a[j] u[k-j] / k
function taylor_tangent_stmts(N::Int, t0::Symbol, sign::Int)::Vector{Expr}
    stmts = Expr[:(t1 = $t0(a.val[1]))]
    for k in 1:(N - 1)
        sq = expr_sum(
            Expr[:($(Symbol(:t, i)) * $(Symbol(:t, k + 1 - i))) for i in 1:k],
        )
        push!(
            stmts,
            k == 1 ? :($(Symbol(:u, 1)) = one(T) + $sign * $sq) :
                :($(Symbol(:u, k)) = $sign * $sq),
        )
        terms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:u, k + 1 - j))) for j in 1:k]
        push!(stmts, :($(Symbol(:t, k + 1)) = ($(expr_sum(terms))) / $k))
    end
    return stmts
end

@generated function taylor_op_tan(a::TTS{N, T}) where {N, T}
    stmts = taylor_tangent_stmts(N, :tan, 1)
    tvars = Symbol[Symbol(:t, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, tvars...)))
    end
end

@generated function taylor_op_tanh(a::TTS{N, T}) where {N, T}
    stmts = taylor_tangent_stmts(N, :tanh, -1)
    tvars = Symbol[Symbol(:t, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, tvars...)))
    end
end

# Solves `g · y′ = a′` with initial value `y(0) = y0` (used by `asin` and `atan`), so
# y[k] = (k*a[k] - Σ_{j=1}^{k-1} j*y[j]*g[k-j]) / (k*g[0]).
@generated function taylor_ode_inv_deriv(y0::T, a::TTS{N, T}, g::TTS{N, T}) where {N, T}
    stmts = Expr[:(y1 = y0)]
    N >= 2 && push!(stmts, :(ig1 = op_inv(g.val[1])))
    for k in 2:N
        m = k - 1
        expr = :($m * a.val[$k])
        if m >= 2
            sub = expr_sum(
                Expr[
                    :($j * $(Symbol(:y, j + 1)) * g.val[$(m - j + 1)]) for j in 1:(m - 1)
                ],
            )
            expr = :($expr - ($sub))
        end
        push!(stmts, :($(Symbol(:y, k)) = ($expr) * ig1 / $m))
    end
    yvars = Symbol[Symbol(:y, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, yvars...)))
    end
end

@inline function taylor_op_asin(a::TTS{N, T}) where {N, T}
    N == 1 && return TTS((asin(a.val[1]),))
    return taylor_ode_inv_deriv(
        asin(a.val[1]), a, taylor_op_sqrt(taylor_op_sub(one(TTS{N, T}), taylor_op_sqr(a))),
    )
end

# acos = π/2 - asin, so every coefficient past the first is negated.
@generated function taylor_op_acos(a::TTS{N, T}) where {N, T}
    N == 1 && return :(TTS((acos(a.val[1]),)))
    vars = Any[:(acos(a.val[1]))]
    for k in 2:N
        push!(vars, :(-y.val[$k]))
    end
    return quote
        Base.@_inline_meta
        y = taylor_op_asin(a)
        TTS($(Expr(:tuple, vars...)))
    end
end

@inline function taylor_op_atan(a::TTS{N, T}) where {N, T}
    N == 1 && return TTS((atan(a.val[1]),))
    return taylor_ode_inv_deriv(
        atan(a.val[1]), a, taylor_op_add(one(TTS{N, T}), taylor_op_sqr(a)),
    )
end

@generated function taylor_op_muladd(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:($(cp[k]) + c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_muladd(a::T, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(a * b.val[$k] + c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_muladd(a::TTS{N, T}, b::T, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(a.val[$k] * b + c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_muladd(a::TTS{N, T}, b::TTS{N, T}, c::T) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[k == 1 ? :($(cp[1]) + c) : cp[k] for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mulsub(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:($(cp[k]) - c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mulsub(a::T, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(a * b.val[$k] - c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mulsub(a::TTS{N, T}, b::T, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(a.val[$k] * b - c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_mulsub(a::TTS{N, T}, b::TTS{N, T}, c::T) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[k == 1 ? :($(cp[1]) - c) : cp[k] for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_submul(a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[:(c.val[$k] - $(cp[k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_submul(a::T, b::TTS{N, T}, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(c.val[$k] - a * b.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_submul(a::TTS{N, T}, b::T, c::TTS{N, T}) where {N, T <: Number}
    exprs = Expr[:(c.val[$k] - a.val[$k] * b) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@generated function taylor_op_submul(a::TTS{N, T}, b::TTS{N, T}, c::T) where {N, T <: Number}
    cp = cauchy_product_exprs(N)
    exprs = Expr[k == 1 ? :(c - $(cp[1])) : :(-($(cp[k]))) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end

@inline taylor_op_add(a::T, b::T) where {T <: Number} = a + b
@inline taylor_op_sub(a::T, b::T) where {T <: Number} = a - b
@inline taylor_op_mul(a::T, b::T) where {T <: Number} = a * b

@inline taylor_op_muladd(a::T, b::T, c::TTS{N, T}) where {N, T <: Number} =
    taylor_op_add(a * b, c)
@inline taylor_op_muladd(a::T, b::TTS{N, T}, c::T) where {N, T <: Number} =
    taylor_op_add(taylor_op_mul(a, b), c)
@inline taylor_op_muladd(a::TTS{N, T}, b::T, c::T) where {N, T <: Number} =
    taylor_op_add(taylor_op_mul(a, b), c)

@inline taylor_op_mulsub(a::T, b::T, c::TTS{N, T}) where {N, T <: Number} =
    taylor_op_sub(a * b, c)
@inline taylor_op_mulsub(a::T, b::TTS{N, T}, c::T) where {N, T <: Number} =
    taylor_op_sub(taylor_op_mul(a, b), c)
@inline taylor_op_mulsub(a::TTS{N, T}, b::T, c::T) where {N, T <: Number} =
    taylor_op_sub(taylor_op_mul(a, b), c)

@inline taylor_op_submul(a::T, b::T, c::TTS{N, T}) where {N, T <: Number} =
    taylor_op_sub(c, a * b)
@inline taylor_op_submul(a::T, b::TTS{N, T}, c::T) where {N, T <: Number} =
    taylor_op_sub(c, taylor_op_mul(a, b))
@inline taylor_op_submul(a::TTS{N, T}, b::T, c::T) where {N, T <: Number} =
    taylor_op_sub(c, taylor_op_mul(a, b))

const AnyScalarOrTTS{T} = Union{T, TTS{<:Any, T}}

@inline taylor_op_muladd(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_add(taylor_op_mul(a, b), c)
@inline taylor_op_mulsub(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_sub(taylor_op_mul(a, b), c)
@inline taylor_op_submul(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_sub(c, taylor_op_mul(a, b))

@generated function taylor_op_add3(
        a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T},
    ) where {N, T <: Number}
    exprs = Expr[:((a.val[$k] + b.val[$k]) + c.val[$k]) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end
@inline taylor_op_add3(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_add(taylor_op_add(a, b), c)

@generated function taylor_op_add4(
        a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T},
    ) where {N, T <: Number}
    exprs = Expr[:((a.val[$k] + b.val[$k]) + (c.val[$k] + d.val[$k])) for k in 1:N]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end
@inline taylor_op_add4(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T}, d::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_add(taylor_op_add(a, b), taylor_op_add(c, d))

@inline taylor_op_mul3(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_mul(taylor_op_mul(a, b), c)

@inline taylor_op_mul4(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T}, d::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_mul(taylor_op_mul(a, b), taylor_op_mul(c, d))

@generated function taylor_op_mulmuladd(
        a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T},
    ) where {N, T <: Number}
    return taylor_mulmul_body(N, :+)
end
@inline taylor_op_mulmuladd(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T}, d::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_add(taylor_op_mul(a, b), taylor_op_mul(c, d))

@generated function taylor_op_mulmulsub(
        a::TTS{N, T}, b::TTS{N, T}, c::TTS{N, T}, d::TTS{N, T},
    ) where {N, T <: Number}
    return taylor_mulmul_body(N, :-)
end
@inline taylor_op_mulmulsub(
    a::AnyScalarOrTTS{T}, b::AnyScalarOrTTS{T}, c::AnyScalarOrTTS{T}, d::AnyScalarOrTTS{T},
) where {T <: Number} = taylor_op_sub(taylor_op_mul(a, b), taylor_op_mul(c, d))

# ── Incremental partial-order Taylor operations (orders L..K on TTS{4, T}) ──────────

@inline pad_taylor4(x::TTS{4, T}) where {T} = x
@inline pad_taylor4(x::TTS{3, T}) where {T} =
    TTS{4, T}((x.val[1], x.val[2], x.val[3], zero(T)))
@inline pad_taylor4(x::TTS{2, T}) where {T} =
    TTS{4, T}((x.val[1], x.val[2], zero(T), zero(T)))
@inline pad_taylor4(x::TTS{1, T}) where {T} =
    TTS{4, T}((x.val[1], zero(T), zero(T), zero(T)))

@inline pad_taylor4(::Type{T}, x::TTS{4, T}) where {T} = x
@inline pad_taylor4(::Type{T}, x::TTS{3, T}) where {T} = pad_taylor4(x)
@inline pad_taylor4(::Type{T}, x::TTS{2, T}) where {T} = pad_taylor4(x)
@inline pad_taylor4(::Type{T}, x::TTS{1, T}) where {T} = pad_taylor4(x)
@inline pad_taylor4(::Type{T}, x::TTS{4, S}) where {T, S} =
    TTS{4, T}((T(x.val[1]), T(x.val[2]), T(x.val[3]), T(x.val[4])))
@inline pad_taylor4(::Type{T}, x::TTS{3, S}) where {T, S} =
    TTS{4, T}((T(x.val[1]), T(x.val[2]), T(x.val[3]), zero(T)))
@inline pad_taylor4(::Type{T}, x::TTS{2, S}) where {T, S} =
    TTS{4, T}((T(x.val[1]), T(x.val[2]), zero(T), zero(T)))
@inline pad_taylor4(::Type{T}, x::TTS{1, S}) where {T, S} =
    TTS{4, T}((T(x.val[1]), zero(T), zero(T), zero(T)))

@inline truncate_tts(::Val{1}, x::TTS{4, T}) where {T} = TTS{1, T}((x.val[1],))
@inline truncate_tts(::Val{2}, x::TTS{4, T}) where {T} = TTS{2, T}((x.val[1], x.val[2]))
@inline truncate_tts(::Val{3}, x::TTS{4, T}) where {T} =
    TTS{3, T}((x.val[1], x.val[2], x.val[3]))
@inline truncate_tts(::Val{4}, x::TTS{4, T}) where {T} = x

@generated function splice_taylor4(
        ::Val{K}, ::Val{L}, prev, res::TTS{M, T},
    ) where {K, L, T, M}
    targs = Vector{Any}(undef, 4)
    for k in 1:L
        targs[k] = :(prev.val[$k])
    end
    for k in (L + 1):(K + 1)
        targs[k] = :(res.val[$k])
    end
    for k in (K + 2):4
        targs[k] = :(zero(T))
    end
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, targs...)))
    end
end

# Branchless bitwise `!==` on `ComplexF64` coefficients: `ifelse` + `&` compiles to
# `cmov` without data-dependent branch mispredictions, exact for signed zeros
# (-0.0 !== +0.0) and unchanged NaN payloads (`NaN === NaN`).
@inline function shrink_match_order(
        old_val::TTS{4, T}, new_val::TTS{4, T}, m::Int, ::Val{1},
    )::Int where {T}
    m = ifelse((m >= 0) & (old_val.val[1] !== new_val.val[1]), -1, m)
    m = ifelse((m >= 1) & (old_val.val[2] !== new_val.val[2]), 0, m)
    return m
end

@inline function shrink_match_order(
        old_val::TTS{4, T}, new_val::TTS{4, T}, m::Int, ::Val{2},
    )::Int where {T}
    m = ifelse((m >= 0) & (old_val.val[1] !== new_val.val[1]), -1, m)
    m = ifelse((m >= 1) & (old_val.val[2] !== new_val.val[2]), 0, m)
    m = ifelse((m >= 2) & (old_val.val[3] !== new_val.val[3]), 1, m)
    return m
end

@inline function shrink_match_order(
        old_val::TTS{4, T}, new_val::TTS{4, T}, m::Int, ::Val{3},
    )::Int where {T}
    m = ifelse((m >= 0) & (old_val.val[1] !== new_val.val[1]), -1, m)
    m = ifelse((m >= 1) & (old_val.val[2] !== new_val.val[2]), 0, m)
    m = ifelse((m >= 2) & (old_val.val[3] !== new_val.val[3]), 1, m)
    m = ifelse((m >= 3) & (old_val.val[4] !== new_val.val[4]), 2, m)
    return m
end

@generated function taylor_step_op_identity(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(k -> :(a.val[$k]), K, L)
end

@generated function taylor_step_op_neg(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(k -> :(-(a.val[$k])), K, L)
end

@generated function taylor_step_op_add(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, b::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(k -> :(a.val[$k] + b.val[$k]), K, L)
end

@generated function taylor_step_op_sub(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, b::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(k -> :(a.val[$k] - b.val[$k]), K, L)
end

@generated function taylor_step_op_add3(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(k -> :((a.val[$k] + b.val[$k]) + c.val[$k]), K, L)
end

@generated function taylor_step_op_add4(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T}, d::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :((a.val[$k] + b.val[$k]) + (c.val[$k] + d.val[$k])), K, L,
    )
end

@generated function taylor_step_op_mul(
        ::Val{K}, ::Val{L}, prev, a::TTS{M, T}, b::TTS{4, T},
    ) where {K, L, T, M}
    return taylor_step_pointwise_body(k -> taylor_cauchy_term(k, :a, :b), K, L)
end

@generated function taylor_step_op_mul_trunc(
        ::Val{K}, ::Val{L}, prev, a::TTS{M, T}, b::TTS{M, T},
    ) where {K, L, T, M}
    return taylor_step_pointwise_body(k -> taylor_cauchy_term(k, :a, :b), K, L)
end

@inline function taylor_step_op_mul3(
        vK::Val{K}, vL::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T},
    ) where {K, L, T}
    vN = Val(K + 1)
    ab = taylor_op_mul(truncate_tts(vN, a), truncate_tts(vN, b))
    return taylor_step_op_mul(vK, vL, prev, ab, c)
end

@inline function taylor_step_op_mul4(
        vK::Val{K}, vL::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T}, d::TTS{4, T},
    ) where {K, L, T}
    vN = Val(K + 1)
    ab = taylor_op_mul(truncate_tts(vN, a), truncate_tts(vN, b))
    cd = taylor_op_mul(truncate_tts(vN, c), truncate_tts(vN, d))
    return taylor_step_op_mul_trunc(vK, vL, prev, ab, cd)
end

@generated function taylor_step_op_muladd(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :($(taylor_cauchy_term(k, :a, :b)) + c.val[$k]), K, L,
    )
end

@generated function taylor_step_op_mulsub(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :($(taylor_cauchy_term(k, :a, :b)) - c.val[$k]), K, L,
    )
end

@generated function taylor_step_op_submul(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :(c.val[$k] - $(taylor_cauchy_term(k, :a, :b))), K, L,
    )
end

@generated function taylor_step_op_mulmuladd(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T}, d::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :($(taylor_cauchy_term(k, :a, :b)) + $(taylor_cauchy_term(k, :c, :d))), K, L,
    )
end

@generated function taylor_step_op_mulmulsub(
        ::Val{K}, ::Val{L}, prev,
        a::TTS{4, T}, b::TTS{4, T}, c::TTS{4, T}, d::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_pointwise_body(
        k -> :($(taylor_cauchy_term(k, :a, :b)) - $(taylor_cauchy_term(k, :c, :d))), K, L,
    )
end

@generated function taylor_step_op_sqr(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_sqr_body(K, L)
end

@generated function taylor_step_op_cb(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_cb_body(K, L)
end

@generated function taylor_step_op_inv(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_inv_body(K, L)
end

@generated function taylor_step_op_sqrt(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    return taylor_step_sqrt_body(K, L)
end

@generated function taylor_step_op_pow_int_recurrence(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, r::I,
    ) where {K, L, T, I <: Integer}
    is_f64 = T === Float64 || T === ComplexF64
    return taylor_step_pow_body(K, L, :op_pow_int, is_f64)
end

@generated function taylor_step_op_pow_int_pos(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, r::I,
    ) where {K, L, T, I <: Integer}
    return taylor_step_pow_pos_body(K, L)
end

@inline function taylor_step_op_pow_int(
        vK::Val{K}, vL::Val{L}, prev, a::TTS{4, T}, r::I,
    ) where {K, L, T, I <: Integer}
    if iszero(r)
        w0 = isnan(a.val[1]) ? a.val[1] : one(T)
        res = TTS(
            ntuple(
                k -> k == 1 ? w0 : (isnan(w0) ? w0 : zero(T) * a.val[k]),
                Val(K + 1),
            ),
        )
        return splice_taylor4(vK, vL, prev, res)
    elseif r > 0
        r == 1 && return taylor_step_op_identity(vK, vL, prev, a)
        r == 2 && return taylor_step_op_sqr(vK, vL, prev, a)
        r == 3 && return taylor_step_op_cb(vK, vL, prev, a)
        return taylor_step_op_pow_int_pos(vK, vL, prev, a, r)
    end
    return taylor_step_op_pow_int_recurrence(vK, vL, prev, a, r)
end

@generated function taylor_step_op_pow_recurrence(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T}, r::R,
    ) where {K, L, T, R <: Number}
    is_f64 = T === Float64 || T === ComplexF64
    return taylor_step_pow_body(K, L, :op_pow, is_f64)
end

@inline taylor_step_op_pow(
    vK::Val{K}, vL::Val{L}, prev, a::TTS{4, T}, r::TTS{4, S},
) where {K, L, T, S} = taylor_step_op_pow_recurrence(vK, vL, prev, a, r.val[1])

@generated function taylor_step_op_exp(
        ::Val{K}, ::Val{L}, prev, a::TTS{4, T},
    ) where {K, L, T}
    is_f64 = T === Float64 || T === ComplexF64
    return taylor_step_exp_body(K, L, is_f64)
end

for opname in (:sin, :cos, :log, :sinh, :cosh, :tan, :tanh, :asin, :acos, :atan)
    step_fn = Symbol(:taylor_step_op_, opname)
    full_fn = Symbol(:taylor_op_, opname)
    @eval @inline function $step_fn(
            vK::Val{K}, vL::Val{L}, prev, a::TTS{4, T},
        ) where {K, L, T}
        return splice_taylor4(vK, vL, prev, $full_fn(truncate_tts(Val(K + 1), a)))
    end
end
