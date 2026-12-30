# Compile-time expression builders for `@generated` full and incremental Taylor kernels.
# Kept outside `taylor.jl` so `StrictMode` proves every runtime kernel in `taylor.jl`
# allocation-free without exempting AST construction helpers.

function taylor_expr_sum(terms::Vector{Expr})::Expr
    acc = terms[1]
    for i in 2:length(terms)
        acc = Expr(:call, :+, acc, terms[i])
    end
    return acc
end

function taylor_cauchy_term(k::Int, asym::Symbol = :a, bsym::Symbol = :b)::Expr
    terms = Expr[:($asym.val[$j] * $bsym.val[$(k + 1 - j)]) for j in 1:k]
    return taylor_expr_sum(terms)
end

function taylor_sqr_order_stmts!(stmts::Vector{Expr}, k::Int)::Symbol
    csym = Symbol(:c, k)
    ord = k - 1
    if ord == 0
        push!(stmts, :($csym = op_sqr(a.val[1])))
    elseif isodd(ord)
        half = div(ord, 2)
        terms = Expr[:(a.val[$j] * a.val[$(ord + 2 - j)]) for j in 1:(half + 1)]
        ssym = Symbol(:s, k)
        push!(stmts, :($ssym = $(taylor_expr_sum(terms))))
        push!(stmts, :($csym = $ssym + $ssym))
    else
        half = div(ord, 2)
        mid = half + 1
        terms = Expr[:(a.val[$j] * a.val[$(ord + 2 - j)]) for j in 1:half]
        ssym = Symbol(:s, k)
        push!(stmts, :($ssym = $(taylor_expr_sum(terms))))
        push!(stmts, :($csym = ($ssym + $ssym) + op_sqr(a.val[$mid])))
    end
    return csym
end

function taylor_sqr_body(N::Int)::Expr
    stmts = Expr[]
    cvars = Symbol[taylor_sqr_order_stmts!(stmts, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

function taylor_step_tuple_args(
        K::Int, L::Int, computed::Vector{Any},
    )::Vector{Any}
    out = Vector{Any}(undef, 4)
    for k in 1:L
        out[k] = :(prev.val[$k])
    end
    for k in (L + 1):(K + 1)
        out[k] = computed[k - L]
    end
    for k in (K + 2):4
        out[k] = :(zero(T))
    end
    return out
end

function taylor_step_sqr_body(K::Int, L::Int)::Expr
    stmts = Expr[]
    computed = Any[taylor_sqr_order_stmts!(stmts, k) for k in (L + 1):(K + 1)]
    targs = taylor_step_tuple_args(K, L, computed)
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_cb_body(N::Int)::Expr
    if N == 1
        return quote
            Base.@_inline_meta
            TTS((op_cb(a.val[1]),))
        end
    end
    stmts = Expr[:(a0_2 = op_sqr(a.val[1])), :(c1 = a0_2 * a.val[1])]
    push!(stmts, :(c2 = (a0_2 + a0_2 + a0_2) * a.val[2]))
    if N >= 3
        push!(stmts, :(a1_2 = op_sqr(a.val[2])))
        push!(stmts, :(t3 = a0_2 * a.val[3] + a.val[1] * a1_2))
        push!(stmts, :(c3 = t3 + t3 + t3))
    end
    if N >= 4
        push!(stmts, :(p12 = a.val[2] * a.val[3]))
        push!(stmts, :(t4 = a0_2 * a.val[4] + a.val[1] * (p12 + p12)))
        push!(stmts, :(c4 = (t4 + t4 + t4) + a1_2 * a.val[2]))
    end
    cvars = Symbol[Symbol(:c, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, cvars...)))
    end
end

function taylor_step_cb_body(K::Int, L::Int)::Expr
    stmts = Expr[:(a0_2 = op_sqr(a.val[1]))]
    if K >= 2 && (L <= 2 || K >= 3)
        push!(stmts, :(a1_2 = op_sqr(a.val[2])))
    end
    computed = Any[]
    for k in (L + 1):(K + 1)
        if k == 1
            push!(stmts, :(c1 = a0_2 * a.val[1]))
            push!(computed, :c1)
        elseif k == 2
            push!(stmts, :(c2 = (a0_2 + a0_2 + a0_2) * a.val[2]))
            push!(computed, :c2)
        elseif k == 3
            push!(stmts, :(t3 = a0_2 * a.val[3] + a.val[1] * a1_2))
            push!(stmts, :(c3 = t3 + t3 + t3))
            push!(computed, :c3)
        else
            push!(stmts, :(p12 = a.val[2] * a.val[3]))
            push!(stmts, :(t4 = a0_2 * a.val[4] + a.val[1] * (p12 + p12)))
            push!(stmts, :(c4 = (t4 + t4 + t4) + a1_2 * a.val[2]))
            push!(computed, :c4)
        end
    end
    targs = taylor_step_tuple_args(K, L, computed)
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_pow_order_stmt(k::Int, is_f64::Bool)::Expr
    sum_terms = Expr[]
    for j in 1:(k - 1)
        rem = k - 1 - j
        prod_expr = :(a.val[$(j + 1)] * $(Symbol(:w, k - j)))
        coeff_expr = if rem == 0
            j == 1 ? :r : :($j * r)
        else
            j == 1 ? :(r - $rem) : :($j * r - $rem)
        end
        push!(sum_terms, :($coeff_expr * $prod_expr))
    end
    sum_expr = taylor_expr_sum(sum_terms)
    wsym = Symbol(:w, k)
    if k == 2
        return :($wsym = a0_inv * ($sum_expr))
    elseif is_f64
        inv_m = inv(Float64(k - 1))
        return :($wsym = (a0_inv * $inv_m) * ($sum_expr))
    else
        return :($wsym = (a0_inv / $(k - 1)) * ($sum_expr))
    end
end

function taylor_pow_pos_body(N::Int)::Expr
    if N == 1
        return quote
            Base.@_inline_meta
            TTS((op_pow_int(a.val[1], r),))
        end
    end
    stmts = Expr[:(a0 = a.val[1])]
    if N == 2
        push!(stmts, :(pm1 = op_pow_int(a0, r - 1)))
        push!(stmts, :(w1 = pm1 * a0))
        push!(stmts, :(w2 = (pow_binomial_c1(T, r) * pm1) * a.val[2]))
    elseif N == 3
        push!(stmts, :(pm2 = op_pow_int(a0, r - 2)))
        push!(stmts, :(pm1 = pm2 * a0))
        push!(stmts, :(w1 = pm1 * a0))
        push!(stmts, :((c1, c2) = pow_binomial_c12(T, r)))
        push!(stmts, :(p1 = c1 * pm1))
        push!(stmts, :(a1 = a.val[2]))
        push!(stmts, :(w2 = p1 * a1))
        push!(stmts, :(w3 = p1 * a.val[3] + (c2 * pm2) * op_sqr(a1)))
    elseif N == 4
        push!(stmts, :(pm3 = op_pow_int(a0, r - 3)))
        push!(stmts, :(pm2 = pm3 * a0))
        push!(stmts, :(pm1 = pm2 * a0))
        push!(stmts, :(w1 = pm1 * a0))
        push!(stmts, :((c1, c2, c3) = pow_binomial_c123(T, r)))
        push!(stmts, :(p1 = c1 * pm1))
        push!(stmts, :(p2 = c2 * pm2))
        push!(stmts, :(a1 = a.val[2]))
        push!(stmts, :(a2 = a.val[3]))
        push!(stmts, :(a1_2 = op_sqr(a1)))
        push!(stmts, :(w2 = p1 * a1))
        push!(stmts, :(w3 = p1 * a2 + p2 * a1_2))
        push!(stmts, :(w4 = p1 * a.val[4] + (p2 + p2) * (a1 * a2) + (c3 * pm3) * (a1_2 * a1)))
    else
        return quote
            Base.@_inline_meta
            taylor_pow_by_squaring(a, r)
        end
    end
    wvars = Symbol[Symbol(:w, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, wvars...)))
    end
end

function taylor_step_pow_pos_body(K::Int, L::Int)::Expr
    stmts = Expr[]
    if L <= K
        push!(stmts, :(a0 = a.val[1]))
        if K == 0
            push!(stmts, :(w1 = op_pow_int(a0, r)))
        elseif K == 1
            push!(stmts, :(pm1 = op_pow_int(a0, r - 1)))
            if L == 0
                push!(stmts, :(w1 = pm1 * a0))
            end
            push!(stmts, :(w2 = (pow_binomial_c1(T, r) * pm1) * a.val[2]))
        elseif K == 2
            push!(stmts, :(pm2 = op_pow_int(a0, r - 2)))
            push!(stmts, :(pm1 = pm2 * a0))
            push!(stmts, :((c1, c2) = pow_binomial_c12(T, r)))
            push!(stmts, :(p1 = c1 * pm1))
            if L == 0
                push!(stmts, :(w1 = pm1 * a0))
            end
            if L <= 1
                push!(stmts, :(w2 = p1 * a.val[2]))
            end
            push!(stmts, :(w3 = p1 * a.val[3] + (c2 * pm2) * op_sqr(a.val[2])))
        else
            push!(stmts, :(pm3 = op_pow_int(a0, r - 3)))
            push!(stmts, :(pm2 = pm3 * a0))
            push!(stmts, :(pm1 = pm2 * a0))
            push!(stmts, :((c1, c2, c3) = pow_binomial_c123(T, r)))
            push!(stmts, :(p1 = c1 * pm1))
            push!(stmts, :(p2 = c2 * pm2))
            push!(stmts, :(a1 = a.val[2]))
            push!(stmts, :(a2 = a.val[3]))
            push!(stmts, :(a1_2 = op_sqr(a1)))
            if L == 0
                push!(stmts, :(w1 = pm1 * a0))
            end
            if L <= 1
                push!(stmts, :(w2 = p1 * a1))
            end
            if L <= 2
                push!(stmts, :(w3 = p1 * a2 + p2 * a1_2))
            end
            push!(stmts, :(w4 = p1 * a.val[4] + (p2 + p2) * (a1 * a2) + (c3 * pm3) * (a1_2 * a1)))
        end
    end
    computed = Any[Symbol(:w, k) for k in (L + 1):(K + 1)]
    targs = taylor_step_tuple_args(K, L, computed)
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_pow_typed_body(N::Int, w0_call::Symbol, is_f64::Bool)::Expr
    stmts = Expr[:(w1 = $w0_call(a.val[1], r))]
    if N >= 2
        push!(stmts, :(a0_inv = op_inv(a.val[1])))
    end
    for k in 2:N
        push!(stmts, taylor_pow_order_stmt(k, is_f64))
    end
    wvars = Symbol[Symbol(:w, k) for k in 1:N]
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, wvars...)))
    end
end

function taylor_step_pow_body(K::Int, L::Int, w0_call::Symbol, is_f64::Bool)::Expr
    stmts = Expr[]
    if L == 0
        push!(stmts, :(w1 = $w0_call(a.val[1], r)))
    else
        for k in 1:L
            push!(stmts, :($(Symbol(:w, k)) = prev.val[$k]))
        end
    end
    start_k = max(2, L + 1)
    if start_k <= K + 1
        push!(stmts, :(a0_inv = op_inv(a.val[1])))
        for k in start_k:(K + 1)
            push!(stmts, taylor_pow_order_stmt(k, is_f64))
        end
    end
    targs = Vector{Any}(undef, 4)
    for k in 1:(K + 1)
        targs[k] = Symbol(:w, k)
    end
    for k in (K + 2):4
        targs[k] = :(zero(T))
    end
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_step_inv_body(K::Int, L::Int)::Expr
    stmts = Expr[]
    if L == 0
        push!(stmts, :(c1 = op_inv(a.val[1])))
    else
        for k in 1:L
            push!(stmts, :($(Symbol(:c, k)) = prev.val[$k]))
        end
    end
    for k in max(2, L + 1):(K + 1)
        terms = Expr[:($(Symbol(:c, j)) * a.val[$(k + 1 - j)]) for j in 1:(k - 1)]
        push!(stmts, :($(Symbol(:c, k)) = -($(taylor_expr_sum(terms)) * c1)))
    end
    targs = Vector{Any}(undef, 4)
    for k in 1:(K + 1)
        targs[k] = Symbol(:c, k)
    end
    for k in (K + 2):4
        targs[k] = :(zero(T))
    end
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_step_sqrt_body(K::Int, L::Int)::Expr
    stmts = Expr[]
    if L == 0
        push!(stmts, :(c1 = sqrt(a.val[1])))
    else
        for k in 1:L
            push!(stmts, :($(Symbol(:c, k)) = prev.val[$k]))
        end
    end
    if max(2, L + 1) <= K + 1
        push!(stmts, :(i2c1 = op_inv(c1 + c1)))
    end
    if L <= 1 && K >= 1
        push!(stmts, :(c2 = a.val[2] * i2c1))
    end
    for k in max(3, L + 1):(K + 1)
        terms = Expr[:($(Symbol(:c, j)) * $(Symbol(:c, k + 1 - j))) for j in 2:(k - 1)]
        push!(stmts, :($(Symbol(:c, k)) = (a.val[$k] - $(taylor_expr_sum(terms))) * i2c1))
    end
    targs = Vector{Any}(undef, 4)
    for k in 1:(K + 1)
        targs[k] = Symbol(:c, k)
    end
    for k in (K + 2):4
        targs[k] = :(zero(T))
    end
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_step_exp_body(K::Int, L::Int, is_f64::Bool)::Expr
    stmts = Expr[]
    if L == 0
        push!(stmts, :(e1 = exp(a.val[1])))
    else
        for k in 1:L
            push!(stmts, :($(Symbol(:e, k)) = prev.val[$k]))
        end
    end
    for k in max(2, L + 1):(K + 1)
        terms = Expr[:($j * a.val[$(j + 1)] * $(Symbol(:e, k - j))) for j in 1:(k - 1)]
        s = taylor_expr_sum(terms)
        esym = Symbol(:e, k)
        if k == 2
            push!(stmts, :($esym = $s))
        elseif is_f64
            push!(stmts, :($esym = ($s) * $(inv(Float64(k - 1)))))
        else
            push!(stmts, :($esym = ($s) / $(k - 1)))
        end
    end
    targs = Vector{Any}(undef, 4)
    for k in 1:(K + 1)
        targs[k] = Symbol(:e, k)
    end
    for k in (K + 2):4
        targs[k] = :(zero(T))
    end
    return quote
        Base.@_inline_meta
        $(stmts...)
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_step_pointwise_body(f, K::Int, L::Int)::Expr
    computed = Any[f(k) for k in (L + 1):(K + 1)]
    targs = taylor_step_tuple_args(K, L, computed)
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, targs...)))
    end
end

function taylor_mulmul_body(N::Int, op::Symbol)::Expr
    exprs = Expr[
        Expr(:call, op, taylor_cauchy_term(k, :a, :b), taylor_cauchy_term(k, :c, :d))
            for k in 1:N
    ]
    return quote
        Base.@_inline_meta
        TTS($(Expr(:tuple, exprs...)))
    end
end
