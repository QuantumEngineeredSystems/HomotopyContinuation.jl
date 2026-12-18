# Port of SymEngine's two-phase CSE (opt_cse, tree_cse):
# https://github.com/symengine/symengine/blob/master/symengine/cse.cpp

struct FuncArgTracker
    value_numbers::Dict{Int32, Int32}
    value_number_to_value::Vector{Int32}
    arg_to_funcset::Vector{Vector{Int32}}
    func_to_argset::Vector{Vector{Int32}}
end

function FuncArgTracker(
        funcs::Vector{Pair{Int32, Vector{Int32}}},
    )::FuncArgTracker
    value_numbers = Dict{Int32, Int32}()
    value_number_to_value = Int32[]
    arg_to_funcset = Vector{Int32}[]
    nfuncs = length(funcs)
    func_to_argset = Vector{Vector{Int32}}(undef, nfuncs)

    for (func_i, (_, func_args)) in enumerate(funcs)
        fi = Int32(func_i)
        func_argset = Vector{Int32}(undef, length(func_args))
        @inbounds for (k, func_arg) in enumerate(func_args)
            arg_number = get_or_add_value_number!(
                value_numbers, value_number_to_value, arg_to_funcset, func_arg,
            )
            func_argset[k] = arg_number
            fs = arg_to_funcset[arg_number]
            if isempty(fs) || fs[end] != fi
                push!(fs, fi)
            end
        end
        stable_sort!(func_argset, isless)
        unique_sorted!(func_argset)
        @inbounds func_to_argset[func_i] = func_argset
    end

    return FuncArgTracker(value_numbers, value_number_to_value, arg_to_funcset, func_to_argset)
end

function unique_sorted!(v::Vector{Int32})::Vector{Int32}
    n = length(v)
    n <= 1 && return v
    w = 1
    @inbounds for i in 2:n
        if v[i] != v[w]
            w += 1
            v[w] = v[i]
        end
    end
    resize!(v, w)
    return v
end

function get_or_add_value_number!(
        value_numbers::Dict{Int32, Int32},
        value_number_to_value::Vector{Int32},
        arg_to_funcset::Vector{Vector{Int32}},
        value::Int32,
    )::Int32
    existing = get(value_numbers, value, Int32(0))
    if existing != Int32(0)
        return existing
    end
    push!(value_number_to_value, value)
    push!(arg_to_funcset, Int32[])
    vn = Int32(length(value_number_to_value))
    value_numbers[value] = vn
    return vn
end

pair_arg_count(p::Pair{Int32, Vector{Int32}})::Int = length(p.second)

@inline function candidate_lt(a::Int32, b::Int32, candidate_counts::Vector{Int32})::Bool
    count_a = @inbounds candidate_counts[a]
    count_b = @inbounds candidate_counts[b]
    return count_a < count_b || (count_a == count_b && a < b)
end

# `argset` is maintained in ascending value-number order, matching SymEngine's `std::set`.
function get_args_in_value_order(
        tracker::FuncArgTracker,
        argset::Vector{Int32},
    )::Vector{Int32}
    vals = tracker.value_number_to_value
    out = Vector{Int32}(undef, length(argset))
    @inbounds for i in eachindex(argset)
        out[i] = vals[argset[i]]
    end
    return out
end

function add_to_sorted_vec!(vec::Vector{Int32}, number::Int32)::Nothing
    idx = searchsortedfirst(vec, number, Base.Order.Forward)
    if idx > length(vec) || @inbounds(vec[idx]) != number
        insert!(vec, idx, number)
    end
    return nothing
end

function remove_from_sorted_vec!(vec::Vector{Int32}, number::Int32)::Nothing
    idx = searchsortedfirst(vec, number, Base.Order.Forward)
    if idx <= length(vec) && @inbounds(vec[idx]) == number
        deleteat!(vec, idx)
    end
    return nothing
end

function intersect_sorted!(out::Vector{Int32}, a::Vector{Int32}, b::Vector{Int32})::Vector{Int32}
    empty!(out)
    i = 1
    j = 1
    na = length(a)
    nb = length(b)
    @inbounds while i <= na && j <= nb
        ai = a[i]
        bj = b[j]
        if ai == bj
            push!(out, ai)
            i += 1
            j += 1
        elseif ai < bj
            i += 1
        else
            j += 1
        end
    end
    return out
end

function setdiff_sorted_insert!(
        out::Vector{Int32},
        a::Vector{Int32},
        rem::Vector{Int32},
        new_val::Int32,
    )::Vector{Int32}
    empty!(out)
    i = 1
    j = 1
    na = length(a)
    nr = length(rem)
    inserted = false
    @inbounds while i <= na
        ai = a[i]
        while j <= nr && rem[j] < ai
            j += 1
        end
        if j <= nr && rem[j] == ai
            i += 1
            j += 1
            continue
        end
        if !inserted && new_val <= ai
            push!(out, new_val)
            inserted = true
            if new_val == ai
                i += 1
                continue
            end
        end
        push!(out, ai)
        i += 1
    end
    if !inserted
        push!(out, new_val)
    end
    return out
end

function is_subset_sorted(sub::Vector{Int32}, sup::Vector{Int32})::Bool
    ns = length(sub)
    np = length(sup)
    ns > np && return false
    i = 1
    j = 1
    @inbounds while i <= ns && j <= np
        si = sub[i]
        pj = sup[j]
        if si == pj
            i += 1
            j += 1
        elseif si > pj
            j += 1
        else
            return false
        end
    end
    return i > ns
end

function stop_arg_tracking!(tracker::FuncArgTracker, func_i::Int32)::Nothing
    @inbounds for arg in tracker.func_to_argset[func_i]
        remove_from_sorted_vec!(tracker.arg_to_funcset[arg], func_i)
    end
    return nothing
end

function replace_common_args!(
        tracker::FuncArgTracker,
        func_i::Int32,
        com_args::Vector{Int32},
        com_func_number::Int32,
        diff_buf::Vector{Int32},
    )::Nothing
    @inbounds begin
        old_args = tracker.func_to_argset[func_i]
        setdiff_sorted_insert!(diff_buf, old_args, com_args, com_func_number)
        for arg in com_args
            arg == com_func_number && continue
            remove_from_sorted_vec!(tracker.arg_to_funcset[arg], func_i)
        end
        add_to_sorted_vec!(tracker.arg_to_funcset[com_func_number], func_i)
        resize!(old_args, length(diff_buf))
        copyto!(old_args, diff_buf)
    end
    return nothing
end

function match_common_args!(
        g::SGraph,
        func_class::SFuncKind.T,
        funcs_::Vector{Int32},
        opt_subs::Dict{Int32, Int32},
    )::Nothing
    isempty(funcs_) && return nothing

    # SymEngine's order: `__cmp__` order, then sorted by argument count.
    sort_by_hash!(g, funcs_)
    funcs = Pair{Int32, Vector{Int32}}[e => get_args(g, e) for e in funcs_]
    stable_sort_by!(funcs, pair_arg_count)

    tracker = FuncArgTracker(funcs)
    nfuncs = length(funcs)
    changed = falses(nfuncs)
    counts = zeros(Int32, nfuncs)
    touched = Int32[]
    candidates = Int32[]
    com_args = Int32[]
    diff_buf = Int32[]

    for i_raw in 1:nfuncs
        i = Int32(i_raw)

        empty!(touched)
        empty!(candidates)
        @inbounds for arg in tracker.func_to_argset[i]
            for func_j in tracker.arg_to_funcset[arg]
                func_j > i || continue
                c = counts[func_j]
                if c == Int32(0)
                    push!(touched, func_j)
                end
                counts[func_j] = c + Int32(1)
            end
        end
        @inbounds for func_j in touched
            if counts[func_j] >= Int32(2)
                push!(candidates, func_j)
            end
        end

        # Smaller matches are combined first, as in SymEngine.
        if length(candidates) > 1
            stable_sort!(candidates, (a, b) -> candidate_lt(a, b, counts))
        end

        ci = 1
        while ci <= length(candidates)
            j = @inbounds candidates[ci]
            ci += 1

            intersect_sorted!(com_args, tracker.func_to_argset[i], tracker.func_to_argset[j])
            length(com_args) >= 2 || continue

            local com_func_number::Int32

            if length(com_args) < length(tracker.func_to_argset[i])
                # Unevaluated to allow recursive matches.
                com_func = sfuncsym!(g, func_class, get_args_in_value_order(tracker, com_args))
                com_func_number = get_or_add_value_number!(
                    tracker.value_numbers, tracker.value_number_to_value,
                    tracker.arg_to_funcset, com_func,
                )
                replace_common_args!(tracker, i, com_args, com_func_number, diff_buf)
                @inbounds changed[i] = true
            else
                # Evaluated, since tree_cse only marks repeated expressions and an
                # unevaluated one does not compare equal to its evaluated equivalent.
                com_func_number = get_or_add_value_number!(
                    tracker.value_numbers, tracker.value_number_to_value,
                    tracker.arg_to_funcset, funcs[i].first,
                )
            end

            replace_common_args!(tracker, j, com_args, com_func_number, diff_buf)
            @inbounds changed[j] = true

            @inbounds for ck in ci:length(candidates)
                k = candidates[ck]
                is_subset_sorted(com_args, tracker.func_to_argset[k]) || continue
                replace_common_args!(tracker, k, com_args, com_func_number, diff_buf)
                changed[k] = true
            end
        end

        @inbounds for func_j in touched
            counts[func_j] = Int32(0)
        end

        if @inbounds changed[i]
            opt_subs[funcs[i].first] = sfuncsym!(
                g, func_class,
                get_args_in_value_order(tracker, tracker.func_to_argset[i]),
            )
        end
        stop_arg_tracking!(tracker, i)
    end

    return nothing
end

function opts_cse_visit!(
        g::SGraph,
        expr::Int32,
        adds::Set{Int32},
        muls::Set{Int32},
        opt_subs::Dict{Int32, Int32},
        seen::Set{Int32},
    )::Nothing
    expr in seen && return nothing
    push!(seen, expr)
    k = node_kind(g, expr)
    if k == SKind.S_ADD
        for idx in 1:node_nargs(g, expr)
            opts_cse_visit!(g, node_arg(g, expr, idx), adds, muls, opt_subs, seen)
        end
        push!(adds, expr)
    elseif k == SKind.S_MUL
        args = get_args(g, expr)
        for a in args
            opts_cse_visit!(g, a, adds, muls, opt_subs, seen)
        end
        if !isempty(args) && is_kind(g, args[1], SKind.S_CONST) &&
                is_real_negative(node_exact(g, args[1]))
            pos_coeff = -node_exact(g, args[1])
            if length(args) == 2 && isone(pos_coeff)
                neg_expr = args[2]
            else
                if isone(pos_coeff)
                    pos_args = args[2:end]
                else
                    pos_args = copy(args)
                    pos_args[1] = sconst!(g, pos_coeff)
                end
                neg_expr = length(pos_args) == 1 ? pos_args[1] : smul!(g, pos_args)
            end
            if !is_atom(g, neg_expr)
                opt_subs[expr] = sfuncsym!(
                    g, SFuncKind.SFUNC_MUL,
                    Int32[sconst!(g, -1), neg_expr],
                )
                push!(seen, neg_expr)
                is_kind(g, neg_expr, SKind.S_MUL) && push!(muls, neg_expr)
            else
                push!(muls, expr)
            end
        else
            push!(muls, expr)
        end
    elseif k == SKind.S_POW
        opts_cse_visit!(g, node_arg(g, expr, 1), adds, muls, opt_subs, seen)
    elseif k == SKind.S_RPOW || k == SKind.S_NEG || k == SKind.S_UNARY
        # `S_NEG` stands for SymEngine's `Mul(-1, x)`.
        opts_cse_visit!(g, node_arg(g, expr, 1), adds, muls, opt_subs, seen)
    elseif k == SKind.S_FUNCSYM
        for idx in 1:node_nargs(g, expr)
            opts_cse_visit!(g, node_arg(g, expr, idx), adds, muls, opt_subs, seen)
        end
    end
    return nothing
end

function opt_cse(g::SGraph, exprs::Vector{Int32})::Dict{Int32, Int32}
    opt_subs = Dict{Int32, Int32}()
    adds = Set{Int32}()
    muls = Set{Int32}()
    seen = Set{Int32}()

    for e in exprs
        opts_cse_visit!(g, e, adds, muls, opt_subs, seen)
    end

    match_common_args!(g, SFuncKind.SFUNC_ADD, sort_by_hash!(g, collect(Int32, adds)), opt_subs)
    match_common_pairs!(g, sort!(collect(Int32, muls)), opt_subs)

    return opt_subs
end

ordered_pair(a::Int32, b::Int32)::Tuple{Int32, Int32} = a < b ? (a, b) : (b, a)

# Products share factors by repeatedly extracting the pair of factors that occurs in
# the most products (Re-Pair). Extracting by frequency shares the cross-equation
# monomials of a dense support and the parameter-times-partial products of a sparse
# one, where a first-match extraction locks a product into a pair no other product
# uses. A pair is extracted only where some product has three or more factors, since
# the last product of a sum term is fused into its multiply-add for free.
function match_common_pairs!(
        g::SGraph, funcs::Vector{Int32}, opt_subs::Dict{Int32, Int32},
    )::Nothing
    products = Vector{Int32}[]
    nodes = Int32[]
    for e in funcs
        args = sort!(get_args(g, e))
        allunique(args) || continue
        push!(products, args)
        push!(nodes, e)
    end
    products_of = Dict{Int32, Set{Int32}}()
    counts = Dict{Tuple{Int32, Int32}, Int32}()
    two_factor = Dict{Tuple{Int32, Int32}, Int32}()
    for (p, args) in enumerate(products)
        for x in args
            push!(get!(Set{Int32}, products_of, x), Int32(p))
        end
        for i in eachindex(args), j in (i + 1):lastindex(args)
            key = (args[i], args[j])
            counts[key] = get(counts, key, Int32(0)) + Int32(1)
        end
        length(args) == 2 && (two_factor[(args[1], args[2])] = nodes[p])
    end
    isempty(counts) && return nothing

    # Buckets by count, popped from the end, with stale entries skipped on pop.
    buckets = [Tuple{Int32, Int32}[] for _ in 1:maximum(values(counts))]
    for key in sort!(collect(keys(counts)); rev = true)
        push!(buckets[counts[key]], key)
    end
    changed = falses(length(products))
    c = length(buckets)
    while c >= 2
        if isempty(buckets[c])
            c -= 1
            continue
        end
        key = pop!(buckets[c])
        counts[key] == c || continue
        u, v = key
        with_u = products_of[u]
        with_v = products_of[v]
        fewer, more = length(with_u) <= length(with_v) ? (with_u, with_v) : (with_v, with_u)
        both = sort!(Int32[p for p in fewer if p in more])
        any(p -> length(products[p]) >= 3, both) || continue
        w = get(two_factor, key, Int32(0))
        w == 0 && (w = sfuncsym!(g, SFuncKind.SFUNC_MUL, Int32[u, v]))
        remaining = Int32(0)
        for p in both
            args = products[p]
            if length(args) == 2
                remaining += Int32(1)
                continue
            end
            for z in args
                (z == u || z == v) && continue
                for y in (u, v)
                    k = ordered_pair(y, z)
                    counts[k] -= Int32(1)
                    counts[k] > 0 && push!(buckets[counts[k]], k)
                end
                k = ordered_pair(w, z)
                n = get(counts, k, Int32(0)) + Int32(1)
                counts[k] = n
                push!(buckets[n], k)
            end
            filter!(z -> z != u && z != v, args)
            push!(args, w)
            sort!(args)
            delete!(with_u, p)
            delete!(with_v, p)
            push!(get!(Set{Int32}, products_of, w), p)
            changed[p] = true
            length(args) == 2 && get!(two_factor, (args[1], args[2]), nodes[p])
        end
        counts[key] = remaining
    end
    for p in eachindex(products)
        changed[p] && (opt_subs[nodes[p]] = sfuncsym!(g, SFuncKind.SFUNC_MUL, products[p]))
    end
    return nothing
end

function find_repeated!(
        g::SGraph,
        expr::Int32,
        seen::BitVector,
        to_eliminate::BitVector,
        opt_subs::Vector{Int32},
    )::Nothing
    is_kind(g, expr, SKind.S_CONST) && return nothing
    is_kind(g, expr, SKind.S_TMP) && return nothing

    if @inbounds seen[expr]
        @inbounds to_eliminate[expr] = true
        return nothing
    end

    @inbounds seen[expr] = true

    sub = @inbounds opt_subs[expr]
    actual = sub == Int32(0) ? expr : sub

    for arg in view_args(g, actual)
        find_repeated!(g, arg, seen, to_eliminate, opt_subs)
    end

    return nothing
end

function rebuild_expression(
        g::SGraph,
        orig_expr::Int32,
        to_eliminate::BitVector,
        opt_subs::Vector{Int32},
        subs::Vector{Int32},
        replacements::Vector{Pair{Int32, Int32}},
        next_id::Base.RefValue{Int},
    )::Int32
    is_atom(g, orig_expr) && return orig_expr

    sub = @inbounds subs[orig_expr]
    sub != Int32(0) && return sub

    opt_sub = @inbounds opt_subs[orig_expr]
    expr = opt_sub == Int32(0) ? orig_expr : opt_sub

    new_expr = rebuild_children(g, expr, to_eliminate, opt_subs, subs, replacements, next_id)

    if @inbounds to_eliminate[orig_expr]
        next_id[] += 1
        tmp = stmp!(g, next_id[])
        @inbounds subs[orig_expr] = tmp
        push!(replacements, tmp => new_expr)
        return tmp
    end

    return new_expr
end

function rebuild_children(
        g::SGraph,
        expr::Int32,
        to_eliminate::BitVector,
        opt_subs::Vector{Int32},
        subs::Vector{Int32},
        replacements::Vector{Pair{Int32, Int32}},
        next_id::Base.RefValue{Int},
    )::Int32
    is_atom(g, expr) && return expr
    node = @inbounds g.nodes[expr]
    first_arg = Int(node.first)
    nargs = Int(node.nargs)
    new_args = Vector{Int32}(undef, nargs)
    for i in 1:nargs
        old_a = @inbounds g.args[first_arg + i - 1]
        @inbounds new_args[i] = rebuild_expression(
            g, old_a, to_eliminate, opt_subs, subs, replacements, next_id,
        )
    end
    return rebuild_expr(g, expr, new_args)
end

function tree_cse(
        g::SGraph,
        exprs::Vector{Int32},
        opt_subs_dict::Dict{Int32, Int32},
    )::Tuple{Vector{Pair{Int32, Int32}}, Vector{Int32}}
    n_nodes = length(g.nodes)
    opt_subs = zeros(Int32, n_nodes)
    for (k, v) in opt_subs_dict
        @inbounds opt_subs[k] = v
    end
    to_eliminate = falses(n_nodes)
    seen = falses(n_nodes)

    for e in exprs
        find_repeated!(g, e, seen, to_eliminate, opt_subs)
    end

    subs = zeros(Int32, n_nodes)
    replacements = Pair{Int32, Int32}[]

    next_id = Ref(0)
    reduced_exprs = Vector{Int32}(undef, length(exprs))
    for (i, e) in enumerate(exprs)
        @inbounds reduced_exprs[i] =
            rebuild_expression(g, e, to_eliminate, opt_subs, subs, replacements, next_id)
    end

    return replacements, reduced_exprs
end

function cse(
        g::SGraph, exprs::Vector{Int32},
    )::Tuple{Vector{Pair{Int32, Int32}}, Vector{Int32}}
    opt_subs = opt_cse(g, exprs)

    return tree_cse(g, exprs, opt_subs)
end
