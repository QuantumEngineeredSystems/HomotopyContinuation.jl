function support_parameter_count(support::Vector{Matrix{Int32}})::Int
    count = 0
    for A in support
        count += size(A, 2)
    end
    return count
end

function support_to_monomial_sums(support::Vector{Matrix{Int32}})::Vector{MonomialSum}
    isempty(support) && return MonomialSum[]
    nvars = size(first(support), 1)
    sums = Vector{MonomialSum}(undef, length(support))
    param_idx = 0
    for (eq_idx, A) in enumerate(support)
        nterms = size(A, 2)
        monomials = Vector{SparseMonomial}(undef, nterms)
        coeffs = fill(ONE_EXACT, nterms)
        for term in 1:nterms
            param_idx += 1
            mono = SparseMonomial()
            for v in 1:nvars
                e = A[v, term]
                iszero(e) || push!(mono, (v, e))
            end
            push!(mono, (nvars + param_idx, one(Int32)))
            monomials[term] = mono
        end
        sums[eq_idx] = MonomialSum(true, monomials, coeffs)
    end
    return sums
end

function build_support_instruction_sequence(
        support::Vector{Matrix{Int32}}, include_jacobian::Bool,
    )::InstructionSequence
    output_dim = length(support)
    nvars = isempty(support) ? 0 : size(first(support), 1)
    nparams = support_parameter_count(support)
    sums = support_to_monomial_sums(support)

    g = SGraph()
    all_exprs = Vector{Int32}(undef, output_dim)
    sizehint!(all_exprs, output_dim * (include_jacobian ? nvars + 1 : 1))
    for i in 1:output_dim
        all_exprs[i] = monomial_sum_sexpr(g, sums[i], nvars)
    end
    if include_jacobian
        derivatives = Vector{MonomialSum}[differentiate_monomials(s, nvars) for s in sums]
        for j in 1:nvars
            for i in 1:output_dim
                push!(all_exprs, monomial_sum_sexpr(g, derivatives[i][j], nvars))
            end
        end
    end

    replacements, reduced_exprs = cse(g, all_exprs)
    return compile_to_instructions(g, replacements, reduced_exprs, nvars, nparams, output_dim)
end
