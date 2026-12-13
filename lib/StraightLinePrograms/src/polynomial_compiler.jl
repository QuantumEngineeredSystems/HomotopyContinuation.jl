struct MonomialKey
    data::Vector{Int32}
end

Base.isequal(a::MonomialKey, b::MonomialKey) = isequal(a.data, b.data)
Base.hash(key::MonomialKey, h::UInt) = hash(key.data, h)

# `MonomialKey.data` holds (variable_slot, exponent) pairs with nonzero
# exponents, ordered by descending slot; an empty key is the constant 1.
struct MonomialCache
    compiler::TapeCompiler
    power_slots::Dict{Tuple{Int32, Int}, Int32}
    monomial_slots::Dict{MonomialKey, Int32}
end

function MonomialCache(compiler::TapeCompiler)::MonomialCache
    return MonomialCache(
        compiler,
        Dict{Tuple{Int32, Int}, Int32}(),
        Dict{MonomialKey, Int32}(),
    )
end

function power_slot!(cache::MonomialCache, base_slot::Int32, exp::Int)::Int32
    exp == 1 && return base_slot
    key = (base_slot, exp)
    slot = get(cache.power_slots, key, SLOT_NONE)
    slot != SLOT_NONE && return slot
    slot = tape_pow!(cache.compiler, base_slot, exp)
    cache.power_slots[key] = slot
    return slot
end

function cached_monomial_slot!(cache::MonomialCache, key::MonomialKey)::Int32
    isempty(key.data) && return get_constant_slot!(cache.compiler, 1)
    slot = get(cache.monomial_slots, key, SLOT_NONE)
    slot != SLOT_NONE && return slot

    factors = Int32[]
    for i in 1:2:length(key.data)
        push!(factors, power_slot!(cache, key.data[i], Int(key.data[i + 1])))
    end
    slot = compile_prod_parts!(cache.compiler, factors)
    cache.monomial_slots[key] = slot
    return slot
end

# Coefficients that rewrite to a cheaper instruction never register a constant, so no
# dead tape slot is left.
function coeff_mul_slot!(c::TapeCompiler, coeff::ExactConstant, slot::Int32)::Int32
    isone(coeff) && return slot
    is_one_slot(c, slot) && return get_constant_slot!(c, coeff)
    is_minus_one(coeff) && return tape_neg!(c, slot)
    is_two(coeff) && return tape_add!(c, slot, slot)
    return tape_mul!(c, get_constant_slot!(c, coeff), slot)
end

function coeff_mul_slot!(c::TapeCompiler, coeff::Int, slot::Int32)::Int32
    coeff == 1 && return slot
    is_one_slot(c, slot) && return get_constant_slot!(c, coeff)
    coeff == -1 && return tape_neg!(c, slot)
    coeff == 2 && return tape_add!(c, slot, slot)
    return tape_mul!(c, get_constant_slot!(c, coeff), slot)
end

# The key format is shared with `MonomialCache`, so identical monomials collapse to
# one tape slot.
function support_monomial_key(
        compiler::TapeCompiler, support::Matrix{Int32},
        term::Int, derivative_variable::Int,
    )::MonomialKey
    data = Int32[]
    for variable in axes(support, 1)
        exponent = support[variable, term]
        variable == derivative_variable && (exponent -= one(Int32))
        iszero(exponent) && continue
        push!(data, compiler.var_slots[variable])
        push!(data, exponent)
    end
    return MonomialKey(data)
end

function support_term_parts!(
        cache::MonomialCache, parameter::Int, key::MonomialKey, multiplier::Int = 1,
    )::Tuple{Int32, Int32}
    monomial_slot = cached_monomial_slot!(cache, key)
    monomial_slot = coeff_mul_slot!(cache.compiler, multiplier, monomial_slot)
    return cache.compiler.param_slots[parameter], monomial_slot
end

function compile_support_equation!(
        cache::MonomialCache, support::Matrix{Int32}, parameter_offset::Int,
    )::Int32
    terms = Vector{Tuple{Int32, Int32}}(undef, size(support, 2))
    for term in axes(support, 2)
        key = support_monomial_key(cache.compiler, support, term, 0)
        terms[term] = support_term_parts!(cache, parameter_offset + term, key)
    end
    return compile_sum_products!(cache.compiler, terms)
end

function compile_support_derivative!(
        cache::MonomialCache, support::Matrix{Int32},
        parameter_offset::Int, variable::Int,
    )::Int32
    terms = Tuple{Int32, Int32}[]
    for term in axes(support, 2)
        exponent = support[variable, term]
        iszero(exponent) && continue
        key = support_monomial_key(cache.compiler, support, term, variable)
        push!(
            terms,
            support_term_parts!(cache, parameter_offset + term, key, Int(exponent)),
        )
    end
    isempty(terms) && return get_constant_slot!(cache.compiler, 0)
    return compile_sum_products!(cache.compiler, terms)
end

function support_parameter_count(support::Vector{Matrix{Int32}})::Int
    count = 0
    for A in support
        count += size(A, 2)
    end
    return count
end

function build_support_instruction_sequence(
        support::Vector{Matrix{Int32}}, include_jacobian::Bool,
    )::InstructionSequence
    nequations = length(support)
    nvariables = size(first(support), 1)
    nparams = support_parameter_count(support)
    compiler = TapeCompiler(nvariables, nparams)
    initialize_placeholder_slots!(compiler, nvariables, nparams)
    cache = MonomialCache(compiler)

    parameter_offsets = Vector{Int}(undef, nequations)
    offset = 0
    for equation in eachindex(support)
        parameter_offsets[equation] = offset
        offset += size(support[equation], 2)
    end

    result_slots = Int32[]
    sizehint!(result_slots, nequations * (include_jacobian ? nvariables + 1 : 1))
    for equation in eachindex(support)
        push!(
            result_slots,
            compile_support_equation!(
                cache, support[equation], parameter_offsets[equation],
            ),
        )
    end
    if include_jacobian
        for variable in 1:nvariables
            for equation in eachindex(support)
                push!(
                    result_slots,
                    compile_support_derivative!(
                        cache, support[equation], parameter_offsets[equation], variable,
                    ),
                )
            end
        end
    end

    return finalize_compiler(
        compiler, result_slots, nvariables, nparams, nequations,
        InstructionOrder.AS_COMPILED,
    )
end
