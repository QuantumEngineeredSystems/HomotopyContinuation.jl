# Base's `sort!` compiles its algorithm selection for every comparator, a first-use
# cost System construction would pay for each of its orderings.
const STABLE_SORT_RUN = 32

"""
    stable_sort!(values::Vector, lt) -> values

Sort `values` in place by the strict order `lt`, keeping equal elements in their order.
"""
function stable_sort!(values::Vector{T}, lt::F)::Vector{T} where {T, F}
    n = length(values)
    for lo in 1:STABLE_SORT_RUN:n
        insertion_sort!(values, lo, min(lo + STABLE_SORT_RUN - 1, n), lt)
    end
    n <= STABLE_SORT_RUN && return values
    src = values
    dst = similar(values)
    width = STABLE_SORT_RUN
    while width < n
        for lo in 1:(2 * width):n
            merge_runs!(dst, src, lo, min(lo + width - 1, n), min(lo + 2 * width - 1, n), lt)
        end
        src, dst = dst, src
        width *= 2
    end
    src === values || copyto!(values, src)
    return values
end

stable_sort_by!(values::Vector{T}, by::F) where {T, F} =
    stable_sort!(values, (a, b) -> isless(by(a), by(b)))

"""
    isgreater_than(a, b) -> Bool

The reverse of `isless`, for a descending [`stable_sort!`](@ref).
"""
isgreater_than(a, b)::Bool = isless(b, a)

"""
    stable_sortperm(keys::Vector, lt) -> Vector{Int}

The permutation that sorts `keys` by `lt`, as [`stable_sort!`](@ref) would.
"""
function stable_sortperm(keys::Vector{T}, lt::F)::Vector{Int} where {T, F}
    perm = collect(1:length(keys))
    stable_sort!(perm, (i, j) -> lt(keys[i], keys[j]))
    return perm
end

"""
    insertion_sort!(values::Vector, lo::Int, hi::Int, lt) -> nothing

Sort `values[lo:hi]` in place by the strict order `lt`, keeping equal elements in
their order. Fast for short or nearly sorted ranges.
"""
function insertion_sort!(values::Vector, lo::Int, hi::Int, lt::F)::Nothing where {F}
    for i in (lo + 1):hi
        value = values[i]
        j = i - 1
        while j >= lo && lt(value, values[j])
            values[j + 1] = values[j]
            j -= 1
        end
        values[j + 1] = value
    end
    return nothing
end

# Takes from the left run on ties, which keeps the sort stable.
function merge_runs!(
        dst::Vector{T}, src::Vector{T}, lo::Int, mid::Int, hi::Int, lt::F,
    )::Nothing where {T, F}
    i, j, k = lo, mid + 1, lo
    while i <= mid && j <= hi
        if lt(src[j], src[i])
            dst[k] = src[j]
            j += 1
        else
            dst[k] = src[i]
            i += 1
        end
        k += 1
    end
    while i <= mid
        dst[k] = src[i]
        i += 1
        k += 1
    end
    while j <= hi
        dst[k] = src[j]
        j += 1
        k += 1
    end
    return nothing
end
