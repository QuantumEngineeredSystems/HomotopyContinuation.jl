"""
    ResultIterator

Lazily track the paths of a run, yielding one [`PathResult`](@ref) per selected
start solution. `HC.init` builds one that selects every start solution;
[`restrict`](@ref) and [`select_paths`](@ref) narrow the selection, and
`HC.solve!` tracks every selected path at once.
"""
struct ResultIterator{C}
    cache::C
    mask::BitVector

    function ResultIterator{C}(cache::C, mask::BitVector) where {C}
        n = length(cache.plan.starts)
        length(mask) == n || throw(
            ArgumentError("The mask has length $(length(mask)), expected $n."),
        )
        return new{C}(cache, mask)
    end
end

ResultIterator(cache::C, mask::BitVector) where {C} = ResultIterator{C}(cache, mask)
ResultIterator(cache::C) where {C} =
    ResultIterator{C}(cache, trues(length(cache.plan.starts)))

# The algorithms whose run is a set of independent paths, which a `ResultIterator`
# hands out one at a time.
const PathsAlgorithm = Union{TotalDegree, Polyhedral, Continuation}

@noinline function unsupported_paths_algorithm(verb::String, alg::AbstractAlgorithm)
    Base.@nospecialize alg
    throw(
        ArgumentError(
            "`$verb` takes a `TotalDegree`, `Polyhedral` or `Continuation`, got " *
                "`$(nameof(typeof(alg)))`; use `solve` for every other algorithm.",
        ),
    )
end
