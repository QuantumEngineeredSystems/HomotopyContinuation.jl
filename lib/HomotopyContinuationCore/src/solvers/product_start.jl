"""
    CartesianProductStarts(block_vars, block_roots)
    CartesianProductStarts(block_roots)

Lazy `AbstractVector{Vector{ComplexF64}}` representing the Cartesian product of
disjoint variable-block start solutions without materializing `prod(size(R, 2))`
vectors in memory.

Each `block_roots[b]` is a `length(block_vars[b]) × d_b` matrix whose columns are the
`d_b` start solutions of block `b`. Entries are generated on the fly in mixed-radix
order; use [`fill_start!`](@ref) to populate a preallocated buffer without allocating.
"""
struct CartesianProductStarts <: AbstractVector{Vector{ComplexF64}}
    block_vars::Vector{Vector{Int}}
    block_roots::Vector{Matrix{ComplexF64}}
    nvars::Int
    npaths::Int
end

function CartesianProductStarts(
        block_vars::Vector{Vector{Int}},
        block_roots::Vector{Matrix{ComplexF64}},
    )::CartesianProductStarts
    nb = length(block_vars)
    nb == length(block_roots) || throw(
        ArgumentError(
            "block_vars and block_roots must have the same length, got $nb and $(length(block_roots)).",
        ),
    )
    nvars = 0
    for b in 1:nb
        size(block_roots[b], 1) == length(block_vars[b]) || throw(
            ArgumentError(
                "block $b has $(length(block_vars[b])) variable(s) but $(size(block_roots[b], 1)) root rows.",
            ),
        )
        nvars += length(block_vars[b])
    end
    seen = falses(nvars)
    for b in 1:nb
        for v in block_vars[b]
            1 <= v <= nvars || throw(
                ArgumentError("block $b variable index $v is out of bounds 1:$nvars."),
            )
            seen[v] && throw(
                ArgumentError("variable index $v appears in more than one block."),
            )
            seen[v] = true
        end
    end
    npaths = nb == 0 ? 0 : 1
    for b in 1:nb
        d = size(block_roots[b], 2)
        npaths = Base.checked_mul(npaths, d)
    end
    return CartesianProductStarts(
        [copy(v) for v in block_vars],
        [copy(R) for R in block_roots],
        nvars,
        npaths,
    )
end

function CartesianProductStarts(
        block_vars::Vector{Vector{Int}},
        block_roots::Vector{Vector{Vector{ComplexF64}}},
    )::CartesianProductStarts
    nb = length(block_vars)
    nb == length(block_roots) || throw(
        ArgumentError(
            "block_vars and block_roots must have the same length, got $nb and $(length(block_roots)).",
        ),
    )
    mats = Vector{Matrix{ComplexF64}}(undef, nb)
    for b in 1:nb
        k = length(block_vars[b])
        roots_b = block_roots[b]
        d = length(roots_b)
        M = Matrix{ComplexF64}(undef, k, d)
        @inbounds for j in 1:d
            rj = roots_b[j]
            length(rj) == k || throw(
                ArgumentError("block $b root $j has length $(length(rj)), expected $k."),
            )
            for i in 1:k
                M[i, j] = rj[i]
            end
        end
        mats[b] = M
    end
    return CartesianProductStarts(block_vars, mats)
end

function CartesianProductStarts(
        block_roots::Vector{Matrix{ComplexF64}},
    )::CartesianProductStarts
    nb = length(block_roots)
    block_vars = Vector{Vector{Int}}(undef, nb)
    offset = 0
    for b in 1:nb
        k = size(block_roots[b], 1)
        block_vars[b] = collect((offset + 1):(offset + k))
        offset += k
    end
    return CartesianProductStarts(block_vars, block_roots)
end

Base.size(s::CartesianProductStarts)::Tuple{Int} = (s.npaths,)
Base.length(s::CartesianProductStarts)::Int = s.npaths
Base.IndexStyle(::Type{CartesianProductStarts}) = IndexLinear()

plan_start_nvars(plan::TrackingPlan{<:PathRoute, Vector{ComplexF64}, CartesianProductStarts})::Int =
    plan.starts.nvars

function plan_start_nvars(plan::TrackingPlan{<:PathRoute, Vector{ComplexF64}, TotalDegreeStarts})::Int
    s = plan.starts
    isempty(s.explicit) && return length(s.degrees)
    return length(s.explicit[1])
end

"""
    fill_start!(buf::AbstractVector{ComplexF64}, starts, idx::Int) -> Nothing

Write the `idx`-th start solution of `starts` into `buf` without allocating.
"""
function fill_start!(
        buf::AbstractVector{ComplexF64}, s::CartesianProductStarts, idx::Int,
    )::Nothing
    1 <= idx <= s.npaths || throw(BoundsError(s, idx))
    length(buf) == s.nvars || throw(
        DimensionMismatch("buffer has length $(length(buf)), expected $(s.nvars)."),
    )
    q = idx - 1
    @inbounds for b in eachindex(s.block_vars, s.block_roots)
        R = s.block_roots[b]
        d = size(R, 2)
        q, r = divrem(q, d)
        col = r + 1
        vars = s.block_vars[b]
        for i in eachindex(vars)
            buf[vars[i]] = R[i, col]
        end
    end
    return nothing
end

function fill_start!(
        buf::AbstractVector{ComplexF64}, s::TotalDegreeStarts, idx::Int,
    )::Nothing
    if !isempty(s.explicit)
        copyto!(buf, s.explicit[idx])
        return nothing
    end
    1 <= idx <= s.npaths || throw(BoundsError(s, idx))
    degs = s.degrees
    roots = s.roots
    length(buf) == length(degs) ||
        throw(DimensionMismatch("expected buffer of length $(length(degs)), got $(length(buf))"))
    q = idx - 1
    @inbounds for v in eachindex(degs, roots)
        d = degs[v]
        q, r = divrem(q, d)
        buf[v] = roots[v][r + 1]
    end
    return nothing
end

function fill_start!(
        buf::AbstractVector{ComplexF64}, starts::AbstractVector{Vector{ComplexF64}}, idx::Int,
    )::Nothing
    copyto!(buf, starts[idx])
    return nothing
end

function Base.getindex(s::CartesianProductStarts, idx::Int)::Vector{ComplexF64}
    buf = Vector{ComplexF64}(undef, s.nvars)
    fill_start!(buf, s, idx)
    return buf
end

function start_points(s::CartesianProductStarts)::Vector{Vector{ComplexF64}}
    out = Vector{Vector{ComplexF64}}(undef, s.npaths)
    @inbounds for i in 1:s.npaths
        out[i] = s[i]
    end
    return out
end

"""
    ProductStart(start_system, starts; early_stop_callback, tracker_options, endgame_options)

Algorithm that tracks from a custom start system `start_system` and start-solution
collection `starts` (such as a lazy [`CartesianProductStarts`](@ref)) to a target
system via a straight-line homotopy with a deterministic complex `γ` drawn from the
run seed.

Lowers directly to the internal start-target route without materializing `starts`,
inheriting full CPU `EndgameTracker` and `GPUExecutor` support.
"""
struct ProductStart{G <: CloneableSystem, S <: AbstractVector{Vector{ComplexF64}}} <:
    AbstractStartSystemAlgorithm
    start_system::G
    starts::S
    common::CommonOptions
    early_stop::EarlyStop
end

ProductStart(
    start_system::G,
    starts::S;
    early_stop_callback::F = EarlyStop(),
    tracker_options::TrackerOptions = TrackerOptions(),
    endgame_options::EndgameOptions = EndgameOptions(),
) where {G <: CloneableSystem, S <: AbstractVector{Vector{ComplexF64}}, F} = ProductStart{G, S}(
    start_system,
    starts,
    CommonOptions(tracker_options, endgame_options),
    EarlyStop(early_stop_callback),
)

algorithm_tracker_options(alg::ProductStart)::TrackerOptions = alg.common.tracker_options
algorithm_endgame_options(alg::ProductStart)::EndgameOptions = alg.common.endgame_options
early_stop_callback(alg::ProductStart)::EarlyStop = alg.early_stop

function solve_cache(
        F::CloneableSystem, alg::ProductStart,
        run::RunSettings{E},
    )::SolveCache{E} where {E <: AbstractExecutor}
    check_parameter_free(F, "`ProductStart`")
    check_parameter_free(alg.start_system, "`ProductStart` start system")
    mf, nf = size(F)
    mg, ng = size(alg.start_system)
    (mf == nf && mg == ng && mf == mg) || throw(
        ArgumentError(
            "`ProductStart` requires square systems of matching size, got target ($mf × $nf) and start ($mg × $ng).",
        ),
    )
    if alg.starts isa CartesianProductStarts
        alg.starts.nvars == nf || throw(
            DimensionMismatch(
                "`ProductStart` start solutions have $(alg.starts.nvars) variables, expected $nf.",
            ),
        )
    elseif !isempty(alg.starts)
        n0 = length(alg.starts[1])
        n0 == nf || throw(
            DimensionMismatch(
                "`ProductStart` start solutions have length $n0, expected $nf.",
            ),
        )
    end
    rng = Random.MersenneTwister(run.seed)
    γ = random_gamma(rng)
    route = StartTargetRoute(alg.start_system, F, AffineChart(), γ)
    plan = TrackingPlan(
        route, alg.starts, projective_groups(F, AffineChart()), alg.common, run,
    )
    return SolveCache(run, plan, alg)
end
