struct PathIterator{T <: Union{Float64, ComplexF64}}
    tracker::Tracker
end

Base.IteratorSize(::Type{<:PathIterator}) = Base.SizeUnknown()
Base.eltype(::Type{PathIterator{T}}) where {T} = Tuple{Vector{ComplexF64}, T}

"""
    path_iterator(tracker::Tracker, x₀, t₁ => t₀ = 1.0 => 0.0) -> PathIterator

Prepare `tracker` to track `x₀` from `t₁` to `t₀` one accepted step at a time,
yielding the tuple `(x, t)` in each iteration. `t` is a `Float64` when `t₁` and
`t₀` are both real and a `ComplexF64` otherwise, so `eltype` is concrete.

The first iteration yields the start point, every later one an accepted step.
Iteration ends at the target, or as soon as the path fails.

The iterator is stateful and shares `tracker`'s state, so the tracker can be
inspected between iterations.

```julia
for (x, t) in path_iterator(tracker, x₀, 1.0 => 0.25)
    println("x at t = ", t, ": ", x)
end
```
"""
function path_iterator(
        tracker::Tracker, x₀::AbstractVector{<:Number},
        interval::Pair{<:Real, <:Real} = 1.0 => 0.0,
    )::PathIterator{Float64}
    init!(tracker, x₀, ComplexF64(first(interval)), ComplexF64(last(interval)))
    return PathIterator{Float64}(tracker)
end

function path_iterator(
        tracker::Tracker, x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number},
    )::PathIterator{ComplexF64}
    init!(tracker, x₀, ComplexF64(first(interval)), ComplexF64(last(interval)))
    return PathIterator{ComplexF64}(tracker)
end

t_value(t::ComplexF64, ::PathIterator{Float64})::Float64 = real(t)
t_value(t::ComplexF64, ::PathIterator{ComplexF64})::ComplexF64 = t

current_x_t(iter::PathIterator) = (
    Vector{ComplexF64}(iter.tracker.state.x),
    t_value(iter.tracker.state.segment.t, iter),
)

function Base.iterate(iter::PathIterator, i::Int = 0)
    state = iter.tracker.state
    if i > 0
        state.code == TrackerCode.TRACKING || return nothing
        # Rejected steps retry from the same point, so only accepted ones are yielded.
        accepted = false
        while !accepted && state.code == TrackerCode.TRACKING
            accepted = step!(iter.tracker)
        end
        accepted || return nothing
    end
    return current_x_t(iter), i + 1
end

"""
    PathStep

One attempted step of a tracked path, an element of [`PathInfo`](@ref).

The step starts at arc length `s` and spans `Δs`. `ω` and `μ` are the Newton
contraction and accuracy certificates it was taken with, `accuracy` the achieved
accuracy, `τ` the trust region and `cond` the condition estimate of the Jacobian
at the point it starts from. `Δx₀` is the first Newton update, `Δx_t` the
predictor's local error, `Δx̂x` the distance from the predicted to the corrected
point and `norm_x` the sup norm of the point the step ended at. `accepted` says
whether the step was taken, `extended_prec` whether it ran in extended precision.
"""
struct PathStep
    s::Float64
    Δs::Float64
    ω::Float64
    μ::Float64
    accuracy::Float64
    τ::Float64
    cond::Float64
    Δx₀::Float64
    Δx_t::Float64
    Δx̂x::Float64
    norm_x::Float64
    accepted::Bool
    extended_prec::Bool
end

"""
    PathInfo

Per-step record of one tracked path, built by [`path_info`](@ref). Behaves as a
vector of [`PathStep`](@ref), one entry per attempted step, and additionally
carries the path's `return_code`, `n_factorizations` and `n_ldivs`.

```julia
info = path_info(tracker, x₀)
filter(step -> !step.accepted, info)   # the rejected steps
map(step -> step.Δs, info)             # the step sizes
```
"""
struct PathInfo <: AbstractVector{PathStep}
    steps::Vector{PathStep}
    return_code::TrackerCode.T
    n_factorizations::Int
    n_ldivs::Int
end

Base.size(info::PathInfo) = size(info.steps)
Base.getindex(info::PathInfo, i::Int)::PathStep = info.steps[i]
Base.IndexStyle(::Type{PathInfo}) = Base.IndexLinear()

"""
    accepted_steps(info::PathInfo)

Number of accepted steps in `info`.
"""
accepted_steps(info::PathInfo)::Int = count(step -> step.accepted, info.steps)

"""
    rejected_steps(info::PathInfo)

Number of rejected steps in `info`.
"""
rejected_steps(info::PathInfo)::Int = length(info.steps) - accepted_steps(info)

"""
    steps(info::PathInfo)

Number of attempted steps in `info` (accepted + rejected), the same as
`length(info)`.
"""
steps(info::PathInfo)::Int = length(info.steps)

"""
    path_info(tracker::Tracker, x₀, t₁ => t₀ = 1.0 => 0.0) -> PathInfo

Track `x₀` from `t₁` to `t₀` and record every attempted step as a
[`PathStep`](@ref). Displaying the result prints the step table, which
[`path_table`](@ref) prints on its own.
"""
function path_info(
        tracker::Tracker, x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number} = 1.0 => 0.0,
    )::PathInfo
    state = tracker.state
    pred = tracker.predictor
    β_τ = tracker.options.β_τ
    steps = PathStep[]

    init!(tracker, x₀, ComplexF64(first(interval)), ComplexF64(last(interval)))
    while state.code == TrackerCode.TRACKING
        s = real(state.segment.t)
        Δs = real(state.segment.Δt)
        Δx_t = pred.local_error * abs(state.segment.Δt)^pred.order
        τ = β_τ * pred.trust_region
        ω = state.ω
        μ = state.μ
        acc = state.accuracy
        # Not `state.cond_J_ẋ`: that lags a step behind and is not rewritten on a reject.
        cond = pred.cond_H_x
        extended_prec = state.extended_prec

        accepted = step!(tracker)

        push!(
            steps,
            PathStep(
                s, Δs, ω, μ, acc, τ, cond, state.norm_Δx₀, Δx_t,
                state.norm(state.x, state.x̂),
                maximum(fast_abs, state.x), accepted, extended_prec,
            ),
        )
    end

    return PathInfo(
        steps, state.code,
        state.jacobian.factorizations[], state.jacobian.ldivs[],
    )
end

const PATH_INFO_HEADER = (
    "", "s", "Δs", "ω", "|Δx₀|", "h₀", "acc", "μ", "τ", "Δx_t", "Δpred", "cond", "|x|",
)
const PATH_INFO_NCOLS = length(PATH_INFO_HEADER)
const PathRow = NTuple{PATH_INFO_NCOLS, String}
const PATH_INFO_ELISION = ntuple(_ -> "⋮", Val(PATH_INFO_NCOLS))

path_info_cell(v::Float64)::String = Printf.@sprintf("%.2g", v)

function path_info_row(step::PathStep)::PathRow
    return (
        step.accepted ? "✓" : "✗",
        path_info_cell(step.s),
        path_info_cell(step.Δs),
        path_info_cell(step.ω),
        path_info_cell(step.Δx₀),
        path_info_cell(step.ω * step.Δx₀),
        path_info_cell(step.accuracy),
        step.extended_prec ? string(path_info_cell(step.μ), "*") :
            path_info_cell(step.μ),
        path_info_cell(step.τ),
        path_info_cell(step.Δx_t),
        path_info_cell(step.Δx̂x),
        path_info_cell(step.cond),
        path_info_cell(step.norm_x),
    )
end

# The 12 lines left free carry the summary, the three rules, the header and the
# elision row.
function path_table_rows(io::IO, n::Int)::Tuple{UnitRange{Int}, UnitRange{Int}}
    get(io, :limit, false) || return (1:n, 1:0)
    k = max(displaysize(io)[1] - 12, 10)
    n <= k && return (1:n, 1:0)
    head = cld(k, 2)
    return (1:head, (n - (k - head) + 1):n)
end

function print_rule(io::IO, widths::Vector{Int}, l::Char, m::Char, r::Char)::Nothing
    print(io, l)
    for j in eachindex(widths)
        j > 1 && print(io, m)
        print(io, "─"^(widths[j] + 2))
    end
    println(io, r)
    return nothing
end

function print_row(io::IO, widths::Vector{Int}, row::PathRow)::Nothing
    print(io, "│")
    for j in eachindex(widths)
        cell = j == 1 ? Base.rpad(row[j], widths[j]) : Base.lpad(row[j], widths[j])
        print(io, " ", cell, " │")
    end
    println(io)
    return nothing
end

"""
    path_table([io::IO = stdout], info::PathInfo)

Print the step table of `info`: one row per attempted step, `✓`/`✗` marking
whether it was accepted and a starred `μ` a step taken in extended precision.

Every step is printed unless `io` limits its height, as the display of `info`
itself does.
"""
function path_table(io::IO, info::PathInfo)::Nothing
    head, tail = path_table_rows(io, length(info))
    rows = Vector{PathRow}(undef, length(head) + length(tail))
    k = 0
    for part in (head, tail), i in part
        k += 1
        rows[k] = path_info_row(info[i])
    end

    widths = collect(map(length, PATH_INFO_HEADER))
    for row in rows, j in eachindex(widths)
        widths[j] = max(widths[j], length(row[j]))
    end

    print_rule(io, widths, '┌', '┬', '┐')
    print_row(io, widths, PATH_INFO_HEADER)
    print_rule(io, widths, '├', '┼', '┤')
    for (i, row) in enumerate(rows)
        i == length(head) + 1 && print_row(io, widths, PATH_INFO_ELISION)
        print_row(io, widths, row)
    end
    print_rule(io, widths, '└', '┴', '┘')
    return nothing
end

path_table(info::PathInfo)::Nothing = path_table(stdout, info)

function Base.show(io::IO, info::PathInfo)
    print(
        io, "PathInfo(", length(info), " steps, ", accepted_steps(info), " ✓ / ",
        rejected_steps(info), " ✗, ", info.return_code, ")",
    )
    return
end

function Base.show(io::IO, ::MIME"text/plain", info::PathInfo)
    println(io, "PathInfo:")
    println(io, " • return code → ", info.return_code)
    println(
        io, " • steps (✓/✗) → ", length(info), " (", accepted_steps(info), " / ",
        rejected_steps(info), ")",
    )
    println(io, " • factorizations → ", info.n_factorizations)
    println(io, " • ldivs → ", info.n_ldivs)
    any(step -> step.extended_prec, info.steps) &&
        println(io, " • a starred μ marks a step taken in extended precision")
    path_table(io, info)
    return
end
