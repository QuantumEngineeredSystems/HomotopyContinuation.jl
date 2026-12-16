mutable struct ProgressStats
    nonsingular::Int
    singular::Int
    nonsingular_real::Int
    singular_real::Int
end

ProgressStats() = ProgressStats(0, 0, 0, 0)

function record!(stats::ProgressStats, r::PathResult)::Nothing
    if is_success(r)
        rl = is_real(r)
        if counts_as_singular(r)
            stats.singular += 1
            rl && (stats.singular_real += 1)
        else
            stats.nonsingular += 1
            rl && (stats.nonsingular_real += 1)
        end
    end
    return nothing
end

function progress_showvalues(
        nonsingular::Int, singular::Int, nonsingular_real::Int, singular_real::Int,
        ntracked::Int,
    )
    total = nonsingular + singular
    total_real = nonsingular_real + singular_real
    return (
        ("# paths tracked", ntracked),
        ("# non-singular solutions (real)", string(nonsingular, " (", nonsingular_real, ")")),
        ("# singular endpoints (real)", string(singular, " (", singular_real, ")")),
        ("# total solutions (real)", string(total, " (", total_real, ")")),
    )
end

progress_showvalues(stats::ProgressStats, ntracked::Int) = progress_showvalues(
    stats.nonsingular, stats.singular, stats.nonsingular_real, stats.singular_real, ntracked,
)

# `stdout` has abstract type `IO`, so storing the stream behind `IO` keeps the meter
# one concrete type.
const ProgressBar = ProgressMeter.Progress{IO}
const ProgressSpinner = ProgressMeter.ProgressUnknown{IO}

function stdout_progress_core(desc::String, dt::Float64)::ProgressMeter.ProgressCore{IO}
    core = ProgressMeter.ProgressCore{IO}(; output = stdout, dt = dt, desc = desc)
    core.tlast += 0.3
    return core
end

"""
    make_progress(n::Int, desc::String = "Tracking \$n paths... ")
    make_progress(; desc::String = "", dt::Float64 = 0.2, spinner::Bool = true)

A progress meter drawn to `stdout`. The first form builds a progress bar over
`n` items advanced by [`next_progress!`](@ref). The keyword form builds a meter
of unknown length updated at most every `dt` seconds with [`update_progress!`](@ref),
displayed as a spinner when `spinner` is `true`. Both have one concrete type
whatever `stdout` is.
"""
make_progress(n::Int, desc::String = "Tracking $n paths... ")::ProgressBar =
    ProgressMeter.Progress(n, stdout_progress_core(desc, 0.2))

make_progress(; desc::String = "", dt::Float64 = 0.2, spinner::Bool = true)::ProgressSpinner =
    ProgressMeter.ProgressUnknown(spinner, stdout_progress_core(desc, dt))

make_many_progress(n::Int)::ProgressBar =
    ProgressMeter.Progress(n, stdout_progress_core("Solving for $n targets... ", 0.2))

"""
    NoProgress()

The progress meter of a quiet run: every update is a no-op and takes no lock.
"""
struct NoProgress end

@inline update_many_progress!(::NoProgress, ::Int, ::Int, ::Bool = false)::Nothing = nothing
function update_many_progress!(
        progress::ProgressBar, nsolved::Int, ntracked::Int, force::Bool = false,
    )::Nothing
    if force || nsolved >= progress.n || time() >= progress.core.tlast + progress.core.dt
        ProgressMeter.update!(
            progress, nsolved;
            showvalues = (("# targets solved", nsolved), ("# paths tracked", ntracked)),
        )
    end
    return nothing
end

@inline update_progress!(::NoProgress, ntracked::Int, ::ProgressStats, ::PathResult)::Nothing = nothing
function update_progress!(
        progress::ProgressBar, ntracked::Int, stats::ProgressStats, r::PathResult,
    )::Nothing
    record!(stats, r)
    if ntracked >= progress.n || time() >= progress.core.tlast + progress.core.dt
        ProgressMeter.update!(progress, ntracked; showvalues = progress_showvalues(stats, ntracked))
    end
    return nothing
end

function update_progress!(progress::ProgressBar, count::Int)::Nothing
    ProgressMeter.update!(progress, count)
    return nothing
end

function update_progress!(
        progress::ProgressBar, count::Int,
        nonsingular::Int, singular::Int, nonsingular_real::Int, singular_real::Int,
    )::Nothing
    ProgressMeter.update!(
        progress, count;
        showvalues = progress_showvalues(
            nonsingular, singular, nonsingular_real, singular_real, count,
        ),
    )
    return nothing
end

"""
    update_progress!(showvalues_fn, progress, count::Int; finish::Bool = false)

Update a spinner progress meter created by `make_progress(; ...)` with `count` and
the key-value rows returned by `showvalues_fn()`. When `finish` is `false`, updates
are throttled to the meter's `dt` interval so `showvalues_fn()` is only called when
the meter will redraw. When `finish` is `true`, finalizes the meter. A
[`NoProgress`](@ref) meter is a no-op.
"""
@inline function update_progress!(
        ::F, ::NoProgress, ::Int; finish::Bool = false,
    )::Nothing where {F}
    return nothing
end
function update_progress!(
        showvalues_fn::F,
        progress::ProgressSpinner,
        count::Int;
        finish::Bool = false,
    )::Nothing where {F}
    if finish
        ProgressMeter.update!(progress, count)
        ProgressMeter.finish!(progress; showvalues = showvalues_fn())
    else
        # ProgressMeter infers these as `Float64` and `Real`; narrowing keeps
        # arithmetic dispatch out of callers' compiled code.
        tlast = progress.tlast::Float64
        dt = progress.dt::Float64
        time() > tlast + dt || return nothing
        ProgressMeter.update!(progress, count; showvalues = showvalues_fn())
    end
    return nothing
end

"""
    next_progress!(progress)
    next_progress!(progress, plock::ReentrantLock)

Advance `progress` by one item. The second form is for items finished by several
tasks that share the meter under `plock`; a [`NoProgress`](@ref) meter takes no lock.
"""
@inline next_progress!(::NoProgress)::Nothing = nothing
function next_progress!(progress::ProgressBar)::Nothing
    ProgressMeter.next!(progress)
    return nothing
end
@inline next_progress!(::NoProgress, ::ReentrantLock)::Nothing = nothing
function next_progress!(progress::ProgressBar, plock::ReentrantLock)::Nothing
    @lock plock next_progress!(progress)
    return nothing
end
