"""
    path_iterator(H::AbstractHomotopy, x₀, t₁ => t₀ = 1.0 => 0.0;
                  tracker_options = TrackerOptions()) -> PathIterator

Iterate over the accepted steps of the path of `H` starting at `x₀` from `t₁` to
`t₀`, yielding the tuple `(x, t)` in each iteration. `t` is a `Float64` when `t₁`
and `t₀` are both real and a `ComplexF64` otherwise. The first iteration yields
the start point; iteration ends at the target or as soon as the path fails.
`tracker_options` configures the predictor-corrector path tracker.
"""
function path_iterator(
        H::AbstractHomotopy, x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number} = 1.0 => 0.0;
        tracker_options::TrackerOptions = TrackerOptions(),
    )::PathIterator
    return path_iterator(
        Tracker(HomotopyEvaluator(H); options = tracker_options), x₀, interval,
    )
end

"""
    path_info(H::AbstractHomotopy, x₀, t₁ => t₀ = 1.0 => 0.0;
              tracker_options = TrackerOptions()) -> PathInfo

Track one path of `H` from `t₁` to `t₀` and record every attempted step.
`tracker_options` exposes the same path-tracking controls used by the
continuation algorithms.
"""
function path_info(
        H::AbstractHomotopy, x₀::AbstractVector{<:Number},
        interval::Pair{<:Number, <:Number} = 1.0 => 0.0;
        tracker_options::TrackerOptions = TrackerOptions(),
    )::PathInfo
    return path_info(
        Tracker(HomotopyEvaluator(H); options = tracker_options), x₀, interval,
    )
end

"""
    return_code(info::PathInfo) -> TrackerCode.T

How single-path diagnostic tracking stopped.
"""
return_code(info::PathInfo)::TrackerCode.T = info.return_code

"""
    is_success(info::PathInfo) -> Bool

Whether single-path diagnostic tracking reached its requested target.
"""
is_success(info::PathInfo)::Bool = info.return_code == TrackerCode.SUCCESS
