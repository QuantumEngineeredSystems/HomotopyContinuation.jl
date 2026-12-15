# The homotopy is the instance the tracker captured, so retargeting it retargets
# the tracker.
struct AmbientWorkerState{H}
    homotopy::H
    tracker::EndgameTracker
end

"""
    SubspaceTracker(F, start => target;
                    chart = AffineChart(), gamma, coords = SubspaceCoords.INTRINSIC,
                    tracker_options = TrackerOptions(), endgame_options = EndgameOptions())

A path tracker that moves points of `F = 0` on the subspace `start` (at `t = 1`) to
points on `target` (at `t = 0`). Points go in and come out in ambient coordinates, in
whichever coordinates `coords` tracks. `chart`, if given, is the affine chart a
projective system is tracked on; `gamma` is the γ-trick constant of the subspace
homotopies and defaults to the same fixed unit constant as theirs.

[`track`](@ref) moves one point and returns its [`PathResult`](@ref); [`track!`](@ref)
and [`track_segment!`](@ref) move a point in place with an optional [`TrackSeed`](@ref);
[`set_parameters!`](@ref) moves the tracker to a new pair of subspaces without
rebuilding it. A tracker owns mutable buffers, so each task needs its own.
"""
struct SubspaceTracker
    coords::SubspaceCoords.T
    intrinsic::IntrinsicSubspaceHomotopy
    extrinsic::ExtrinsicSubspaceHomotopy
    tracker::EndgameTracker
    u::FSVec{ComplexF64}
    chart::AffineChart
    projective_groups::Vector{Vector{Int}}
end
