# Caches invalidate with complex(NaN): a 0.0 sentinel serves a stale γ at t = 0.

struct GrassmannianGeodesic
    Q::Matrix{ComplexF64}
    Q_cos::Matrix{ComplexF64}
    Θ::Vector{Float64}
    U::Matrix{ComplexF64}
    γ1::Matrix{ComplexF64}
    # Empty for an intrinsic geodesic, which never reads them.
    B_start::Matrix{ComplexF64}
    B_target::Matrix{ComplexF64}
end

# The cache holds copies of the frames because `copy!(::AffineSubspace,
# ::AffineSubspace)` may overwrite a subspace the caller handed in.
const GEODESIC_CACHE_CAPACITY = 8

mutable struct GeodesicCache
    const start_frames::Vector{Matrix{ComplexF64}}
    const target_frames::Vector{Matrix{ComplexF64}}
    const geodesics::Vector{GrassmannianGeodesic}
    next::Int
end

GeodesicCache() = GeodesicCache(
    Matrix{ComplexF64}[], Matrix{ComplexF64}[], GrassmannianGeodesic[], 1,
)

function find_geodesic(
        cache::GeodesicCache, start_frame::Matrix{ComplexF64},
        target_frame::Matrix{ComplexF64},
    )::Int
    for i in eachindex(cache.geodesics)
        if cache.start_frames[i] == start_frame && cache.target_frames[i] == target_frame
            return i
        end
    end
    return 0
end

function store_geodesic!(
        cache::GeodesicCache, start_frame::Matrix{ComplexF64},
        target_frame::Matrix{ComplexF64}, path::GrassmannianGeodesic,
    )::GrassmannianGeodesic
    if length(cache.geodesics) < GEODESIC_CACHE_CAPACITY
        push!(cache.start_frames, copy(start_frame))
        push!(cache.target_frames, copy(target_frame))
        push!(cache.geodesics, path)
    else
        i = cache.next
        cache.start_frames[i] = copy(start_frame)
        cache.target_frames[i] = copy(target_frame)
        cache.geodesics[i] = path
        cache.next = i == GEODESIC_CACHE_CAPACITY ? 1 : i + 1
    end
    return path
end

function cached_geodesic!(
        cache::GeodesicCache, start::IntrinsicDescription{ComplexF64},
        target::IntrinsicDescription{ComplexF64},
    )::GrassmannianGeodesic
    i = find_geodesic(cache, start.X, target.X)
    i == 0 || return cache.geodesics[i]
    return store_geodesic!(cache, start.X, target.X, GrassmannianGeodesic(start, target))
end

function cached_geodesic!(
        cache::GeodesicCache, start::ExtrinsicDescription{ComplexF64},
        target::ExtrinsicDescription{ComplexF64},
    )::GrassmannianGeodesic
    i = find_geodesic(cache, start.A, target.A)
    i == 0 || return cache.geodesics[i]
    return store_geodesic!(cache, start.A, target.A, GrassmannianGeodesic(start, target))
end

# γ(t) = Q_cos * cos(t Θ) + Q * sin(t Θ) columnwise: t = 0 gives the target
# frame Q_cos, t = 1 the start frame returned here.
function geodesic_start_frame(
        Q_cos::Matrix{ComplexF64}, Q::Matrix{ComplexF64}, Θ::Vector{Float64},
    )::Matrix{ComplexF64}
    γ1 = similar(Q_cos)
    n, k = size(γ1)
    @inbounds for j in 1:k
        s, c = sincos(Θ[j])
        for i in 1:n
            γ1[i, j] = Q_cos[i, j] * c + Q[i, j] * s
        end
    end
    return γ1
end

function GrassmannianGeodesic(
        start::ExtrinsicDescription{ComplexF64}, target::ExtrinsicDescription{ComplexF64},
    )
    Q, Θ, U = grassmannian_svd(target, start)
    Q_cos = transpose(target.A) * U
    γ1 = geodesic_start_frame(Q_cos, Q, Θ)
    return GrassmannianGeodesic(
        Q, Q_cos, Θ, U, γ1, transpose(γ1) * start.A', transpose(Q_cos) * target.A',
    )
end

function GrassmannianGeodesic(
        start::IntrinsicDescription{ComplexF64}, target::IntrinsicDescription{ComplexF64},
    )
    Q, Θ, U = grassmannian_svd(target, start)
    Q_cos = target.X * U
    γ1 = geodesic_start_frame(Q_cos, Q, Θ)
    empty_B = Matrix{ComplexF64}(undef, 0, 0)
    return GrassmannianGeodesic(Q, Q_cos, Θ, U, γ1, empty_B, empty_B)
end

"""
    IntrinsicSubspaceHomotopy(F::System, V => W; gamma)

The homotopy ``H(v, t) = F(A(t)v + a(t))`` in intrinsic coordinates `v` that
moves the subspace `V` (at `t = 1`) to `W` (at `t = 0`). At ``t = 1``,
``V = \\{x = Av + a\\}`` with ``A`` a Stiefel matrix, and similarly for `W` at
``t = 0``; the matrix part follows a geodesic in the Grassmannian and the offset
interpolates linearly.

`gamma`, any nonzero number, is the genericity constant of the γ-trick: the
extrinsic equations of `V` are multiplied by `gamma / abs(gamma)` before the
geodesic is formed, and again on every [`set_parameters!`](@ref). `gamma = 1`
disables it. The default is a fixed unit complex number, the same for every
homotopy built without `gamma`.
"""
mutable struct IntrinsicSubspaceHomotopy <: AbstractHomotopy
    const system::SystemEvaluator
    start::AffineSubspace{ComplexF64}
    # The caller's equations of `start` before the γ rotation.
    rotated_from::ExtrinsicDescription{ComplexF64}
    target::AffineSubspace{ComplexF64}
    path::GrassmannianGeodesic
    const geodesics::GeodesicCache
    const a_minus_b::FSVec{ComplexF64}
    const offset::FSVec{ComplexF64}
    const t_cache::Base.RefValue{ComplexF64}
    const offset_t_cache::Base.RefValue{ComplexF64}
    const J::FSMat{ComplexF64}
    const x::FSVec{ComplexF64}
    const ẋ::FSVec{ComplexF64}
    const x_high::FSVec{ComplexDF64}
    const taylor_t_cache::Base.RefValue{ComplexF64}
    const taylor_γ::NTuple{4, Matrix{ComplexF64}}
    const tx2::TaylorVector{3, ComplexF64}
    const tx3::TaylorVector{4, ComplexF64}
    # |gamma| = 1, or exactly 1 when disabled.
    const gamma::ComplexF64
end

# `start` already carries the perturbation, so undo it and let the constructor
# reapply; `gamma` keeps its meaning for a later `set_parameters!`.
clone_homotopy(H::IntrinsicSubspaceHomotopy)::IntrinsicSubspaceHomotopy =
    IntrinsicSubspaceHomotopy(
    system_evaluator(H.system), apply_gamma(inv(H.gamma), H.start) => H.target;
    gamma = H.gamma,
)

function normalize_gamma(gamma::Number)::ComplexF64
    g = ComplexF64(gamma)
    (iszero(g) || !isfinite(g)) &&
        throw(ArgumentError("`gamma` must be a nonzero finite number, got $gamma."))
    return g / abs(g)
end

function apply_gamma(g::ComplexF64, L::AffineSubspace{ComplexF64})::AffineSubspace{ComplexF64}
    isone(g) && return L
    return AffineSubspace(g .* extrinsic(L).A, g .* extrinsic(L).b)
end

function check_subspace_evaluator(
        system::SystemEvaluator, V::AffineSubspace, W::AffineSubspace,
    )::Nothing
    np = nparameters(system)
    np == 0 || throw(
        ArgumentError(
            "Subspace homotopies require a parameter-free system, got $np parameter(s).",
        ),
    )
    check_subspace_pair(V, W)
    n = size(system)[2]
    ambient_dim(V) == n || throw(
        ArgumentError(
            "The subspaces live in dimension $(ambient_dim(V)), but the system has " *
                "$n variables.",
        ),
    )
    return nothing
end

function IntrinsicSubspaceHomotopy(
        system::SystemEvaluator,
        ends::Pair{<:AffineSubspace, <:AffineSubspace};
        gamma::Number = DEFAULT_GAMMA,
    )
    check_subspace_evaluator(system, first(ends), last(ends))
    g = normalize_gamma(gamma)
    start_in = convert(AffineSubspace{ComplexF64}, first(ends))
    start_c = apply_gamma(g, start_in)
    target_c = convert(AffineSubspace{ComplexF64}, last(ends))
    geodesics = GeodesicCache()
    path = cached_geodesic!(geodesics, intrinsic(start_c), intrinsic(target_c))
    Q = path.Q
    n = size(Q, 1)

    a = intrinsic(start_c).b
    b = intrinsic(target_c).b

    return IntrinsicSubspaceHomotopy(
        system,
        start_c,
        copy(extrinsic(start_in)),
        target_c,
        path,
        geodesics,
        FSVec{ComplexF64}(a - b),
        FSVec{ComplexF64}(copy(b)),
        Ref(complex(NaN, NaN)),
        Ref(complex(NaN, NaN)),
        FSMat{ComplexF64}(zeros(ComplexF64, size(system))),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        Ref(complex(NaN, NaN)),
        ntuple(_ -> similar(Q), 4),
        TaylorVector{3, ComplexF64}(n),
        TaylorVector{4, ComplexF64}(n),
        g,
    )
end

function IntrinsicSubspaceHomotopy(
        F::System, ends::Pair{<:AffineSubspace, <:AffineSubspace};
        gamma::Number = DEFAULT_GAMMA,
    )
    return IntrinsicSubspaceHomotopy(system_evaluator(F), ends; gamma = gamma)
end

Base.size(H::IntrinsicSubspaceHomotopy) = (size(H.system)[1], dim(H.start))

"""
    ExtrinsicSubspaceHomotopy(F::System, V => W; gamma)

The homotopy ``H(x, t) = [F(x); A(t)x - a(t)]`` in the ambient coordinates `x`
that moves the subspace `V` (at `t = 1`) to `W` (at `t = 0`). At ``t = 1``,
``V = \\{x | Ax = a\\}`` with ``A`` a Stiefel matrix, and similarly for `W` at
``t = 0``; the matrix part follows a geodesic in the Grassmannian and the offset
interpolates linearly.

`gamma` is the genericity constant, as for [`IntrinsicSubspaceHomotopy`](@ref).
[`set_parameters!`](@ref) retargets the homotopy.
"""
mutable struct ExtrinsicSubspaceHomotopy <: AbstractHomotopy
    const system::SystemEvaluator
    start::AffineSubspace{ComplexF64}
    # The caller's equations of `start` before the γ rotation.
    rotated_from::ExtrinsicDescription{ComplexF64}
    target::AffineSubspace{ComplexF64}
    path::GrassmannianGeodesic
    const geodesics::GeodesicCache
    # Offsets in the Stiefel bases
    const a0::FSVec{ComplexF64}
    const b0::FSVec{ComplexF64}
    const a_minus_b::FSVec{ComplexF64}
    const offset::FSVec{ComplexF64}
    const t_cache::Base.RefValue{ComplexF64}
    const offset_t_cache::Base.RefValue{ComplexF64}
    const L::FSVec{ComplexF64}
    const taylor_t_cache::Base.RefValue{ComplexF64}
    const taylor_γ::NTuple{4, Matrix{ComplexF64}}
    # |gamma| = 1, or exactly 1 when disabled.
    const gamma::ComplexF64
end

clone_homotopy(H::ExtrinsicSubspaceHomotopy)::ExtrinsicSubspaceHomotopy =
    ExtrinsicSubspaceHomotopy(
    system_evaluator(H.system), apply_gamma(inv(H.gamma), H.start) => H.target;
    gamma = H.gamma,
)

function ExtrinsicSubspaceHomotopy(
        system::SystemEvaluator,
        ends::Pair{<:AffineSubspace, <:AffineSubspace};
        gamma::Number = DEFAULT_GAMMA,
    )
    check_subspace_evaluator(system, first(ends), last(ends))
    g = normalize_gamma(gamma)
    start_in = convert(AffineSubspace{ComplexF64}, first(ends))
    start_c = apply_gamma(g, start_in)
    target_c = convert(AffineSubspace{ComplexF64}, last(ends))

    geodesics = GeodesicCache()
    path = cached_geodesic!(geodesics, extrinsic(start_c), extrinsic(target_c))
    # extrinsic(start).A is replaced by transpose(path.γ1) and
    # extrinsic(target).A by transpose(path.Q_cos), so the offsets change basis.
    a0 = path.B_start * extrinsic(start_c).b
    b0 = path.B_target * extrinsic(target_c).b
    k = size(path.γ1, 2)

    return ExtrinsicSubspaceHomotopy(
        system,
        start_c,
        copy(extrinsic(start_in)),
        target_c,
        path,
        geodesics,
        FSVec{ComplexF64}(a0),
        FSVec{ComplexF64}(b0),
        FSVec{ComplexF64}(a0 - b0),
        FSVec{ComplexF64}(copy(b0)),
        Ref(complex(NaN, NaN)),
        Ref(complex(NaN, NaN)),
        FSVec{ComplexF64}(zeros(ComplexF64, k)),
        Ref(complex(NaN, NaN)),
        ntuple(_ -> similar(path.Q), 4),
        g,
    )
end

function ExtrinsicSubspaceHomotopy(
        F::System, ends::Pair{<:AffineSubspace, <:AffineSubspace};
        gamma::Number = DEFAULT_GAMMA,
    )
    return ExtrinsicSubspaceHomotopy(system_evaluator(F), ends; gamma = gamma)
end

Base.size(H::ExtrinsicSubspaceHomotopy) =
    (size(H.system)[1] + size(H.path.γ1, 2), size(H.system)[2])

const SubspaceHomotopy = Union{ExtrinsicSubspaceHomotopy, IntrinsicSubspaceHomotopy}

function check_subspace_homotopy_ends(
        H::SubspaceHomotopy, V::AffineSubspace, W::AffineSubspace,
    )::Nothing
    check_subspace_pair(V, W)
    (ambient_dim(V) == ambient_dim(H.start) && dim(V) == dim(H.start)) || throw(
        ArgumentError(
            "Expected subspaces of dimension $(dim(H.start)) in ambient dimension " *
                "$(ambient_dim(H.start)), got dimension $(dim(V)) in ambient dimension " *
                "$(ambient_dim(V)).",
        ),
    )
    return nothing
end

# All t-caches are invalidated with `complex(NaN)`: a 0.0 sentinel would serve
# a stale γ if the first query after a retarget is exactly t = 0.
function set_parameters!(
        H::SubspaceHomotopy, ends::Pair{<:AffineSubspace, <:AffineSubspace},
    )::Nothing
    check_subspace_homotopy_ends(H, first(ends), last(ends))
    return update_subspaces!(
        H, rotated_start!(H, convert(AffineSubspace{ComplexF64}, first(ends))), last(ends),
    )
end

# `apply_gamma` reads only the extrinsic equations, so equal equations give a
# bitwise equal rotation and the previous one is reused instead of a new SVD.
# With `gamma = 1` the caller's subspace is used as is, intrinsic frame included.
function rotated_start!(
        H::SubspaceHomotopy, start::AffineSubspace{ComplexF64},
    )::AffineSubspace{ComplexF64}
    isone(H.gamma) && return start
    extrinsic(start) == H.rotated_from && return H.start
    H.rotated_from = copy(extrinsic(start))
    return apply_gamma(H.gamma, start)
end

# `start_c` is already γ-rotated: γ belongs to the caller's start subspace, not to
# each retarget.
function update_subspaces!(
        H::IntrinsicSubspaceHomotopy, start_c::AffineSubspace{ComplexF64},
        target::AffineSubspace,
    )::Nothing
    H.start = start_c
    H.target = convert(AffineSubspace{ComplexF64}, target)
    H.path = cached_geodesic!(H.geodesics, intrinsic(H.start), intrinsic(H.target))
    H.a_minus_b .= intrinsic(H.start).b .- intrinsic(H.target).b
    H.offset .= intrinsic(H.target).b
    H.t_cache[] = complex(NaN)
    H.offset_t_cache[] = complex(NaN)
    H.taylor_t_cache[] = complex(NaN)
    return nothing
end

function update_subspaces!(
        H::ExtrinsicSubspaceHomotopy, start_c::AffineSubspace{ComplexF64},
        target::AffineSubspace,
    )::Nothing
    H.start = start_c
    H.target = convert(AffineSubspace{ComplexF64}, target)
    H.path = cached_geodesic!(H.geodesics, extrinsic(H.start), extrinsic(H.target))
    LA.mul!(H.a0, H.path.B_start, extrinsic(H.start).b)
    LA.mul!(H.b0, H.path.B_target, extrinsic(H.target).b)
    H.a_minus_b .= H.a0 .- H.b0
    H.offset .= H.b0
    H.t_cache[] = complex(NaN)
    H.offset_t_cache[] = complex(NaN)
    H.taylor_t_cache[] = complex(NaN)
    return nothing
end

start_parameters!(H::SubspaceHomotopy, p::AffineSubspace)::Nothing =
    set_parameters!(H, convert(AffineSubspace{ComplexF64}, p) => H.target)
function target_parameters!(H::SubspaceHomotopy, q::AffineSubspace)::Nothing
    check_subspace_homotopy_ends(H, H.start, q)
    return update_subspaces!(H, H.start, convert(AffineSubspace{ComplexF64}, q))
end

function γ!(H::SubspaceHomotopy, t::ComplexF64)::Matrix{ComplexF64}
    H.t_cache[] != t || return first(H.taylor_γ)
    if isreal(t)
        γ_at!(H, real(t))
    else
        γ_at!(H, t)
    end
    H.t_cache[] = t
    # The order-0 frame was overwritten in place, so the cached higher-order
    # frames no longer belong to one t.
    H.taylor_t_cache[] = complex(NaN, NaN)

    return first(H.taylor_γ)
end

@inline function γ_at!(H::SubspaceHomotopy, t::Number)
    Q, Q_cos, Θ = H.path.Q, H.path.Q_cos, H.path.Θ
    γ = first(H.taylor_γ)
    n, k = size(γ)
    @inbounds for j in 1:k
        Θⱼ = Θ[j]
        s, c = sincos(t * Θⱼ)
        for i in 1:n
            γ[i, j] = Q_cos[i, j] * c + Q[i, j] * s
        end
    end
    return γ
end

function γ̇!(H::SubspaceHomotopy, t::ComplexF64)
    # Overwrites the order-1 frame in place.
    H.taylor_t_cache[] = complex(NaN, NaN)
    return isreal(t) ? γ̇_at!(H, real(t)) : γ̇_at!(H, t)
end

@inline function γ̇_at!(H::SubspaceHomotopy, t::Number)
    Q, Q_cos, Θ = H.path.Q, H.path.Q_cos, H.path.Θ
    γ̇ = H.taylor_γ[2]
    n, k = size(γ̇)
    @inbounds for j in 1:k
        Θⱼ = Θ[j]
        s, c = sincos(t * Θⱼ)
        ċ = -s * Θⱼ
        ṡ = c * Θⱼ
        for i in 1:n
            γ̇[i, j] = Q_cos[i, j] * ċ + Q[i, j] * ṡ
        end
    end
    return γ̇
end

@inline function compute_offset!(H::IntrinsicSubspaceHomotopy, t::ComplexF64)
    b = intrinsic(H.target).b
    off = H.offset
    amb = H.a_minus_b
    @inbounds for i in eachindex(off, b, amb)
        off[i] = muladd(t, amb[i], b[i])
    end
    return H.offset_t_cache[] = t
end
@inline function compute_offset!(H::ExtrinsicSubspaceHomotopy, t::ComplexF64)
    b0 = H.b0
    off = H.offset
    amb = H.a_minus_b
    @inbounds for i in eachindex(off, b0, amb)
        off[i] = muladd(t, amb[i], b0[i])
    end
    return H.offset_t_cache[] = t
end

@inline function offset_at_t!(H::SubspaceHomotopy, t::ComplexF64)
    if H.offset_t_cache[] != t
        compute_offset!(H, t)
    end
    return H.offset
end

function update_taylor_γ!(H::SubspaceHomotopy, t::Number)
    Q, Q_cos, Θ = H.path.Q, H.path.Q_cos, H.path.Θ
    γ, γ¹, γ², γ³ = H.taylor_γ
    n, k = size(γ)
    @inbounds for j in 1:k
        Θⱼ = Θ[j]
        s, c = sincos(t * Θⱼ)
        c¹ = -s * Θⱼ
        s¹ = c * Θⱼ
        Θⱼ_2 = 0.5 * Θⱼ^2
        c² = -c * Θⱼ_2
        s² = -s * Θⱼ_2
        Θⱼ_3 = Θⱼ_2 * Θⱼ / 3
        c³ = s * Θⱼ_3
        s³ = -c * Θⱼ_3
        for i in 1:n
            γ[i, j] = Q_cos[i, j] * c + Q[i, j] * s
            γ¹[i, j] = Q_cos[i, j] * c¹ + Q[i, j] * s¹
            γ²[i, j] = Q_cos[i, j] * c² + Q[i, j] * s²
            γ³[i, j] = Q_cos[i, j] * c³ + Q[i, j] * s³
        end
    end
    return nothing
end

function taylor_γ!(H::SubspaceHomotopy, t::ComplexF64)
    H.taylor_t_cache[] != t || return H.taylor_γ

    if isreal(t)
        update_taylor_γ!(H, real(t))
    else
        update_taylor_γ!(H, t)
    end
    H.taylor_t_cache[] = t
    H.t_cache[] = t

    return H.taylor_γ
end

# At t = 1 and t = 0 the exact frames `γ1` and `Q_cos` are used.
"""
    intrinsic_coordinates!(u, H::IntrinsicSubspaceHomotopy, x, t) -> Nothing

Map ambient coordinates `x` on the subspace at parameter `t` into intrinsic coordinates
`u` in place.
"""
function intrinsic_coordinates!(
        u::AbstractVector{ComplexF64}, H::IntrinsicSubspaceHomotopy,
        x::AbstractVector{ComplexF64}, t::ComplexF64,
    )::Nothing
    length(x) == length(H.x) ||
        throw(ArgumentError("Cannot convert solution. Expected ambient coordinates."))
    offset_at_t!(H, t)
    H.x .= x .- H.offset
    if isone(t)
        LA.mul!(u, H.path.γ1', H.x)
    elseif iszero(t)
        LA.mul!(u, H.path.Q_cos', H.x)
    else
        LA.mul!(u, γ!(H, t)', H.x)
    end
    return nothing
end

"""
    ambient_coordinates!(x, H::IntrinsicSubspaceHomotopy, u, t) -> Nothing

Map intrinsic coordinates `u` on the subspace at parameter `t` into ambient coordinates
`x` in place.
"""
function ambient_coordinates!(
        x::AbstractVector{ComplexF64}, H::IntrinsicSubspaceHomotopy,
        u::AbstractVector{ComplexF64}, t::ComplexF64,
    )::Nothing
    offset_at_t!(H, t)
    if isone(t)
        LA.mul!(x, H.path.γ1, u)
    elseif iszero(t)
        LA.mul!(x, H.path.Q_cos, u)
    else
        LA.mul!(x, γ!(H, t), u)
    end
    x .+= H.offset
    return nothing
end

# Column-major matvec kernels avoiding LinearAlgebra wrapper/unalias allocations on
# FixedSizeArray vectors and TaylorVector row slices.
@inline function mul_matvec!(
        y::AbstractVector{ComplexF64}, A::Matrix{ComplexF64},
        x::AbstractVector{ComplexF64},
    )::Nothing
    m, n = size(A)
    @boundscheck (length(y) == m && length(x) == n) || throw(DimensionMismatch())
    @inbounds for i in 1:m
        y[i] = zero(ComplexF64)
    end
    @inbounds for j in 1:n
        xj = x[j]
        for i in 1:m
            y[i] = muladd(A[i, j], xj, y[i])
        end
    end
    return nothing
end

@inline function mul_matvec_add!(
        y::AbstractVector{ComplexF64}, A::Matrix{ComplexF64},
        x::AbstractVector{ComplexF64},
    )::Nothing
    m, n = size(A)
    @boundscheck (length(y) == m && length(x) == n) || throw(DimensionMismatch())
    @inbounds for j in 1:n
        xj = x[j]
        for i in 1:m
            y[i] = muladd(A[i, j], xj, y[i])
        end
    end
    return nothing
end

@inline function mul_tmatvec!(
        y::AbstractVector{ComplexF64}, A::Matrix{ComplexF64},
        x::AbstractVector{ComplexF64},
    )::Nothing
    m, n = size(A)
    @boundscheck (length(y) == n && length(x) == m) || throw(DimensionMismatch())
    @inbounds for j in 1:n
        acc = zero(ComplexF64)
        for i in 1:m
            acc = muladd(A[i, j], x[i], acc)
        end
        y[j] = acc
    end
    return nothing
end

@inline function mul_tmatvec_add!(
        y::AbstractVector{ComplexF64}, A::Matrix{ComplexF64},
        x::AbstractVector{ComplexF64},
    )::Nothing
    m, n = size(A)
    @boundscheck (length(y) == n && length(x) == m) || throw(DimensionMismatch())
    @inbounds for j in 1:n
        acc = y[j]
        for i in 1:m
            acc = muladd(A[i, j], x[i], acc)
        end
        y[j] = acc
    end
    return nothing
end

@inline function add_vec!(
        dst::AbstractVector{ComplexF64}, src::AbstractVector{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(dst, src)
        dst[i] += src[i]
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, H::IntrinsicSubspaceHomotopy,
        v::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    mul_matvec!(H.x, γ, v)
    offset_at_t!(H, t)
    add_vec!(H.x, H.offset)
    evaluate!(u, H.system, H.x, EMPTY_PARAMS)
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::IntrinsicSubspaceHomotopy,
        v::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    offset_at_t!(H, t)
    n, k = size(γ)
    @inbounds for i in 1:n
        acc = ComplexDF64(H.offset[i])
        for j in 1:k
            acc += γ[i, j] * v[j]
        end
        H.x_high[i] = acc
    end
    evaluate!(u, H.system, H.x_high, EMPTY_PARAMS)
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::IntrinsicSubspaceHomotopy, v::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    mul_matvec!(H.x, γ, v)
    offset_at_t!(H, t)
    add_vec!(H.x, H.offset)
    evaluate_and_jacobian!(u, H.J, H.system, H.x, EMPTY_PARAMS)
    LA.mul!(U, H.J, γ)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::IntrinsicSubspaceHomotopy,
        v::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    γ̇ = γ̇!(H, t)

    mul_matvec!(H.x, γ, v)
    mul_matvec!(H.ẋ, γ̇, v)

    offset_at_t!(H, t)
    add_vec!(H.x, H.offset)
    add_vec!(H.ẋ, H.a_minus_b)

    evaluate_and_jacobian!(u, H.J, H.system, H.x, EMPTY_PARAMS)
    LA.mul!(u, H.J, H.ẋ)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::IntrinsicSubspaceHomotopy,
        tv::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    γ, γ¹, γ², _ = taylor_γ!(H, t)
    x, x¹, x² = vectors(H.tx2)
    v, v¹, _ = vectors(tv)

    mul_matvec!(x, γ, v)
    mul_matvec!(x¹, γ¹, v)
    offset_at_t!(H, t)
    add_vec!(x, H.offset)
    add_vec!(x¹, H.a_minus_b)
    mul_matvec_add!(x¹, γ, v¹)
    mul_matvec!(x², γ², v)
    mul_matvec_add!(x², γ¹, v¹)
    # No γ v² term: the caller zeroes the highest-order row of tv.

    taylor!(u, Val(2), H.system, H.tx2, EMPTY_PARAMS)
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::IntrinsicSubspaceHomotopy,
        tv::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    γ, γ¹, γ², γ³ = taylor_γ!(H, t)
    x, x¹, x², x³ = vectors(H.tx3)
    v, v¹, v², _ = vectors(tv)

    mul_matvec!(x, γ, v)
    mul_matvec!(x¹, γ¹, v)
    offset_at_t!(H, t)
    add_vec!(x, H.offset)
    add_vec!(x¹, H.a_minus_b)
    mul_matvec_add!(x¹, γ, v¹)
    mul_matvec!(x², γ², v)
    mul_matvec_add!(x², γ¹, v¹)
    mul_matvec_add!(x², γ, v²)
    mul_matvec!(x³, γ³, v)
    mul_matvec_add!(x³, γ², v¹)
    mul_matvec_add!(x³, γ¹, v²)
    # No γ v³ term: the caller zeroes the highest-order row of tv.

    taylor!(u, Val(3), H.system, H.tx3, EMPTY_PARAMS)
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, H::ExtrinsicSubspaceHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    offset_at_t!(H, t)
    n, k = size(γ)

    evaluate!(u, H.system, x, EMPTY_PARAMS)
    m = size(H.system)[1]
    @inbounds for i in 1:k
        acc = -H.offset[i]
        for j in 1:n
            acc = muladd(γ[j, i], x[j], acc)
        end
        u[m + i] = acc
    end
    return nothing
end

function evaluate!(
        u::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}}, H::ExtrinsicSubspaceHomotopy,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    offset_at_t!(H, t)
    n, k = size(γ)

    evaluate!(u, H.system, x, EMPTY_PARAMS)
    m = size(H.system)[1]
    @inbounds for i in 1:k
        acc = -ComplexDF64(H.offset[i])
        for j in 1:n
            acc += γ[j, i] * x[j]
        end
        u[m + i] = eltype(u)(acc)
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        H::ExtrinsicSubspaceHomotopy, x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ = γ!(H, t)
    offset_at_t!(H, t)
    n, k = size(γ)

    evaluate_and_jacobian!(u, U, H.system, x, EMPTY_PARAMS)
    m = size(H.system)[1]
    @inbounds for i in 1:k
        acc = -H.offset[i]
        for j in 1:n
            acc = muladd(γ[j, i], x[j], acc)
        end
        u[m + i] = acc
    end
    @inbounds for j in 1:n, i in 1:k
        U[m + i, j] = γ[j, i]
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::ExtrinsicSubspaceHomotopy,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    γ̇ = γ̇!(H, t)
    m = size(H.system)[1]
    k = size(γ̇, 2)

    mul_tmatvec!(H.L, γ̇, x)
    offset_at_t!(H, t)
    @inbounds for i in 1:m
        u[i] = zero(ComplexF64)
    end
    @inbounds for i in 1:k
        u[m + i] = H.L[i] - H.a_minus_b[i]
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, H::ExtrinsicSubspaceHomotopy,
        tv::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    γ, γ¹, γ², _ = taylor_γ!(H, t)
    v, v¹, _ = vectors(tv)

    # No γ' v² term: the caller zeroes the highest-order row of tv.
    mul_tmatvec!(H.L, γ¹, v¹)
    mul_tmatvec_add!(H.L, γ², v)

    taylor!(u, Val(2), H.system, tv, EMPTY_PARAMS)
    m = size(H.system)[1]
    k = size(γ, 2)
    @inbounds for i in 1:k
        u[m + i] = H.L[i]
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, H::ExtrinsicSubspaceHomotopy,
        tv::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    γ, γ¹, γ², γ³ = taylor_γ!(H, t)
    v, v¹, v², _ = vectors(tv)

    # No γ' v³ term: the caller zeroes the highest-order row of tv.
    mul_tmatvec!(H.L, γ¹, v²)
    mul_tmatvec_add!(H.L, γ², v¹)
    mul_tmatvec_add!(H.L, γ³, v)

    taylor!(u, Val(3), H.system, tv, EMPTY_PARAMS)
    m = size(H.system)[1]
    k = size(γ, 2)
    @inbounds for i in 1:k
        u[m + i] = H.L[i]
    end
    return nothing
end
