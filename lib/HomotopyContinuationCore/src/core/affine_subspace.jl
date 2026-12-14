const LKK19_REFERENCE = """Lim, Lek-Heng, Ken Sze-Wai Wong, and Ke Ye. "Numerical algorithms on the affine Grassmannian." SIAM Journal on Matrix Analysis and Applications 40.2 (2019): 371-393"""

abstract type AbstractSubspace{T <: Number} end

"""
    ExtrinsicDescription(A, b)

Extrinsic description of an ``m``-dimensional (affine) linear subspace ``L`` in
``n``-dimensional space. That is ``L = \\{ x | A x = b \\}``. Note that
internally `A` and `b` are stored such that the rows of `A` are orthonormal.
"""
struct ExtrinsicDescription{T <: Number}
    A::Matrix{T}
    b::Vector{T}

    function ExtrinsicDescription(
            A::Matrix{T},
            b::Vector{T};
            orthonormal::Bool = false,
        )::ExtrinsicDescription{T} where {T <: Number}
        if orthonormal
            return new{T}(A, b)
        end
        (all(isfinite, A) && all(isfinite, b)) ||
            throw(ArgumentError("Affine subspace equations must be finite."))
        size(A, 1) == 0 && return new{T}(A, b)
        svd = LA.svd(A)
        (!iszero(svd.S[1]) && svd.S[end] > svd.S[1] * eps(real(float(T))) * max(size(A)...)) ||
            throw(ArgumentError("Extrinsic matrix A must have full row rank."))
        return new{T}(svd.Vt, (inv.(svd.S) .* (svd.U' * b)))
    end
end
(A::ExtrinsicDescription)(x::AbstractVector) = A.A * x - A.b

function all_entries_zero(b::AbstractVector)::Bool
    for i in eachindex(b)
        iszero(b[i]) || return false
    end
    return true
end

function all_equal(A::AbstractArray, B::AbstractArray)::Bool
    axes(A) == axes(B) || return false
    for i in eachindex(A, B)
        A[i] == B[i] || return false
    end
    return true
end

Base.convert(::Type{ExtrinsicDescription{T}}, A::ExtrinsicDescription{T}) where {T <: Number} = A
function Base.convert(
        ::Type{ExtrinsicDescription{T}}, A::ExtrinsicDescription{S},
    )::ExtrinsicDescription{T} where {T <: Number, S <: Number}
    return ExtrinsicDescription(
        convert(Matrix{T}, A.A),
        convert(Vector{T}, A.b);
        orthonormal = true,
    )
end

"""
    dim(A::ExtrinsicDescription)

Dimension of the (affine) linear subspace `A`.
"""
dim(A::ExtrinsicDescription) = size(A.A, 2) - size(A.A, 1)

"""
    codim(A::ExtrinsicDescription)

Codimension of the (affine) linear subspace `A`.
"""
codim(A::ExtrinsicDescription) = size(A.A, 1)

Base.:(==)(A::ExtrinsicDescription, B::ExtrinsicDescription)::Bool =
    all_equal(A.A, B.A) && all_equal(A.b, B.b)
function Base.copy!(A::ExtrinsicDescription, B::ExtrinsicDescription)
    copy!(A.A, B.A)
    copy!(A.b, B.b)
    return A
end
Base.copy(A::ExtrinsicDescription{T}) where {T} =
    ExtrinsicDescription(copy(A.A), copy(A.b); orthonormal = true)

function Base.show(io::IO, A::ExtrinsicDescription{T}) where {T}
    println(io, "ExtrinsicDescription{$T}:")
    println(io, "A:")
    show(io, A.A)
    println(io, "\nb:")
    show(io, A.b)
    return
end

Base.broadcastable(A::ExtrinsicDescription) = Ref(A)

"""
    IntrinsicDescription(A, b)

Intrinsic description of an ``m``-dimensional (affine) linear subspace ``L`` in
``n``-dimensional space. That is ``L = \\{ A u + b \\}``. Here, ``A`` and ``b``
are in orthogonal coordinates: the columns of ``A`` are orthonormal and
``A' b = 0``.
"""
struct IntrinsicDescription{T <: Number}
    A::Matrix{T}
    b::Vector{T}
    # stiefel coordinates for A
    X::Matrix{T}
    # stiefel coordinates for [A b]
    Y::Matrix{T}
end
function IntrinsicDescription(A::Matrix{T}, b::Vector{T}; orthonormal::Bool = false) where {T <: Number}
    X = orthonormal ? copy(A) : stiefel_coordinates_intrinsic(A)
    Y = stiefel_coordinates_intrinsic(X, b)
    return IntrinsicDescription{T}(A, b, X, Y)
end

Base.convert(::Type{IntrinsicDescription{T}}, A::IntrinsicDescription{T}) where {T <: Number} = A
function Base.convert(
        ::Type{IntrinsicDescription{T}}, A::IntrinsicDescription{S},
    )::IntrinsicDescription{T} where {T <: Number, S <: Number}
    return IntrinsicDescription{T}(
        convert(Matrix{T}, A.A),
        convert(Vector{T}, A.b),
        convert(Matrix{T}, A.X),
        convert(Matrix{T}, A.Y),
    )
end

(A::IntrinsicDescription)(u::AbstractVector) = A.A * u + A.b

function stiefel_coordinates_intrinsic(A::Matrix{T})::Matrix{T} where {T}
    SVD = LA.svd(A)
    return SVD.U
end
function stiefel_coordinates_intrinsic!(X::Matrix{T}, A::Matrix{T})::Matrix{T} where {T}
    X .= A
    SVD = LA.svd!(X)
    X .= SVD.U
    return X
end
function stiefel_coordinates_intrinsic(X::Matrix{T}, b::Vector{T})::Matrix{T} where {T}
    n, k = size(X)
    Y = Matrix{T}(undef, n + 1, k + 1)
    stiefel_coordinates_intrinsic!(Y, X, b)
    return Y
end

# `X` has orthonormal columns (`X' * X = I`), so projecting `[b; 1]` orthogonal to `[X; 0]`
# produces an exact orthonormal Stiefel basis for `span([X b; 0 1])` without an `(n+1)×(k+1)` SVD.
function stiefel_coordinates_intrinsic!(Y::Matrix{T}, X::Matrix{T}, b::Vector{T})::Matrix{T} where {T}
    n, k = size(X)
    fill!(Y, zero(T))
    @inbounds for j in 1:k, i in 1:n
        Y[i, j] = X[i, j]
    end
    @inbounds for i in 1:n
        Y[i, k + 1] = b[i]
    end
    col = @view(Y[1:n, k + 1])
    norm_before = k > 0 ? LA.norm(col) : zero(real(T))
    @inbounds for j in 1:k
        dot = zero(T)
        for i in 1:n
            dot = muladd(conj(X[i, j]), Y[i, k + 1], dot)
        end
        if !iszero(dot)
            for i in 1:n
                Y[i, k + 1] -= X[i, j] * dot
            end
        end
    end
    norm_after = LA.norm(col)
    if k > 0 && norm_after < real(T)(0.7) * norm_before
        @inbounds for j in 1:k
            dot = zero(T)
            for i in 1:n
                dot = muladd(conj(X[i, j]), Y[i, k + 1], dot)
            end
            if !iszero(dot)
                for i in 1:n
                    Y[i, k + 1] -= X[i, j] * dot
                end
            end
        end
        norm_after = LA.norm(col)
    end
    γ = hypot(one(real(T)), norm_after)
    inv_γ = inv(γ)
    @inbounds for i in 1:n
        Y[i, k + 1] *= inv_γ
    end
    @inbounds Y[n + 1, k + 1] = inv_γ
    return Y
end

"""
    dim(A::IntrinsicDescription)

Dimension of the (affine) linear subspace `A`.
"""
dim(I::IntrinsicDescription) = size(I.A, 2)

"""
    codim(A::IntrinsicDescription)

Codimension of the (affine) linear subspace `A`.
"""
codim(I::IntrinsicDescription) = size(I.A, 1) - size(I.A, 2)

function Base.:(==)(A::IntrinsicDescription, B::IntrinsicDescription)::Bool
    return all_equal(A.A, B.A) && all_equal(A.b, B.b) && all_equal(A.Y, B.Y)
end

function Base.show(io::IO, A::IntrinsicDescription{T}) where {T}
    println(io, "IntrinsicDescription{$T}:")
    println(io, "A:")
    show(io, A.A)
    println(io, "\nb:")
    show(io, A.b)
    return
end

function Base.copy!(A::IntrinsicDescription, B::IntrinsicDescription)
    copy!(A.A, B.A)
    copy!(A.b, B.b)
    copy!(A.X, B.X)
    copy!(A.Y, B.Y)
    return A
end
Base.copy(A::IntrinsicDescription{T}) where {T} =
    IntrinsicDescription(copy(A.A), copy(A.b), copy(A.X), copy(A.Y))

Base.broadcastable(A::IntrinsicDescription) = Ref(A)

IntrinsicDescription(E::ExtrinsicDescription{T}) where {T} =
    solution_space(E.A, E.b; orthonormal = true)

is_blas_float(::Type)::Bool = false
is_blas_float(::Type{Float32})::Bool = true
is_blas_float(::Type{Float64})::Bool = true
is_blas_float(::Type{ComplexF32})::Bool = true
is_blas_float(::Type{ComplexF64})::Bool = true

# Householder QR gives an orthonormal kernel basis and the minimum-norm offset when
# `M` has full row rank, avoiding a full n×n SVD. Falls back to SVD if near-singular.
function solution_space(M::Matrix{T}, c::Vector{T}; orthonormal::Bool = false)::IntrinsicDescription{T} where {T}
    m, n = size(M)
    if m == 0
        I_n = Matrix{T}(LA.I, n, n)
        return IntrinsicDescription{T}(I_n, zeros(T, n), copy(I_n), Matrix{T}(LA.I, n + 1, n + 1))
    end
    if is_blas_float(T)
        F = LA.qr!(Matrix{T}(M'))
        use_qr = orthonormal
        if !use_qr
            R = LA.UpperTriangular(@view F.factors[1:m, 1:m])
            cond_r = LA.cond(R, 1)
            use_qr = isfinite(cond_r) && cond_r * sqrt(eps(real(T))) < one(real(T))
        end
        if use_qr
            A = zeros(T, (n, n - m))
            @inbounds for j in 1:(n - m)
                A[m + j, j] = one(T)
            end
            LA.lmul!(F.Q, A)
            b = if all_entries_zero(c)
                zeros(T, (n,))
            elseif orthonormal
                M' * c
            else
                R = LA.UpperTriangular(@view F.factors[1:m, 1:m])
                eb = copy(c)
                LA.ldiv!(R', eb)
                y = zeros(T, (n,))
                copyto!(@view(y[1:m]), eb)
                LA.lmul!(F.Q, y)
                y
            end
            return IntrinsicDescription(A, b; orthonormal = true)
        end
    end
    svd = LA.svd(M; full = true)
    A = Matrix((@view svd.Vt[(m + 1):end, :])')
    b = if all_entries_zero(c)
        zeros(eltype(c), size(A, 1))
    elseif orthonormal
        M' * c
    else
        svd \ c
    end
    return IntrinsicDescription(A, b; orthonormal = true)
end

function ExtrinsicDescription(I::IntrinsicDescription{T})::ExtrinsicDescription{T} where {T}
    n_rows, k = size(I.A)
    if is_blas_float(T)
        if k == 0
            A = Matrix{T}(LA.I, n_rows, n_rows)
        else
            F = LA.qr!(copy(I.X))
            Q_perp = zeros(T, (n_rows, n_rows - k))
            @inbounds for j in 1:(n_rows - k)
                Q_perp[k + j, j] = one(T)
            end
            LA.lmul!(F.Q, Q_perp)
            A = Matrix(Q_perp')
        end
    else
        svd = LA.svd(I.A; full = true)
        A = Matrix((@view svd.U[:, (k + 1):end])')
    end
    b = if all_entries_zero(I.b)
        zeros(eltype(A), size(A, 1))
    else
        A * I.b
    end
    return ExtrinsicDescription(A, b; orthonormal = true)
end

"""
    AffineSubspace(A, b)

An ``m``-dimensional (affine) linear subspace ``L`` in ``n``-dimensional space
given by the extrinsic description ``L = \\{ x | A x = b \\}``.

An `AffineSubspace` always holds both its [`extrinsic`](@ref) description, see
[`ExtrinsicDescription`](@ref), and its [`intrinsic`](@ref) description, see
[`IntrinsicDescription`](@ref). It is evaluated in either coordinates of
[`SubspaceCoords`](@ref): `L(x)` and `L(x, SubspaceCoords.EXTRINSIC)` give
`A x - b`, and `L(u, SubspaceCoords.INTRINSIC)` gives the point of `L` with
intrinsic coordinates `u`. [`coord_change`](@ref) converts between them.
"""
struct AffineSubspace{T <: Number} <: AbstractSubspace{T}
    extrinsic::ExtrinsicDescription{T}
    intrinsic::IntrinsicDescription{T}
end

AffineSubspace(I::IntrinsicDescription{T}) where {T} =
    AffineSubspace{T}(ExtrinsicDescription(I), I)
AffineSubspace(E::ExtrinsicDescription{T}) where {T} =
    AffineSubspace{T}(E, IntrinsicDescription(E))

function AffineSubspace(
        A::AbstractMatrix{T},
        b::AbstractVector{T} = zeros(eltype(A), size(A, 1)),
    ) where {T}
    size(A, 1) == length(b) || throw(ArgumentError("Size of A and b not compatible."))
    0 <= size(A, 1) <= size(A, 2) || throw(
        ArgumentError(
            "Affine subspace has to be given in extrinsic coordinates, i.e., by A x = b.",
        ),
    )

    (all(isfinite, A) && all(isfinite, b)) ||
        throw(ArgumentError("Affine subspace equations must be finite."))

    F = float(T)
    m, n = size(A)
    if m == 0
        E = ExtrinsicDescription(Matrix{F}(undef, 0, n), F[]; orthonormal = true)
        I_n = Matrix{F}(LA.I, n, n)
        I_desc = IntrinsicDescription{F}(I_n, zeros(F, n), copy(I_n), Matrix{F}(LA.I, n + 1, n + 1))
        return AffineSubspace{F}(E, I_desc)
    end
    b_F = Vector{F}(b)
    if is_blas_float(F)
        qr_fac = LA.qr!(Matrix{F}(A'))
        R = LA.UpperTriangular(@view qr_fac.factors[1:m, 1:m])
        c = LA.cond(R, 1)
        if isfinite(c) && c * sqrt(eps(real(F))) < one(real(F))
            E_b = copy(b_F)
            LA.ldiv!(R', E_b)
            Q = Matrix{F}(LA.I, n, n)
            LA.lmul!(qr_fac.Q, Q)
            E_A = Matrix((@view Q[:, 1:m])')
            I_A = Matrix(@view Q[:, (m + 1):n])
            I_b = all_entries_zero(E_b) ? zeros(F, n) : (E_A' * E_b)
            E = ExtrinsicDescription(E_A, E_b; orthonormal = true)
            I_desc = IntrinsicDescription(I_A, I_b; orthonormal = true)
            return AffineSubspace{F}(E, I_desc)
        end
    end
    svd = LA.svd(Matrix{F}(A); full = true)
    (!iszero(svd.S[1]) && svd.S[end] > svd.S[1] * eps(real(F)) * max(m, n)) ||
        throw(ArgumentError("Extrinsic matrix A must have full row rank."))
    E_A = Matrix(@view svd.Vt[1:m, :])
    E_b = inv.(svd.S) .* (svd.U' * b_F)
    E = ExtrinsicDescription(E_A, E_b; orthonormal = true)
    I_A = Matrix((@view svd.Vt[(m + 1):end, :])')
    I_b = all_entries_zero(E_b) ? zeros(F, n) : (E_A' * E_b)
    I_desc = IntrinsicDescription(I_A, I_b; orthonormal = true)
    return AffineSubspace{F}(E, I_desc)
end

Base.convert(::Type{AffineSubspace{T}}, A::AffineSubspace{T}) where {T <: Number} = A
function Base.convert(
        ::Type{AffineSubspace{T}}, A::AffineSubspace{S},
    )::AffineSubspace{T} where {T <: Number, S <: Number}
    return AffineSubspace{T}(
        convert(ExtrinsicDescription{T}, A.extrinsic),
        convert(IntrinsicDescription{T}, A.intrinsic),
    )
end

Base.broadcastable(A::AffineSubspace) = Ref(A)

"""
    dim(A::AffineSubspace)

Dimension of the (affine) linear subspace `A`.
"""
dim(A::AffineSubspace) = dim(A.intrinsic)

"""
    codim(A::AffineSubspace)

Codimension of the (affine) linear subspace `A`.
"""
codim(A::AffineSubspace) = codim(A.intrinsic)

default_intrinsic(A::AffineSubspace)::Bool = dim(A) <= codim(A)

"""
    SubspaceCoords.AUTO
    SubspaceCoords.INTRINSIC
    SubspaceCoords.EXTRINSIC

Coordinates on an [`AffineSubspace`](@ref) `L`. Intrinsic coordinates `u` have
`dim(L)` entries and describe the point `A u + b` of the intrinsic description;
extrinsic coordinates are points of the ambient space. Evaluating a subspace and
[`coord_change`](@ref) take `INTRINSIC` or `EXTRINSIC`. A subspace homotopy also
takes `AUTO`, which picks intrinsic when `dim(L) <= codim(L)`, the cheaper of
the two.
"""
@enumx SubspaceCoords::Int8 begin
    AUTO
    INTRINSIC
    EXTRINSIC
end

# The choice is made against the start subspace, which the algorithm struct does
# not know, so `AUTO` is resolved here rather than at construction.
function resolved_coords(coords::SubspaceCoords.T, L::AffineSubspace)::SubspaceCoords.T
    coords == SubspaceCoords.AUTO || return coords
    return default_intrinsic(L) ? SubspaceCoords.INTRINSIC : SubspaceCoords.EXTRINSIC
end

"""
    ambient_dim(A::AffineSubspace)

Dimension of the ambient space of the (affine) linear subspace `A`.
"""
ambient_dim(A::AffineSubspace) = dim(A) + codim(A)

"""
    is_linear(L::AffineSubspace)

Returns `true` if the space is a proper linear subspace, i.e., described by
``L = \\{ x | Ax = 0 \\}``.
"""
is_linear(A::AffineSubspace)::Bool = all_entries_zero(extrinsic(A).b)

function Base.show(io::IO, A::AffineSubspace{T}) where {T}
    if is_linear(A)
        println(io, "$(dim(A))-dim. linear subspace {x | Ax=0} with eltype $T:")
        println(io, "A:")
        show(io, A.extrinsic.A)
    else
        println(io, "$(dim(A))-dim. affine linear subspace {x | Ax=b} with eltype $T:")
        println(io, "A:")
        show(io, A.extrinsic.A)
        println(io, "\nb:")
        show(io, A.extrinsic.b)
    end
    return
end

"""
    intrinsic(A::AffineSubspace)

Obtain the intrinsic description of `A`, see also [`IntrinsicDescription`](@ref).
"""
intrinsic(A::AffineSubspace) = A.intrinsic

"""
    extrinsic(A::AffineSubspace)

Obtain the extrinsic description of `A`, see also [`ExtrinsicDescription`](@ref).
"""
extrinsic(A::AffineSubspace) = A.extrinsic

function Base.copy!(A::AffineSubspace, B::AffineSubspace)
    copy!(A.intrinsic, B.intrinsic)
    copy!(A.extrinsic, B.extrinsic)
    return A
end
Base.copy(A::AffineSubspace) = AffineSubspace(copy(A.extrinsic), copy(A.intrinsic))

function Base.:(==)(A::AffineSubspace, B::AffineSubspace)::Bool
    return intrinsic(A) == intrinsic(B) && extrinsic(A) == extrinsic(B)
end
Base.isequal(A::AffineSubspace, B::AffineSubspace) = A === B

function (A::AffineSubspace)(
        x::AbstractVector, coords::SubspaceCoords.T = SubspaceCoords.EXTRINSIC,
    )
    coords == SubspaceCoords.INTRINSIC && return intrinsic(A)(x)
    coords == SubspaceCoords.EXTRINSIC && return extrinsic(A)(x)
    throw(ArgumentError(auto_coords_message("evaluating a subspace")))
end

auto_coords_message(what::String)::String =
    "$what needs `SubspaceCoords.INTRINSIC` or `SubspaceCoords.EXTRINSIC`, not `SubspaceCoords.AUTO`"

struct Unspecified end

subspace_dim(dim::Integer, ::Unspecified, n::Int)::Int =
    0 <= dim <= n ? Int(dim) :
    throw(ArgumentError("`dim` has to be between 0 and $n, got $dim."))
subspace_dim(::Unspecified, codim::Integer, n::Int)::Int =
    0 <= codim <= n ? n - Int(codim) :
    throw(ArgumentError("`codim` has to be between 0 and $n, got $codim."))
subspace_dim(::Unspecified, ::Unspecified, ::Int)::Int =
    throw(ArgumentError("Neither `dim` nor `codim` specified; give exactly one."))
subspace_dim(::Integer, ::Integer, ::Int)::Int =
    throw(ArgumentError("Both `dim` and `codim` specified; give exactly one."))
subspace_dim(dim, codim, ::Int)::Int = throw(
    ArgumentError("`dim` and `codim` take an integer, got $(typeof(dim)) and $(typeof(codim))."),
)

ambient_dimension(n::Integer)::Int =
    n >= 0 ? Int(n) : throw(ArgumentError("The ambient dimension has to be non-negative, got $n."))
ambient_dimension(vars::AbstractVector{<:MP.AbstractVariable})::Int = length(vars)
ambient_dimension(vars::AbstractVector{Expression})::Int = length(vars)
ambient_dimension(n)::Int = throw(
    ArgumentError(
        "The ambient space is given by its dimension or by its variables, got $(typeof(n)). " *
            "Pass a point as `through = x`.",
    ),
)

"""
    rand_subspace([T::Type], n; dim | codim, linear = false, through, seed)
    rand_subspace(rng::AbstractRNG, [T::Type], n; dim | codim, linear = false, through)

Generate a random [`AffineSubspace`](@ref) of dimension `dim` or codimension
`codim` (exactly one of them) in an ambient space of dimension `n`. `n` is an
integer or a vector of variables, whose length is the ambient dimension. The
subspace is affine unless `linear = true`, in which case it passes through the
origin. The matrix `A` of the extrinsic description is drawn independently from
a normal distribution using `randn`.

With `through = x` the subspace contains the point `x`, a vector of length `n`;
when also `linear`, it contains the whole line through `x` and the origin.

The element type `T` defaults to `ComplexF64`, or to the float type of `x`
when a point is given; pass `Float64` for a real extrinsic description.

Every draw descends from `seed`, an integer in `0:typemax(UInt32)` drawn from the
system's entropy when not given, so the same `seed` gives the same subspace. A
random number generator `rng` as the first argument is drawn from instead. The
global random number generator is never used.
"""
function rand_subspace(
        rng::Random.AbstractRNG, ::Type{T}, n;
        dim = Unspecified(),
        codim = Unspecified(),
        linear::Bool = false,
        through = Unspecified(),
    )::AffineSubspace{T} where {T}
    N = ambient_dimension(n)
    k = subspace_dim(dim, codim, N)
    return random_subspace(rng, T, N, k, linear, through)
end
rand_subspace(
    rng::Random.AbstractRNG, n;
    dim = Unspecified(), codim = Unspecified(), linear::Bool = false,
    through = Unspecified(),
) = rand_subspace_through(rng, n, dim, codim, linear, through)

rand_subspace_through(rng::Random.AbstractRNG, n, dim, codim, linear::Bool, ::Unspecified) =
    rand_subspace(rng, ComplexF64, n; dim = dim, codim = codim, linear = linear)
rand_subspace_through(
    rng::Random.AbstractRNG, n, dim, codim, linear::Bool, x::AbstractVector{S},
) where {S} = rand_subspace(
    rng, float(S), n; dim = dim, codim = codim, linear = linear, through = x,
)
rand_subspace(
    ::Type{T}, n;
    dim = Unspecified(), codim = Unspecified(), linear::Bool = false,
    through = Unspecified(), seed::Integer = random_seed(),
) where {T} = rand_subspace(
    Random.MersenneTwister(checked_seed(seed)), T, n;
    dim = dim, codim = codim, linear = linear, through = through,
)
rand_subspace(
    n;
    dim = Unspecified(), codim = Unspecified(), linear::Bool = false,
    through = Unspecified(), seed::Integer = random_seed(),
) = rand_subspace(
    Random.MersenneTwister(checked_seed(seed)), n;
    dim = dim, codim = codim, linear = linear, through = through,
)

function random_subspace(
        rng::Random.AbstractRNG, ::Type{T}, n::Int, k::Int, linear::Bool,
        ::Unspecified,
    )::AffineSubspace{T} where {T}
    A = randn(rng, T, n - k, n)
    return linear ? AffineSubspace(A) : AffineSubspace(A, randn(rng, T, n - k))
end

# Project the rows of `A` onto the orthogonal complement of `x̂ = x / ‖x‖`;
# normalizing first keeps the projection finite for any representable `x`.
function project_rows_orthogonal!(A::AbstractMatrix{T}, x::AbstractVector{<:Number})::Nothing where {T}
    ν = LA.norm(x)
    iszero(ν) && return nothing
    xhat = Vector{T}(undef, length(x))
    @inbounds for j in eachindex(x)
        xhat[j] = T(x[j] / ν)
    end
    α = Vector{T}(undef, size(A, 1))
    LA.mul!(α, A, xhat)
    LA.mul!(A, α, xhat', -one(T), one(T))
    return nothing
end

function random_subspace(
        rng::Random.AbstractRNG, ::Type{T}, n::Int, k::Int, linear::Bool,
        x::AbstractVector{<:Number},
    )::AffineSubspace{T} where {T}
    length(x) == n || throw(
        ArgumentError("`through` has $(length(x)) entries but the ambient dimension is $n."),
    )
    if linear && k == 0 && !all(iszero, x)
        throw(
            ArgumentError(
                "A zero-dimensional linear subspace is {0} and cannot contain a nonzero point.",
            ),
        )
    end
    A = randn(rng, T, n - k, n)
    if linear
        project_rows_orthogonal!(A, x)
        return AffineSubspace(A)
    end
    return AffineSubspace(A, Vector{T}(A * x))
end

random_subspace(
    ::Random.AbstractRNG, ::Type, ::Int, ::Int, ::Bool, x,
) = throw(ArgumentError("`through` takes a point, a vector of numbers, got $(typeof(x))."))

"""
    rand_subspace!(A::AbstractMatrix, b::AbstractVector; linear = false, through, seed)

Redraw a random [`AffineSubspace`](@ref) into the given extrinsic description
buffers `A` and `b`, whose sizes fix the codimension, and return it. `b` is
zeroed when `linear`.

With `through = x` the subspace contains the point `x`. When also `linear`, the
rows of `A` are projected off `x`, so the subspace contains the whole line
through `x` and the origin.

Every draw descends from `seed`, as for [`rand_subspace`](@ref).

The returned subspace holds copies of `A` and `b`, so redrawing into the same
buffers does not disturb a subspace handed out earlier.
"""
function rand_subspace!(
        A::AbstractMatrix, b::AbstractVector;
        linear::Bool = false, through = Unspecified(), seed::Integer = random_seed(),
    )
    size(A, 1) == length(b) ||
        throw(ArgumentError("`A` has $(size(A, 1)) rows but `b` has $(length(b))."))
    rng = Random.MersenneTwister(checked_seed(seed))
    return redraw_subspace!(rng, A, b, linear, through)
end

function redraw_subspace!(
        rng::Random.AbstractRNG, A::AbstractMatrix, b::AbstractVector, linear::Bool,
        ::Unspecified,
    )
    Random.randn!(rng, A)
    linear ? fill!(b, zero(eltype(b))) : Random.randn!(rng, b)
    return AffineSubspace(Matrix(A), Vector(b))
end

function redraw_subspace!(
        rng::Random.AbstractRNG, A::AbstractMatrix, b::AbstractVector, linear::Bool,
        x::AbstractVector{<:Number},
    )
    size(A, 2) == length(x) || throw(
        ArgumentError("`A` has $(size(A, 2)) columns but `x` has $(length(x)) entries."),
    )
    Random.randn!(rng, A)
    if !linear
        LA.mul!(b, A, x)
    else
        fill!(b, zero(eltype(b)))
        project_rows_orthogonal!(A, x)
    end
    return AffineSubspace(Matrix(A), Vector(b))
end

redraw_subspace!(
    ::Random.AbstractRNG, ::AbstractMatrix, ::AbstractVector, ::Bool, x,
) = throw(ArgumentError("`through` takes a point, a vector of numbers, got $(typeof(x))."))

"""
    coord_change(A::AffineSubspace, from::SubspaceCoords.T, to::SubspaceCoords.T, p)

Given an (affine) linear subspace `A` and a point `p` in the coordinates `from`,
compute the point describing `p` in the coordinates `to`. Both are
`SubspaceCoords.INTRINSIC` or `SubspaceCoords.EXTRINSIC`; an extrinsic point off
`A` is mapped to the intrinsic coordinates of its orthogonal projection.
"""
function coord_change(
        A::AffineSubspace, from::SubspaceCoords.T, to::SubspaceCoords.T,
        x::AbstractVector,
    )
    (from == SubspaceCoords.AUTO || to == SubspaceCoords.AUTO) &&
        throw(ArgumentError(auto_coords_message("a coordinate change")))
    from == to && return x
    from == SubspaceCoords.INTRINSIC && return intrinsic(A)(x)
    return A.intrinsic.A' * (x - A.intrinsic.b)
end

"""
    geodesic_distance(V::AffineSubspace, W::AffineSubspace)

Compute the geodesic distance between `V = {A u + a}` and `W = {B u + b}` in
intrinsic form, following [^LKK19]: the norm of the principal angles between the
Stiefel coordinates of `[A a]` and `[B b]`. The offsets enter through these
coordinates, so a translate of `V` is at a positive distance from it.

[^LKK19]: $LKK19_REFERENCE.
"""
geodesic_distance(A::AffineSubspace, B::AffineSubspace) =
    geodesic_distance(A.intrinsic, B.intrinsic)
function geodesic_distance(A::IntrinsicDescription{T1}, B::IntrinsicDescription{T2}) where {T1 <: Number, T2 <: Number}
    # The columns of `(I - A A') B V` are orthogonal with norms `sin(θⱼ)`, keeping small
    # angles accurate so equal or nearly equal subspaces have distance near eps, not sqrt(eps).
    T = float(promote_type(T1, T2))
    AY, BY = A.Y, B.Y
    m, k = size(AY)
    AB = Matrix{T}(undef, k, k)
    LA.mul!(AB, AY', BY)
    _, Σ, V = LA.svd!(AB)
    MV = Matrix{T}(undef, m, k)
    LA.mul!(MV, BY, V)
    LA.mul!(AB, AY', MV)
    LA.mul!(MV, AY, AB, -one(T), one(T))
    acc = 0.0
    @inbounds for j in 1:k
        sinθ = LA.norm(@view(MV[:, j]))
        θ = atan(sinθ, Σ[j])
        acc = muladd(θ, θ, acc)
    end
    return sqrt(acc)
end

# The factors Q, Θ, U and V of Corollary 4.3 in LKK19 for the geodesic from `A`
# (parameter 0) to `B` (parameter 1).
grassmannian_svd(A::AffineSubspace, B::AffineSubspace) =
    grassmannian_svd(extrinsic(A), extrinsic(B))
grassmannian_svd(A::E1, B::E2) where {E1 <: ExtrinsicDescription, E2 <: ExtrinsicDescription} =
    grassmannian_svd(Matrix(transpose(A.A)), Matrix(transpose(B.A)))
grassmannian_svd(A::I1, B::I2) where {I1 <: IntrinsicDescription, I2 <: IntrinsicDescription} =
    grassmannian_svd(A.X, B.X)

grassmannian_svd_uv(A::E1, B::E2) where {E1 <: ExtrinsicDescription, E2 <: ExtrinsicDescription} =
    grassmannian_svd_uv(Matrix(transpose(A.A)), Matrix(transpose(B.A)))

function grassmannian_svd_uv(A::Matrix{T1}, B::Matrix{T2}) where {T1 <: Number, T2 <: Number}
    # Here A and B are assumed to be Stiefel matrices representing linear spaces.
    T = float(promote_type(T1, T2))
    n, k = size(A)
    # The columns of (I - A A') B V are orthogonal with norms sin(θⱼ), so pivoted QR gives
    # |R[i, i]| = sin(θ_{p[i]}) and `p` maps back to SVD order even for equal angles.
    AB = Matrix{T}(undef, k, k)
    LA.mul!(AB, A', B)
    U, Σ, V = LA.svd!(AB)
    MV = Matrix{T}(undef, n, k)
    LA.mul!(MV, B, V)
    ABV = Matrix{T}(undef, k, k)
    LA.mul!(ABV, A', MV)
    LA.mul!(MV, A, ABV, -one(T), one(T))
    F = LA.qr!(MV, LA.ColumnNorm())
    R_diag = Vector{T}(undef, k)
    @inbounds for i in 1:k
        R_diag[i] = F.factors[i, i]
    end
    Q = zeros(T, (n, k))
    @inbounds for j in 1:k
        Q[j, j] = one(T)
    end
    LA.lmul!(F.Q, Q)
    Q′ = similar(Q)
    Θ = Vector{Float64}(undef, k)
    @inbounds for (i, j) in enumerate(F.p)
        r = R_diag[i]
        sinθ = abs(r)
        phase = iszero(sinθ) ? one(r) : r / sinθ
        for l in 1:n
            Q′[l, j] = Q[l, i] * phase
        end
        # Near σⱼ = 1, acos(σⱼ) errs by O(√eps) and sin(θⱼ) by O(eps), so atan(sin, cos)
        # resolves small angles to working precision.
        Θ[j] = atan(sinθ, Σ[j])
    end

    return Q′, Θ, U, V
end

function grassmannian_svd(A::Matrix{T1}, B::Matrix{T2}) where {T1 <: Number, T2 <: Number}
    Q′, Θ, U, _ = grassmannian_svd_uv(A, B)
    return Q′, Θ, U
end

"""
    geodesic(V::AffineSubspace, W::AffineSubspace)

Returns the geodesic ``γ(t)`` connecting `V = {x | Ax = a}` and
`W = {x | Bx = b}`. `A` and `B` are interpolated in the Grassmannian using
Stiefel coordinates (Corollary 4.3 in [^LKK19]); `a` and `b` are interpolated
linearly.

Convention: `γ(1) == V` and `γ(0) == W` for BOTH the direction and the
offset, matching the homotopy convention where tracking runs from `t = 1`
(start) to `t = 0` (target).

[^LKK19]: $LKK19_REFERENCE
"""
geodesic(A::AffineSubspace, B::AffineSubspace) = geodesic(A.intrinsic, B.intrinsic)
function geodesic(A::IntrinsicDescription, B::IntrinsicDescription)
    # Direction from B (t = 0) to A (t = 1), offset t*a + (1-t)*b.
    Q, Θ, U = grassmannian_svd(B, A)
    BU = B.X * U
    n, k = size(BU)
    return t -> begin
        M = similar(BU)
        @inbounds for j in 1:k
            s, c = sincos(t * Θ[j])
            for i in 1:n
                M[i, j] = BU[i, j] * c + Q[i, j] * s
            end
        end
        AffineSubspace(
            IntrinsicDescription(
                M * U',
                t .* A.b + (1 - t) .* B.b;
                orthonormal = true,
            ),
        )
    end
end

"""
    translate(L::AffineSubspace, δb::AbstractVector)

The subspace `{x | A x = b + δb}` for `L = {x | A x = b}`: `L` moved by a vector
whose image under `A` is `δb`, with `codim(L)` entries. `L` is left unchanged;
the element type is promoted to hold `δb`.
"""
function translate(
        L::AffineSubspace{T₁},
        δb::AbstractVector{T₂},
    ) where {T₁, T₂ <: Number}
    length(δb) == codim(L) || throw(
        ArgumentError("`δb` has $(length(δb)) entries, expected `codim(L) = $(codim(L))`."),
    )
    T = promote_type(T₁, T₂)
    L′ = T === T₁ ? copy(L) : convert(AffineSubspace{T}, L)
    return translate!(L′, Vector{T}(δb))
end
function translate!(L::AffineSubspace, δb)
    ext = extrinsic(L)
    ext.b .+= δb
    int = intrinsic(L)
    LA.mul!(int.b, ext.A', δb, true, true)
    stiefel_coordinates_intrinsic!(int.Y, int.X, int.b)
    return L
end

function check_subspace_pair(L₁::AffineSubspace, L₀::AffineSubspace)::Nothing
    ambient_dim(L₁) == ambient_dim(L₀) && dim(L₁) == dim(L₀) || throw(
        ArgumentError(
            "The start subspace has dimension $(dim(L₁)) in ambient dimension " *
                "$(ambient_dim(L₁)) and the target subspace $(dim(L₀)) in " *
                "$(ambient_dim(L₀)); a path between subspaces needs both to agree.",
        ),
    )
    return nothing
end

"""
    Base.intersect(L₁::AffineSubspace, L₂::AffineSubspace)

Intersect the two given linear subspaces. Throws an `ArgumentError` if the ambient
dimensions differ or if the sum of the codimensions exceeds the ambient dimension.
"""
function Base.intersect(L₁::AffineSubspace, L₂::AffineSubspace)
    ambient_dim(L₁) == ambient_dim(L₂) ||
        throw(ArgumentError("Ambient dimensions do not match."))
    codim(L₁) + codim(L₂) <= ambient_dim(L₁) ||
        throw(ArgumentError("Sum of codimensions larger than ambient dimension."))
    ext₁ = extrinsic(L₁)
    ext₂ = extrinsic(L₂)
    return AffineSubspace([ext₁.A; ext₂.A], [ext₁.b; ext₂.b])
end
