"""
    NewtonCode

How [`newton`](@ref) stopped, as [`return_code`](@ref) reports it:

* `SUCCESS`: `F` evaluated to exactly zero at an iterate with every equation active
  (either its Jacobian row is nonzero or it evaluates nonzero at a unit-scale offset,
  ruling out coefficients that underflowed to zero everywhere), which is then returned
  without an update; or the last update, taken once updates stop contracting or at
  `max_iters`, met the `atol`/`rtol` criterion; or the `min_contraction_iters`
  bound accepted the iterate.
* `REJECTED`: an update failed to contract and to converge, the first
  update exceeded `max_abs_norm_first_update` or `max_rel_norm_first_update`, or
  an update was not finite.
* `MAX_ITERS`: `max_iters` iterations ran, each contracting, and the last update
  missed the `atol`/`rtol` criterion.
"""
@enumx NewtonCode::Int8 begin
    SUCCESS
    REJECTED
    MAX_ITERS
end

"""
    NewtonResult

Result of [`newton`](@ref).

## Fields
- `return_code::NewtonCode.T`: `SUCCESS`, `REJECTED`, or `MAX_ITERS`.
- `x::Vector{ComplexF64}`: the last iterate.
- `accuracy::Float64`: norm of the final Newton update, an estimate of the distance
  to a zero; `0` when `F` evaluated to exactly zero.
- `residual::Float64`: infinity norm of `F` at the iterate the last update was
  computed from. That is the returned `x` itself when `F` was exactly zero there or
  the update was rejected as non-finite; otherwise `x` is that iterate minus the
  update.
- `iters::Int`: number of iterations performed.
- `contraction_ratio::Float64`: `‖Δxᵢ‖ / ‖Δxᵢ₋₁‖` at the last step, `NaN` when no
  update was taken at it.
"""
struct NewtonResult
    return_code::NewtonCode.T
    x::Vector{ComplexF64}
    accuracy::Float64
    residual::Float64
    iters::Int
    contraction_ratio::Float64
end

"""
    return_code(r::NewtonResult) -> NewtonCode.T

How [`newton`](@ref) stopped: `SUCCESS`, `REJECTED` or
`MAX_ITERS`.
"""
return_code(r::NewtonResult)::NewtonCode.T = r.return_code

"""
    is_success(r::NewtonResult) -> Bool

`true` if [`newton`](@ref) converged.
"""
is_success(r::NewtonResult)::Bool = r.return_code == NewtonCode.SUCCESS

"""
    solution(r::NewtonResult) -> Vector{ComplexF64}

The last iterate stored in `r` (the approximate zero on success).
"""
solution(r::NewtonResult)::Vector{ComplexF64} = r.x

"""
    accuracy(r::NewtonResult) -> Float64

Norm of the final Newton update, an estimate of the distance to a zero.
"""
accuracy(r::NewtonResult)::Float64 = r.accuracy

"""
    residual(r::NewtonResult) -> Float64

Infinity norm of `F(x)` at the last point where [`newton`](@ref) evaluated it.
"""
residual(r::NewtonResult)::Float64 = r.residual

function Base.show(io::IO, r::NewtonResult)
    print(io, "NewtonResult: ", r.return_code)
    print(io, " (iters = ", r.iters)
    print(io, ", accuracy = ", r.accuracy)
    print(io, ", residual = ", r.residual, ")")
    return
end

"""
    NewtonCache(F)

Pre-allocate the evaluator of `F`, the scratch buffers and the matrix workspace used
by [`newton`](@ref). Call `newton(cache, x₀, p)` for repeated solves of `F` without
re-allocating; a cache belongs to one task at a time.
Square and overdetermined systems (`m ≥ n`) use the LU-based `MatrixWorkspace`;
underdetermined systems (`m < n`) store the Jacobian in `J_wide` and solve each
Newton step with a minimum-norm column-pivoted QR (falling back to SVD when
rank-deficient).
Empty-size sentinels mark the unused branch: `J_wide` is `0×0` when `m ≥ n`,
and `workspace` is a `1×1` placeholder when `m < n`.
"""
struct NewtonCache
    evaluator::SystemEvaluator
    x::FSVec{ComplexF64}
    Δx::FSVec{ComplexF64}
    x_ext::FSVec{ComplexDF64}
    r::FSVec{ComplexF64}
    workspace::MatrixWorkspace
    J_wide::FSMat{ComplexF64}
    A_wide::Matrix{ComplexF64}
    τ_wide::Vector{ComplexF64}
    col_norms_wide::Vector{Float64}
    col_norms0_wide::Vector{Float64}
end

NewtonCache(F::CloneableSystem)::NewtonCache = newton_cache(system_evaluator(F))

"""
    LinearAlgebra.cond(cache::NewtonCache) -> Float64

Condition estimate, in the infinity norm, of the Jacobian that the last
[`newton`](@ref) call with `cache` factorized: the Jacobian at the iterate before the
final update. NaN for an underdetermined system, whose steps factorize no workspace.
"""
LA.cond(cache::NewtonCache)::Float64 =
    isempty(cache.J_wide) ? LA.cond(cache.workspace) : NaN

function newton_cache(S::SystemEvaluator)::NewtonCache
    m, n = size(S)
    workspace = m >= n ? MatrixWorkspace(m, n) : MatrixWorkspace(1, 1)
    J_wide = if m < n
        FSMat{ComplexF64}(zeros(ComplexF64, m, n))
    else
        FSMat{ComplexF64}(zeros(ComplexF64, 0, 0))
    end
    A_wide = m < n ? Matrix{ComplexF64}(undef, n, m) : Matrix{ComplexF64}(undef, 0, 0)
    τ_wide = m < n ? Vector{ComplexF64}(undef, m) : ComplexF64[]
    col_norms_wide = m < n ? Vector{Float64}(undef, m) : Float64[]
    col_norms0_wide = m < n ? Vector{Float64}(undef, m) : Float64[]
    return NewtonCache(
        S,
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, n)),
        FSVec{ComplexDF64}(zeros(ComplexDF64, n)),
        FSVec{ComplexF64}(zeros(ComplexF64, m)),
        workspace,
        J_wide,
        A_wide,
        τ_wide,
        col_norms_wide,
        col_norms0_wide,
    )
end

"""
    set_subspace!(cache::NewtonCache, L::AffineSubspace) -> NewtonCache

Update the linear slice equations of a [`NewtonCache`](@ref) built from a
[`SlicedSystem`](@ref) in place to those of `L`, without reallocating buffers. Throws an
`ArgumentError` if `cache` was not built from a `SlicedSystem` or if the ambient
dimension or codimension of `L` does not match.
"""
function set_subspace!(cache::NewtonCache, L::AffineSubspace)::NewtonCache
    return @match cache.evaluator begin
        SystemBackend.Sliced(lrs) => begin
            E = extrinsic(L)
            k, n = size(E.A)
            (size(lrs.Aᵗ, 1) == n && size(lrs.Aᵗ, 2) == k) || throw(
                ArgumentError(
                    "Subspace has codimension $k in ambient dimension $n, expected " *
                        "codimension $(size(lrs.Aᵗ, 2)) in ambient dimension $(size(lrs.Aᵗ, 1)).",
                ),
            )
            @inbounds for j in 1:n, i in 1:k
                lrs.Aᵗ[j, i] = E.A[i, j]
            end
            copyto!(lrs.b, E.b)
            return cache
        end
        _ => throw(
            ArgumentError(
                "`set_subspace!` requires a `NewtonCache` built from a `SlicedSystem`.",
            ),
        )
    end
end

const WIDE_LAPACK_QR_MIN = 32

# Minimum-norm solution of underdetermined `J * Δx = r` (`m < n`): column-pivoted
# Householder QR of `J'` (`n × m`), falling back to `svd!` when rank-deficient.
# Permuting columns of `J'` permutes rows of `J * Δx = r`, preserving `min ‖Δx‖₂`.
# Uses blocked LAPACK pivoted QR (`LA.qr!(A, ColumnNorm())` + `BLAS.trsv!` + `lmul!`)
# for `m >= WIDE_LAPACK_QR_MIN`, and a zero-allocation cached-buffer kernel with
# column-norm downdates for smaller `m`.
function solve_wide!(
        Δx::FSVec{ComplexF64},
        J::FSMat{ComplexF64},
        r::FSVec{ComplexF64},
        A::Matrix{ComplexF64} = Matrix{ComplexF64}(undef, size(J, 2), size(J, 1)),
        τ::Vector{ComplexF64} = Vector{ComplexF64}(undef, size(J, 1)),
        col_norms::Vector{Float64} = Vector{Float64}(undef, size(J, 1)),
        col_norms0::Vector{Float64} = Vector{Float64}(undef, size(J, 1)),
    )::Nothing
    m, n = size(J)
    if m == 0
        fill!(Δx, zero(ComplexF64))
        return nothing
    end
    if !(all(isfinite, J) && all(isfinite, r))
        fill!(Δx, ComplexF64(NaN, NaN))
        return nothing
    end
    @inbounds for j in 1:n, i in 1:m
        A[j, i] = conj(J[i, j])
    end
    if m >= WIDE_LAPACK_QR_MIN
        F = LA.qr!(A, LA.ColumnNorm())
        r1 = abs(@inbounds(F.factors[1, 1]))
        rm = abs(@inbounds(F.factors[m, m]))
        if iszero(r1) || !(rm > r1 * eps(Float64) * max(m, n))
            copyto!(Δx, LA.svd!(Matrix{ComplexF64}(J)) \ Vector{ComplexF64}(r))
            return nothing
        end
        p = F.p
        @inbounds for i in 1:m
            Δx[i] = r[p[i]]
        end
        @inbounds for i in (m + 1):n
            Δx[i] = zero(ComplexF64)
        end
        LA.BLAS.trsv!('U', 'C', 'N', @view(F.factors[1:m, 1:m]), @view(Δx[1:m]))
        LA.lmul!(F.Q, Δx)
        return nothing
    end
    @inbounds for i in 1:m
        Δx[i] = r[i]
        nj = LA.norm(@view(A[1:n, i]))
        col_norms[i] = nj
        col_norms0[i] = nj
    end
    @inbounds for i in (m + 1):n
        Δx[i] = zero(ComplexF64)
    end
    @inbounds for k in 1:m
        kp = k
        max_norm = col_norms[k]
        for j in (k + 1):m
            nj = col_norms[j]
            if nj > max_norm
                kp = j
                max_norm = nj
            end
        end
        if kp != k
            for row in 1:n
                A[row, k], A[row, kp] = A[row, kp], A[row, k]
            end
            Δx[k], Δx[kp] = Δx[kp], Δx[k]
            col_norms[k], col_norms[kp] = col_norms[kp], col_norms[k]
            col_norms0[k], col_norms0[kp] = col_norms0[kp], col_norms0[k]
        end
        x_view = @view(A[k:n, k])
        τk = reflector!(x_view)
        τ[k] = τk
        if k < m
            reflectorApply!(x_view, τk, @view(A[k:n, (k + 1):m]))
            for j in (k + 1):m
                nj = col_norms[j]
                if nj > 0.0
                    akj = abs(A[k, j])
                    ratio = akj / nj
                    temp = 1.0 - ratio * ratio
                    if !(temp > 0.0 && temp * (nj / col_norms0[j])^2 > 1.0e-8)
                        recomp = LA.norm(@view(A[(k + 1):n, j]))
                        col_norms[j] = recomp
                        col_norms0[j] = recomp
                    else
                        col_norms[j] = nj * sqrt(temp)
                    end
                end
            end
        end
    end
    r1 = abs(@inbounds(A[1, 1]))
    rm = abs(@inbounds(A[m, m]))
    if iszero(r1) || !(rm > r1 * eps(Float64) * max(m, n))
        copyto!(Δx, LA.svd!(Matrix{ComplexF64}(J)) \ Vector{ComplexF64}(r))
        return nothing
    end
    ldiv_adj_upper!(A, @view(Δx[1:m]))
    @inbounds for k in m:-1:1
        τk = τ[k]
        iszero(τk) && continue
        dot = Δx[k]
        for i in (k + 1):n
            dot += conj(A[i, k]) * Δx[i]
        end
        dot *= τk
        Δx[k] -= dot
        for i in (k + 1):n
            Δx[i] -= A[i, k] * dot
        end
    end
    return nothing
end

"""
    newton(F, x₀::AbstractVector, p = ComplexF64[]; options...) -> NewtonResult
    newton(cache::NewtonCache, x₀::AbstractVector, p = ComplexF64[]; options...)

Run Newton's method on the system `F` with parameter values `p` starting from
`x₀`. `F` is a [`System`](@ref), a [`CompositionSystem`](@ref) or a
[`FixedParameterSystem`](@ref); `p` has `nparameters(F)` entries and is left
empty for a parameter-free system, as in [`evaluate`](@ref). The second form runs
on the system `cache` was built from and allocates no workspace. For an
overdetermined `F` (m > n) the Newton step solves the linear least-squares
problem, so the method converges to a common zero when one exists. For an
underdetermined `F` (m < n) each step computes the minimum-norm solution via
column-pivoted QR (falling back to SVD when rank-deficient) and converges to a
nearby point on the solution variety. Computations
are in `Complex{Float64}`; `extended_precision` optionally evaluates the residual
in double-double precision to push the achievable accuracy toward machine eps.
A non-finite Newton update returns `REJECTED` with the iterate it was
computed at.

## Options
- `atol::Float64 = 1e-8`: converged when `‖Δxᵢ‖ ≤ atol`.
- `rtol::Float64 = atol`: converged when `‖Δxᵢ‖ ≤ max(atol, rtol · ‖x₀‖)`.
- `max_iters::Int = 20`: maximum number of iterations.
- `extended_precision::Bool = false`: evaluate `F(x)` in extended precision.
- `contraction_factor::Float64 = 1.0`: accept only if `‖Δxᵢ‖ < a · ‖Δxᵢ₋₁‖` (`a` squares each accepted step).
- `min_contraction_iters::Int = typemax(Int)`: accept anyway after this many iterations.
- `max_abs_norm_first_update::Float64 = Inf`: reject `x₀` if `‖Δx₁‖ > this`.
- `max_rel_norm_first_update::Float64 = max_abs_norm_first_update`: reject `x₀` if `‖Δx₁‖ > this · ‖x₀‖`.
"""
newton(F::CloneableSystem, x₀::AbstractVector, p::AbstractVector = ComplexF64[]; options...)::NewtonResult =
    newton(NewtonCache(F), x₀, p; options...)

function newton(
        cache::NewtonCache, x₀::AbstractVector,
        p::AbstractVector = ComplexF64[];
        atol::Float64 = 1.0e-8,
        rtol::Float64 = atol,
        max_iters::Int = 20,
        extended_precision::Bool = false,
        contraction_factor::Float64 = 1.0,
        min_contraction_iters::Int = typemax(Int),
        max_abs_norm_first_update::Float64 = Inf,
        max_rel_norm_first_update::Float64 = max_abs_norm_first_update,
    )::NewtonResult
    _, n = size(cache.evaluator)
    length(x₀) == n || throw(
        DimensionMismatch("x₀ has length $(length(x₀)), expected $n"),
    )
    np = nparameters(cache.evaluator)
    params = if isempty(p)
        np == 0 || throw(ArgumentError("system has $np parameters, pass `p`"))
        FSVec{ComplexF64}(ComplexF64[])
    else
        length(p) == np || throw(
            DimensionMismatch("p has length $(length(p)), expected $np"),
        )
        FSVec{ComplexF64}(ComplexF64.(p))
    end
    return newton_iterate(
        cache, x₀, params, atol, rtol, max_iters, extended_precision,
        contraction_factor, min_contraction_iters, max_abs_norm_first_update,
        max_rel_norm_first_update,
    )
end

# On a zero residual, verify that no equation row vanished only because its coefficients
# underflowed (such as `a*b*(x - 1)` at `a = b = 1e-200`): a row with a nonzero Jacobian
# entry is already active; for any all-zero Jacobian row, evaluate at a deterministic
# point that shrinks large coordinates (avoiding overflow) and shifts small ones, and
# require a finite nonzero residual there.
function is_zero_jacobian_row(J::FSMat{ComplexF64}, row::Int)::Bool
    @inbounds for col in 1:size(J, 2)
        iszero(J[row, col]) || return false
    end
    return true
end

function verify_zero_residual!(
        x_probe::FSVec{ComplexF64}, x_ext::FSVec{ComplexDF64}, r_probe::FSVec{ComplexF64},
        S::SystemEvaluator, x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
        J::FSMat{ComplexF64}, extended_precision::Bool,
    )::Bool
    m, n = size(J)
    mask = zero(UInt64)
    any_zero_row = false
    for row in 1:m
        if is_zero_jacobian_row(J, row)
            any_zero_row = true
            row <= 64 && (mask |= UInt64(1) << (row - 1))
        end
    end
    any_zero_row || return true

    # Escalating probe offsets: a small relative step avoids `(x_probe - c)^d` overflow
    # at large exact singular roots (`c ~ 1e160`), while larger steps shrink coordinates
    # for transcendental equations and clear near-zero cancellation.
    for η in (1.0e-7, 1.0e-3, 1.0)
        @inbounds for j in 1:n
            xj = x[j]
            phase = cis(Float64(j))
            x_probe[j] = abs(xj) > 1.0 ?
                xj * (1.0 - η * (0.5 - 0.25 * phase)) :
                xj + (0.5 * η) * phase
        end
        if extended_precision
            copy_df64!(x_ext, x_probe)
            evaluate!(r_probe, S, x_ext, p)
        else
            evaluate!(r_probe, S, x_probe, p)
        end
        all_verified = true
        @inbounds for row in 1:m
            needs_check = row <= 64 ? !iszero(mask & (UInt64(1) << (row - 1))) :
                is_zero_jacobian_row(J, row)
            needs_check || continue
            if isfinite(r_probe[row]) && !iszero(r_probe[row])
                row <= 64 && (mask &= ~(UInt64(1) << (row - 1)))
            else
                all_verified = false
            end
        end
        all_verified && return true
    end
    return false
end

function newton_iterate(
        cache::NewtonCache,
        x₀::AbstractVector,
        p::FSVec{ComplexF64},
        atol::Float64,
        rtol::Float64,
        max_iters::Int,
        extended_precision::Bool,
        contraction_factor::Float64,
        min_contraction_iters::Int,
        max_abs_norm_first_update::Float64,
        max_rel_norm_first_update::Float64,
    )::NewtonResult
    S = cache.evaluator
    x = cache.x
    Δx = cache.Δx
    x_ext = cache.x_ext
    r = cache.r
    WS = cache.workspace
    wide = !isempty(cache.J_wide)

    copyto!(x, x₀)
    a = contraction_factor
    norm_x = InfNorm()(x)
    norm_Δxᵢ = NaN
    norm_Δxᵢ₋₁ = NaN
    res = NaN

    for i in 1:max_iters
        if wide
            evaluate_and_jacobian!(r, cache.J_wide, S, x, p)
        else
            evaluate_and_jacobian!(r, WS.A, S, x, p)
            updated!(WS)
        end
        if extended_precision
            copy_df64!(x_ext, x)
            evaluate!(r, S, x_ext, p)
        end
        res = InfNorm()(r)
        # A zero residual is an exact root unless an equation vanished identically from
        # coefficient underflow, which a singular Jacobian must not mask.
        if iszero(res)
            J = wide ? cache.J_wide : WS.A
            if verify_zero_residual!(Δx, x_ext, r, S, x, p, J, extended_precision)
                return NewtonResult(
                    NewtonCode.SUCCESS, Vector{ComplexF64}(x), 0.0, res, i, NaN,
                )
            end
            return NewtonResult(
                NewtonCode.REJECTED, Vector{ComplexF64}(x), NaN, res, i, NaN,
            )
        end
        if wide
            solve_wide!(
                Δx, cache.J_wide, r, cache.A_wide, cache.τ_wide,
                cache.col_norms_wide, cache.col_norms0_wide,
            )
        else
            LA.ldiv!(Δx, WS, r)
        end
        norm_Δxᵢ = InfNorm()(Δx)
        isfinite(norm_Δxᵢ) || return NewtonResult(
            NewtonCode.REJECTED, Vector{ComplexF64}(x),
            norm_Δxᵢ, res, i, norm_Δxᵢ / norm_Δxᵢ₋₁,
        )

        @inbounds for k in eachindex(x, Δx)
            x[k] -= Δx[k]
        end

        if i > 1
            if norm_Δxᵢ < a * norm_Δxᵢ₋₁
                norm_Δxᵢ₋₁ = norm_Δxᵢ
                a *= a
            elseif i > min_contraction_iters || norm_Δxᵢ <= max(atol, rtol * norm_x)
                return NewtonResult(
                    NewtonCode.SUCCESS, Vector{ComplexF64}(x),
                    norm_Δxᵢ, res, i, norm_Δxᵢ / norm_Δxᵢ₋₁,
                )
            else
                return NewtonResult(
                    NewtonCode.REJECTED, Vector{ComplexF64}(x),
                    norm_Δxᵢ, res, i, norm_Δxᵢ / norm_Δxᵢ₋₁,
                )
            end
        elseif i == 1 && (
                norm_Δxᵢ > max_rel_norm_first_update * norm_x ||
                    norm_Δxᵢ > max_abs_norm_first_update
            )
            return NewtonResult(
                NewtonCode.REJECTED, Vector{ComplexF64}(x),
                norm_Δxᵢ, res, i, NaN,
            )
        else
            norm_Δxᵢ₋₁ = norm_Δxᵢ
        end
    end

    # A linearly convergent iteration, as at a multiple root, contracts on every step and
    # never stalls, so its last update decides.
    code = norm_Δxᵢ <= max(atol, rtol * norm_x) ? NewtonCode.SUCCESS : NewtonCode.MAX_ITERS
    return NewtonResult(
        code, Vector{ComplexF64}(x),
        norm_Δxᵢ, res, max_iters, norm_Δxᵢ / norm_Δxᵢ₋₁,
    )
end
