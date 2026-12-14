"""
    Jacobian(workspace::MatrixWorkspace)

Wrapper around a [`MatrixWorkspace`](@ref) that tracks factorization and linear-solve
counts across Newton and tracker steps.
"""
mutable struct Jacobian
    const workspace::MatrixWorkspace
    factorizations::Int
    ldivs::Int
end

Jacobian(workspace::MatrixWorkspace) = Jacobian(workspace, 0, 0)

function updated!(J::Jacobian)
    updated!(J.workspace)
    return J
end

function init!(J::Jacobian)
    J.factorizations = 0
    J.ldivs = 0
    return J
end

Base.size(J::Jacobian) = size(J.workspace)

@inline function LA.ldiv!(
        x::FSVec{ComplexF64}, J::Jacobian, b::FSVec{ComplexF64},
    )
    WS = J.workspace
    J.factorizations += Int(!WS.factorized)
    LA.ldiv!(x, WS, b)
    J.ldivs += 1
    return x
end

@inline function LA.ldiv!(
        x::FSVec{ComplexF64},
        J::Jacobian,
        b::FSVec{ComplexF64},
        w::WeightedNorm,
    )
    WS = J.workspace
    m, n = size(WS)
    if m == n && !WS.factorized
        skeel_row_scaling!(WS.row_scaling, WS.A, w.weights)
        apply_row_scaling!(WS)
    end
    return LA.ldiv!(x, J, b)
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64}, J::Jacobian, b::AbstractVector{ComplexF64},
    )
    WS = J.workspace
    J.factorizations += Int(!WS.factorized)
    LA.ldiv!(x, WS, b)
    J.ldivs += 1
    return x
end

function LA.ldiv!(
        x::AbstractVector{ComplexF64},
        J::Jacobian,
        b::AbstractVector{ComplexF64},
        w::WeightedNorm,
    )
    WS = J.workspace
    m, n = size(WS)
    if m == n && !WS.factorized
        skeel_row_scaling!(WS, w.weights)
        apply_row_scaling!(WS)
    end
    return LA.ldiv!(x, J, b)
end

LA.cond(J::Jacobian) = LA.cond(J.workspace)
