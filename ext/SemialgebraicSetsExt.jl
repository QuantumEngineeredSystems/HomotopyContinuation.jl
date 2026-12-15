module SemialgebraicSetsExt

using CommonSolve: CommonSolve
using MultivariatePolynomials: MultivariatePolynomials
using SemialgebraicSets: SemialgebraicSets

using HomotopyContinuation: HomotopyContinuation
const HCN = HomotopyContinuation
const MP = MultivariatePolynomials

function set_equalities(V::SemialgebraicSets.AbstractAlgebraicSet)
    eqs = SemialgebraicSets.equalities(V)
    isempty(eqs) && throw(
        ArgumentError("the set has no equalities, so there is no system to build"),
    )
    return eqs
end

function HCN.System(
        V::SemialgebraicSets.AbstractAlgebraicSet;
        variables::AbstractVector = MP.variables(set_equalities(V)),
        variable_groups::AbstractVector = Vector{HCN.Expression}[],
        compile::HCN.CompileMode.T = HCN.CompileMode.INTERPRETED,
    )::HCN.System
    return HCN.System(
        set_equalities(V);
        variables = variables,
        variable_groups = variable_groups,
        compile = compile,
    )
end

const SetAlgorithm = Union{HCN.TotalDegree, HCN.Polyhedral}

struct HCSolver{A <: SetAlgorithm, E <: HCN.AbstractExecutor} <:
    SemialgebraicSets.AbstractAlgebraicSolver
    algorithm::A
    run::HCN.RunSettings{E}
    real_tol::Float64
    compile::HCN.CompileMode.T
end

HCN.SemialgebraicSetsHCSolver(
    algorithm::SetAlgorithm = HCN.TotalDegree();
    real_tol::Float64 = HCN.DEFAULT_REAL_TOL,
    compile::HCN.CompileMode.T = HCN.CompileMode.INTERPRETED,
    run...,
) = HCSolver(algorithm, HCN.RunSettings(; run...), real_tol, compile)

SemialgebraicSets.default_gröbner_basis_algorithm(::Any, ::HCSolver) =
    SemialgebraicSets.NoAlgorithm()
SemialgebraicSets.promote_for(::Type{<:Number}, ::Type{<:HCSolver}) = Float64

function Base.show(io::IO, solver::HCSolver)
    print(io, "SemialgebraicSetsHCSolver(")
    print(io, nameof(typeof(solver.algorithm)))
    print(io, "; executor = ", nameof(typeof(HCN.executor(solver.run))))
    print(io, ", real_tol = ", solver.real_tol)
    print(io, ", compile = ", solver.compile, ")")
    return
end

finitely_many(eqs::AbstractVector)::Bool =
    !isempty(eqs) && length(eqs) >= length(MP.variables(eqs))

# SemialgebraicSets' solver interface returns `nothing` for a set that is not
# zero-dimensional.
function CommonSolve.solve(
        V::SemialgebraicSets.AbstractAlgebraicSet, solver::HCSolver,
    )::Union{Nothing, Vector{Vector{Float64}}}
    eqs = SemialgebraicSets.equalities(V)
    finitely_many(eqs) || return nothing
    F = HCN.System(eqs; variables = MP.variables(eqs), compile = solver.compile)
    result = HCN.solve(F, solver.algorithm, solver.run)
    return HCN.real_solutions(result; real_tol = solver.real_tol)
end

HCN.solve(V::SemialgebraicSets.AbstractAlgebraicSet, run::HCN.RunSettings)::HCN.Result =
    HCN.solve(HCN.System(V), run)

HCN.solve(
    V::SemialgebraicSets.AbstractAlgebraicSet, alg::HCN.AbstractAlgorithm,
    run::HCN.RunSettings,
) = HCN.solve(HCN.System(V), alg, run)

end
