@data SystemBackend begin
    struct Kernels
        sys::Evaluator
    end
    struct TotalDegreeStart
        sys::TotalDegreeStartSystem
    end
    struct AffineChart
        sys::AffineChartSystem{SystemBackend}
    end
    struct Sliced
        sys::LinearRowsSystem{SystemBackend}
    end
    struct Randomized
        sys::RandomizedSystem{SystemBackend}
    end
    struct Composed
        sys::ComposedSystem{SystemBackend}
    end
    struct BoundParameter
        sys::BoundParameterSystem{SystemBackend}
    end
    struct StartPair
        sys::StartPairSystem{SystemBackend}
    end
end

"""
    SystemEvaluator

Concrete closed sum-type evaluator wrapping any built-in or compiled system backend
for allocation-free evaluation, Jacobian, and Taylor jet computation.
"""
const SystemEvaluator = typeof(SystemBackend.TotalDegreeStart(TotalDegreeStartSystem(Int[])))

SystemEvaluator(F::Evaluator)::SystemEvaluator = SystemBackend.Kernels(F)
SystemEvaluator(kernels::EvaluatorKernels)::SystemEvaluator =
    SystemEvaluator(Evaluator(kernels))
SystemEvaluator(F::TotalDegreeStartSystem)::SystemEvaluator =
    SystemBackend.TotalDegreeStart(F)
SystemEvaluator(F::AffineChartSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.AffineChart(F)
SystemEvaluator(F::LinearRowsSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Sliced(F)
SystemEvaluator(F::RandomizedSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Randomized(F)
SystemEvaluator(F::ComposedSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.Composed(F)
SystemEvaluator(F::BoundParameterSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.BoundParameter(F)
SystemEvaluator(F::StartPairSystem{SystemEvaluator})::SystemEvaluator =
    SystemBackend.StartPair(F)

sliced_evaluator(
    inner::SystemEvaluator, L::AffineSubspace, chart::AffineChart = AffineChart(),
)::SystemEvaluator = SystemEvaluator(LinearRowsSystem(inner, L, chart))

randomized_evaluator(
    inner::SystemEvaluator, A::FSMat{ComplexF64}, perm::Vector{Int},
)::SystemEvaluator = SystemEvaluator(RandomizedSystem(inner, A, perm))

composition_evaluator(
    g::SystemEvaluator, f::SystemEvaluator, f_scale::AbstractVector{Float64},
)::SystemEvaluator = SystemEvaluator(ComposedSystem(g, f, f_scale))

"""
    system_evaluator(F) -> SystemEvaluator

Construct a fresh worker-local [`SystemEvaluator`](@ref) for `F` (cloning mutable
evaluation scratch buffers so each worker is thread-safe).
"""
function system_evaluator(S::SystemEvaluator)::SystemEvaluator
    return @match S begin
        SystemBackend.Kernels(sys) => SystemEvaluator(EvaluatorKernels(sys))
        SystemBackend.TotalDegreeStart(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.AffineChart(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Sliced(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Randomized(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.Composed(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.BoundParameter(sys) => SystemEvaluator(clone_system(sys))
        SystemBackend.StartPair(sys) => SystemEvaluator(clone_system(sys))
    end
end

# Rebuilding ensures copied evaluators never alias mutable interpreter tapes.
Base.deepcopy_internal(S::SystemEvaluator, stackdict::IdDict)::SystemEvaluator =
    get!(() -> system_evaluator(S), stackdict, S)

function Base.size(S::SystemEvaluator)::Tuple{Int, Int}
    return @match S begin
        SystemBackend.Kernels(sys) => size(sys)
        SystemBackend.TotalDegreeStart(sys) => size(sys)
        SystemBackend.AffineChart(sys) => size(sys)
        SystemBackend.Sliced(sys) => size(sys)
        SystemBackend.Randomized(sys) => size(sys)
        SystemBackend.Composed(sys) => size(sys)
        SystemBackend.BoundParameter(sys) => size(sys)
        SystemBackend.StartPair(sys) => size(sys)
    end
end

function nparameters(S::SystemEvaluator)::Int
    return @match S begin
        SystemBackend.Kernels(sys) => nparameters(sys)
        SystemBackend.TotalDegreeStart(sys) => nparameters(sys)
        SystemBackend.AffineChart(sys) => nparameters(sys)
        SystemBackend.Sliced(sys) => nparameters(sys)
        SystemBackend.Randomized(sys) => nparameters(sys)
        SystemBackend.Composed(sys) => nparameters(sys)
        SystemBackend.BoundParameter(sys) => nparameters(sys)
        SystemBackend.StartPair(sys) => nparameters(sys)
    end
end

function constant_param_derivative(S::SystemEvaluator)::Bool
    return @match S begin
        SystemBackend.Kernels(sys) => constant_param_derivative(sys)
        SystemBackend.AffineChart(sys) => constant_param_derivative(sys.system)
        SystemBackend.Sliced(sys) => constant_param_derivative(sys.system)
        SystemBackend.Randomized(sys) => constant_param_derivative(sys.system)
        _ => false
    end
end

function extended_jacobian_supported(S::SystemEvaluator)::Bool
    return @match S begin
        SystemBackend.Kernels(_) => true
        SystemBackend.TotalDegreeStart(_) => true
        SystemBackend.AffineChart(sys) => extended_jacobian_supported(sys.system)
        SystemBackend.Sliced(sys) => extended_jacobian_supported(sys.system)
        SystemBackend.Randomized(sys) => extended_jacobian_supported(sys.system)
        SystemBackend.BoundParameter(sys) => extended_jacobian_supported(sys.system)
        _ => false
    end
end

@noinline throw_extended_unsupported() =
    throw(ArgumentError("double-double Jacobian or Taylor evaluation is not supported for this backend"))

# The wrapper variants hold inline buffer fields; outlining them keeps their GC roots
# out of the leaf `Kernels` / `TotalDegreeStart` frame.
@noinline function evaluate_wrapped!(
        u::FSVec{U}, S::SystemEvaluator, x::FSVec{X},
        p::FSVec{P},
    )::Nothing where {
        X <: Union{ComplexF64, ComplexDF64},
        U <: Union{ComplexF64, X},
        P <: Union{ComplexF64, ComplexDF64},
    }
    @match S begin
        SystemBackend.Kernels(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate!(u, sys, x, p)
        SystemBackend.Composed(sys) => evaluate!(u, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate!(u, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate!(u, sys, x, p)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        _ => evaluate_wrapped!(u, S, x, p)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        _ => evaluate_wrapped!(u, S, x, p)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexDF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate!(u, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate!(u, sys, x, p)
        _ => evaluate_wrapped!(u, S, x, p)
    end
    return nothing
end

@noinline function evaluate_and_jacobian_wrapped!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Composed(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.StartPair(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
    end
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        _ => evaluate_and_jacobian_wrapped!(u, U, S, x, p)
    end
    return nothing
end

@noinline function taylor_wrapped!(
        u::FSVec{ComplexF64}, v::Val{1}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.AffineChart(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.Sliced(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.Randomized(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.Composed(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.StartPair(sys) => taylor!(u, v, sys, x, tp)
    end
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexF64}, v::Val{1}, S::SystemEvaluator,
        x::FSVec{ComplexF64}, tp::TaylorVector{2, ComplexF64},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, x, tp)
        _ => taylor_wrapped!(u, v, S, x, tp)
    end
    return nothing
end

for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval begin
        @noinline function taylor_wrapped!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Composed(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.StartPair(sys) => taylor!(u, v, sys, tx, p)
            end
            return nothing
        end

        @noinline function taylor_wrapped!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Composed(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.StartPair(sys) => taylor!(u, v, sys, tx, tp)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, p)
                _ => taylor_wrapped!(u, v, S, tx, p)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                _ => taylor_wrapped!(u, v, S, tx, tp)
            end
            return nothing
        end
    end
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @noinline function taylor_wrapped!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{2, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Composed(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.StartPair(sys) => taylor!(u, v, sys, tx, tp)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexF64}, tp::TaylorVector{2, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                _ => taylor_wrapped!(u, v, S, tx, tp)
            end
            return nothing
        end
    end
end

@noinline function taylor_pair_wrapped!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{K},
        S::SystemEvaluator, tx::TaylorVector{N, ComplexF64}, p::FSVec{ComplexF64},
    )::Nothing where {K, N}
    @match S begin
        SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.AffineChart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.Sliced(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.Randomized(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.Composed(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.BoundParameter(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
        SystemBackend.StartPair(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
    end
    return nothing
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @inline function taylor_pair!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{$K},
                S::SystemEvaluator, tx::TaylorVector{$N, ComplexF64}, p::FSVec{ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                _ => taylor_pair_wrapped!(u_prev, u_curr, v, S, tx, p)
            end
            return nothing
        end

        @noinline function taylor_pair_param_wrapped!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{$K},
                S::SystemEvaluator, tx::TaylorVector{$N, ComplexF64},
                tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, EMPTY_PARAMS)
                SystemBackend.AffineChart(sys) => begin
                    taylor_pair!(u_prev, u_curr, v, sys.system, tx, tp)
                    m = size(sys.system)[1]
                    chart_taylor_rows!(u_prev, sys.chart, tx, Val($(K - 1)), m)
                    chart_taylor_rows!(u_curr, sys.chart, tx, v, m)
                end
                SystemBackend.Sliced(sys) => begin
                    taylor_pair!(u_prev, u_curr, v, sys.system, tx, tp)
                    sliced_taylor_rows!(u_prev, sys, tx, Val($(K - 1)))
                    sliced_taylor_rows!(u_curr, sys, tx, v)
                end
                SystemBackend.Randomized(sys) => begin
                    taylor!(sys.u_full, Val($(K - 1)), sys.system, TaylorVector{$K, ComplexF64}(tx.data), TaylorVector{$K, ComplexF64}(tp.data))
                    randomize_values!(u_prev, sys.A, sys.perm, sys.u_full)
                    taylor!(sys.u_full, v, sys.system, tx, tp)
                    randomize_values!(u_curr, sys.A, sys.perm, sys.u_full)
                end
                SystemBackend.Composed(sys) => begin
                    inner_series!(sys, v, tx, tp)
                    taylor_pair!(u_prev, u_curr, v, sys.g, truncate_series(sys.tu, Val($(K + 1))), tp)
                end
                SystemBackend.BoundParameter(sys) => taylor_pair!(u_prev, u_curr, v, sys.system, tx, sys.p)
                SystemBackend.StartPair(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, EMPTY_PARAMS)
            end
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, v::Val{$K},
                S::SystemEvaluator, tx::TaylorVector{$N, ComplexF64},
                tp::TaylorVector{$N, ComplexF64},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, EMPTY_PARAMS)
                _ => taylor_pair_param_wrapped!(u_prev, u_curr, v, S, tx, tp)
            end
            return nothing
        end
    end
end

@noinline function evaluate_and_jacobian_df64_wrapped!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.AffineChart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Sliced(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.Randomized(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.BoundParameter(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        _ => throw_extended_unsupported()
    end
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @match S begin
        SystemBackend.Kernels(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        SystemBackend.TotalDegreeStart(sys) => evaluate_and_jacobian!(u, U, sys, x, p)
        _ => evaluate_and_jacobian_df64_wrapped!(u, U, S, x, p)
    end
    return nothing
end

@noinline function taylor_df64_wrapped!(
        u::FSVec{ComplexDF64}, v::Val{1}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, tp::TaylorVector{2, P},
    )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
    @match S begin
        SystemBackend.Kernels(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.AffineChart(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.Sliced(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.Randomized(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, x, tp)
        _ => throw_extended_unsupported()
    end
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexDF64}, v::Val{1}, S::SystemEvaluator,
        x::FSVec{ComplexDF64}, tp::TaylorVector{2, P},
    )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
    @match S begin
        SystemBackend.Kernels(sys) => taylor!(u, v, sys, x, tp)
        SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, x, tp)
        _ => taylor_df64_wrapped!(u, v, S, x, tp)
    end
    return nothing
end

for (K, N) in ((1, 2), (2, 3), (3, 4))
    @eval begin
        @noinline function taylor_df64_wrapped!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, p)
                _ => throw_extended_unsupported()
            end
            return nothing
        end

        @noinline function taylor_df64_wrapped!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{2, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, tp)
                _ => throw_extended_unsupported()
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, p)
                _ => taylor_df64_wrapped!(u, v, S, tx, p)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{2, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                _ => taylor_df64_wrapped!(u, v, S, tx, tp)
            end
            return nothing
        end
    end
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @noinline function taylor_df64_wrapped!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{$N, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.AffineChart(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Sliced(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.Randomized(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.BoundParameter(sys) => taylor!(u, v, sys, tx, tp)
                _ => throw_extended_unsupported()
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, S::SystemEvaluator,
                tx::TaylorVector{$N, ComplexDF64},
                tp::TaylorVector{$N, P},
            )::Nothing where {P <: Union{ComplexF64, ComplexDF64}}
            @match S begin
                SystemBackend.Kernels(sys) => taylor!(u, v, sys, tx, tp)
                SystemBackend.TotalDegreeStart(sys) => taylor!(u, v, sys, tx, tp)
                _ => taylor_df64_wrapped!(u, v, S, tx, tp)
            end
            return nothing
        end

        @noinline function taylor_pair_df64_wrapped!(
                u_prev::FSVec{ComplexDF64}, u_curr::FSVec{ComplexDF64}, v::Val{$K},
                S::SystemEvaluator, tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.AffineChart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.Sliced(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.Randomized(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.BoundParameter(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                _ => throw_extended_unsupported()
            end
            return nothing
        end

        @inline function taylor_pair!(
                u_prev::FSVec{ComplexDF64}, u_curr::FSVec{ComplexDF64}, v::Val{$K},
                S::SystemEvaluator, tx::TaylorVector{$N, ComplexDF64},
                p::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
            )::Nothing
            @match S begin
                SystemBackend.Kernels(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                SystemBackend.TotalDegreeStart(sys) => taylor_pair!(u_prev, u_curr, v, sys, tx, p)
                _ => taylor_pair_df64_wrapped!(u_prev, u_curr, v, S, tx, p)
            end
            return nothing
        end
    end
end
