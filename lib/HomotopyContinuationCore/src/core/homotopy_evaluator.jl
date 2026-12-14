const HomEvalFW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, FSVec{ComplexF64}, ComplexF64,
    },
}
const HomEvalDF64FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, FSVec{ComplexDF64}, ComplexF64,
    },
}
const HomEvalJacFW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, FSMat{ComplexF64},
        FSVec{ComplexF64}, ComplexF64,
    },
}
const HomTaylor1FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, FSVec{ComplexF64}, ComplexF64,
    },
}
const HomTaylor2FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{3, ComplexF64}, ComplexF64,
    },
}
const HomTaylor3FW = FunctionWrapper{
    Nothing, Tuple{
        FSVec{ComplexF64}, TaylorVector{4, ComplexF64}, ComplexF64,
    },
}

mutable struct CustomHomotopyFWs
    const _evaluate!::HomEvalFW
    const _evaluate_df64!::HomEvalDF64FW
    const _evaluate_and_jacobian!::HomEvalJacFW
    const _taylor_1!::HomTaylor1FW
    const _taylor_2!::HomTaylor2FW
    const _taylor_3!::HomTaylor3FW
    const _size::Tuple{Int, Int}
end

function CustomHomotopyFWs(H::AbstractHomotopy)::CustomHomotopyFWs
    return CustomHomotopyFWs(
        HomEvalFW((u, x, t) -> (evaluate!(u, H, x, t); nothing)),
        HomEvalDF64FW((u, x, t) -> (evaluate!(u, H, x, t); nothing)),
        HomEvalJacFW((u, U, x, t) -> (evaluate_and_jacobian!(u, U, H, x, t); nothing)),
        HomTaylor1FW((u, x, t) -> (taylor!(u, Val(1), H, x, t); nothing)),
        HomTaylor2FW((u, tx, t) -> (taylor!(u, Val(2), H, tx, t); nothing)),
        HomTaylor3FW((u, tx, t) -> (taylor!(u, Val(3), H, tx, t); nothing)),
        size(H),
    )
end

@noinline function custom_evaluate!(
        u::FSVec{ComplexF64}, fw::CustomHomotopyFWs,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    fw._evaluate!(u, x, t)
    return nothing
end

@noinline function custom_evaluate!(
        u::FSVec{ComplexF64}, fw::CustomHomotopyFWs,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    fw._evaluate_df64!(u, x, t)
    return nothing
end

@noinline function custom_evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, fw::CustomHomotopyFWs,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    fw._evaluate_and_jacobian!(u, U, x, t)
    return nothing
end

@noinline function custom_taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, fw::CustomHomotopyFWs,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    fw._taylor_1!(u, x, t)
    return nothing
end

@noinline function custom_taylor!(
        u::FSVec{ComplexF64}, ::Val{2}, fw::CustomHomotopyFWs,
        tx::TaylorVector{3, ComplexF64}, t::ComplexF64,
    )::Nothing
    fw._taylor_2!(u, tx, t)
    return nothing
end

@noinline function custom_taylor!(
        u::FSVec{ComplexF64}, ::Val{3}, fw::CustomHomotopyFWs,
        tx::TaylorVector{4, ComplexF64}, t::ComplexF64,
    )::Nothing
    fw._taylor_3!(u, tx, t)
    return nothing
end

@data HomotopyBackend begin
    struct StraightLine
        H::StraightLineHomotopy
    end
    struct Parameter
        H::ParameterHomotopy
    end
    struct Coefficient
        H::CoefficientHomotopy
    end
    struct Toric
        H::ToricHomotopy
    end
    struct IntrinsicSubspace
        H::IntrinsicSubspaceHomotopy
    end
    struct ExtrinsicSubspace
        H::ExtrinsicSubspaceHomotopy
    end
    struct Charted
        inner::HomotopyBackend
        chart::AffineChart
    end
    struct Custom
        fw::CustomHomotopyFWs
    end
end

"""
    HomotopyEvaluator

Concrete closed sum-type evaluator wrapping any built-in or custom [`AbstractHomotopy`](@ref)
for allocation-free tracking and Taylor jet evaluation.
"""
const HomotopyEvaluator = typeof(
    HomotopyBackend.StraightLine(
        StraightLineHomotopy(
            SystemEvaluator(TotalDegreeStartSystem(Int[])),
            SystemEvaluator(TotalDegreeStartSystem(Int[])),
            one(ComplexF64),
        ),
    ),
)

HomotopyEvaluator(H::HomotopyEvaluator)::HomotopyEvaluator = H
HomotopyEvaluator(H::StraightLineHomotopy)::HomotopyEvaluator =
    HomotopyBackend.StraightLine(H)
HomotopyEvaluator(H::ParameterHomotopy)::HomotopyEvaluator =
    HomotopyBackend.Parameter(H)
HomotopyEvaluator(H::CoefficientHomotopy)::HomotopyEvaluator =
    HomotopyBackend.Coefficient(H)
HomotopyEvaluator(H::ToricHomotopy)::HomotopyEvaluator =
    HomotopyBackend.Toric(H)
HomotopyEvaluator(H::IntrinsicSubspaceHomotopy)::HomotopyEvaluator =
    HomotopyBackend.IntrinsicSubspace(H)
HomotopyEvaluator(H::ExtrinsicSubspaceHomotopy)::HomotopyEvaluator =
    HomotopyBackend.ExtrinsicSubspace(H)
HomotopyEvaluator(H::AffineChartHomotopy)::HomotopyEvaluator =
    HomotopyBackend.Charted(HomotopyEvaluator(H.homotopy), H.chart)
HomotopyEvaluator(H::AbstractHomotopy)::HomotopyEvaluator =
    HomotopyBackend.Custom(CustomHomotopyFWs(H))

function Base.size(H::HomotopyEvaluator)::Tuple{Int, Int}
    return @match H begin
        HomotopyBackend.StraightLine(h) => size(h)
        HomotopyBackend.Parameter(h) => size(h)
        HomotopyBackend.Coefficient(h) => size(h)
        HomotopyBackend.Toric(h) => size(h)
        HomotopyBackend.IntrinsicSubspace(h) => size(h)
        HomotopyBackend.ExtrinsicSubspace(h) => size(h)
        HomotopyBackend.Charted(inner, chart) => begin
            m, n = size(inner)
            (m + length(chart), n)
        end
        HomotopyBackend.Custom(fw) => fw._size
    end
end

# Copying would alias a wrapped homotopy's buffers or raw FunctionWrapper pointers.
Base.deepcopy_internal(::HomotopyEvaluator, ::IdDict) = throw(
    ArgumentError(
        "a HomotopyEvaluator cannot be copied; give the homotopy holding it a " *
            "`clone_homotopy` method.",
    ),
)

@noinline function evaluate_wrapped_homotopy!(
        u::FSVec{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        HomotopyBackend.IntrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.ExtrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Charted(inner, chart) =>
            evaluate_on_chart!(u, inner, chart, x, t)
        HomotopyBackend.Custom(fw) => custom_evaluate!(u, fw, x, t)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        _ => evaluate_wrapped_homotopy!(u, H, x, t)
    end
    return nothing
end

@noinline function evaluate_wrapped_homotopy!(
        u::FSVec{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        HomotopyBackend.IntrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.ExtrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Charted(inner, chart) =>
            evaluate_on_chart!(u, inner, chart, x, t)
        HomotopyBackend.Custom(fw) => custom_evaluate!(u, fw, x, t)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        _ => evaluate_wrapped_homotopy!(u, H, x, t)
    end
    return nothing
end

@noinline function evaluate_wrapped_homotopy!(
        u::FSVec{ComplexDF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        HomotopyBackend.IntrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.ExtrinsicSubspace(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Charted(inner, chart) =>
            evaluate_on_chart!(u, inner, chart, x, t)
    end
    return nothing
end

@inline function evaluate!(
        u::FSVec{ComplexDF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate!(u, h, x, t)
        HomotopyBackend.Toric(h) => evaluate!(u, h, x, t)
        _ => evaluate_wrapped_homotopy!(u, H, x, t)
    end
    return nothing
end

@noinline function residual_in_double_double_wrapped(H::HomotopyEvaluator)::Bool
    return @match H begin
        HomotopyBackend.Custom(_) => false
        HomotopyBackend.Charted(inner, _) => residual_in_double_double(inner)
        _ => true
    end
end

# A custom homotopy writes its residual in double precision only.
@inline function residual_in_double_double(H::HomotopyEvaluator)::Bool
    return @match H begin
        HomotopyBackend.StraightLine(_) => true
        HomotopyBackend.Parameter(_) => true
        HomotopyBackend.Coefficient(_) => true
        HomotopyBackend.Toric(_) => true
        HomotopyBackend.IntrinsicSubspace(_) => true
        HomotopyBackend.ExtrinsicSubspace(_) => true
        _ => residual_in_double_double_wrapped(H)
    end
end

@noinline function extended_jacobian_supported_wrapped(H::HomotopyEvaluator)::Bool
    return @match H begin
        HomotopyBackend.AffineChart(inner, _) => extended_jacobian_supported(inner)
        _ => false
    end
end

# Whether `H` implements double-double Jacobians and Taylor series for full adaptive
# precision. User-defined `AbstractHomotopy`s, subspace homotopies, and toric homotopies
# stay on residual-only extended precision.
@inline function extended_jacobian_supported(H::HomotopyEvaluator)::Bool
    return @match H begin
        HomotopyBackend.StraightLine(h) => extended_jacobian_supported(h)
        HomotopyBackend.Parameter(h) => extended_jacobian_supported(h)
        HomotopyBackend.Coefficient(h) => extended_jacobian_supported(h)
        _ => extended_jacobian_supported_wrapped(H)
    end
end

@inline extended_supported(H::HomotopyEvaluator, n::Int)::Bool =
    size(H) == (n, n) && extended_jacobian_supported(H)

@noinline function evaluate_and_jacobian_wrapped_homotopy!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Toric(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.IntrinsicSubspace(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.ExtrinsicSubspace(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Charted(inner, chart) =>
            evaluate_and_jacobian_on_chart!(u, U, inner, chart, x, t)
        HomotopyBackend.Custom(fw) => custom_evaluate_and_jacobian!(u, U, fw, x, t)
    end
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Toric(h) => evaluate_and_jacobian!(u, U, h, x, t)
        _ => evaluate_and_jacobian_wrapped_homotopy!(u, U, H, x, t)
    end
    return nothing
end

@noinline function taylor_wrapped_homotopy!(
        u::FSVec{ComplexF64}, ::Val{1}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Parameter(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Coefficient(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Toric(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.IntrinsicSubspace(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.ExtrinsicSubspace(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Charted(inner, chart) => taylor_on_chart!(u, Val(1), inner, chart, x, t)
        HomotopyBackend.Custom(fw) => custom_taylor!(u, Val(1), fw, x, t)
    end
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, H::HomotopyEvaluator,
        x::FSVec{ComplexF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Parameter(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Coefficient(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Toric(h) => taylor!(u, Val(1), h, x, t)
        _ => taylor_wrapped_homotopy!(u, Val(1), H, x, t)
    end
    return nothing
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @noinline function taylor_wrapped_homotopy!(
                u::FSVec{ComplexF64}, v::Val{$K}, H::HomotopyEvaluator,
                tx::TaylorVector{$N, ComplexF64}, t::ComplexF64,
            )::Nothing
            @match H begin
                HomotopyBackend.StraightLine(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Parameter(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Coefficient(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Toric(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.IntrinsicSubspace(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.ExtrinsicSubspace(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Charted(inner, chart) => taylor_on_chart!(u, v, inner, chart, tx, t)
                HomotopyBackend.Custom(fw) => custom_taylor!(u, v, fw, tx, t)
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexF64}, v::Val{$K}, H::HomotopyEvaluator,
                tx::TaylorVector{$N, ComplexF64}, t::ComplexF64,
            )::Nothing
            @match H begin
                HomotopyBackend.StraightLine(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Parameter(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Coefficient(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Toric(h) => taylor!(u, v, h, tx, t)
                _ => taylor_wrapped_homotopy!(u, v, H, tx, t)
            end
            return nothing
        end
    end
end

@noinline function evaluate_and_jacobian_df64_wrapped_homotopy!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.AffineChart(inner, chart) =>
            evaluate_and_jacobian_on_chart!(u, U, inner, chart, x, t)
        _ => throw_extended_unsupported()
    end
    return nothing
end

@inline function evaluate_and_jacobian!(
        u::FSVec{ComplexDF64}, U::FSMat{ComplexDF64}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Parameter(h) => evaluate_and_jacobian!(u, U, h, x, t)
        HomotopyBackend.Coefficient(h) => evaluate_and_jacobian!(u, U, h, x, t)
        _ => evaluate_and_jacobian_df64_wrapped_homotopy!(u, U, H, x, t)
    end
    return nothing
end

@noinline function taylor_df64_wrapped_homotopy!(
        u::FSVec{ComplexDF64}, ::Val{1}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Parameter(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Coefficient(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.AffineChart(inner, chart) => taylor_on_chart!(u, Val(1), inner, chart, x, t)
        _ => throw_extended_unsupported()
    end
    return nothing
end

@inline function taylor!(
        u::FSVec{ComplexDF64}, ::Val{1}, H::HomotopyEvaluator,
        x::FSVec{ComplexDF64}, t::ComplexF64,
    )::Nothing
    @match H begin
        HomotopyBackend.StraightLine(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Parameter(h) => taylor!(u, Val(1), h, x, t)
        HomotopyBackend.Coefficient(h) => taylor!(u, Val(1), h, x, t)
        _ => taylor_df64_wrapped_homotopy!(u, Val(1), H, x, t)
    end
    return nothing
end

for (K, N) in ((2, 3), (3, 4))
    @eval begin
        @noinline function taylor_df64_wrapped_homotopy!(
                u::FSVec{ComplexDF64}, v::Val{$K}, H::HomotopyEvaluator,
                tx::TaylorVector{$N, ComplexDF64}, t::ComplexF64,
            )::Nothing
            @match H begin
                HomotopyBackend.StraightLine(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Parameter(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Coefficient(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.AffineChart(inner, chart) => taylor_on_chart!(u, v, inner, chart, tx, t)
                _ => throw_extended_unsupported()
            end
            return nothing
        end

        @inline function taylor!(
                u::FSVec{ComplexDF64}, v::Val{$K}, H::HomotopyEvaluator,
                tx::TaylorVector{$N, ComplexDF64}, t::ComplexF64,
            )::Nothing
            @match H begin
                HomotopyBackend.StraightLine(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Parameter(h) => taylor!(u, v, h, tx, t)
                HomotopyBackend.Coefficient(h) => taylor!(u, v, h, tx, t)
                _ => taylor_df64_wrapped_homotopy!(u, v, H, tx, t)
            end
            return nothing
        end
    end
end
