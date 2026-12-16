# The instruction sequences are plain data and the source of truth, so these ship them
# and rebuild the evaluator on the far side instead of serializing gensym'd tapes.

@enumx SystemEvaluatorTag::UInt8 begin
    KERNELS
    TOTAL_DEGREE
    MULTI_HOMOGENEOUS
    AFFINE_CHART
    SLICED
    RANDOMIZED
    COMPOSED
    BOUND_PARAMETER
end

function Serialization.serialize(s::Serialization.AbstractSerializer, ev::SystemEvaluator)
    Serialization.serialize_type(s, SystemEvaluator)
    @match ev begin
        SystemBackend.Kernels(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.KERNELS)
            Serialization.serialize(s, EvaluatorKernels(sys))
        end
        SystemBackend.TotalDegreeStart(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.TOTAL_DEGREE)
            Serialization.serialize(s, sys.degrees)
            Serialization.serialize(s, Vector{Float64}(sys.scales))
        end
        SystemBackend.MultiHomogeneousStart(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.MULTI_HOMOGENEOUS)
            Serialization.serialize(s, sys.D)
            Serialization.serialize(s, sys.k)
            Serialization.serialize(s, sys.groups)
            Serialization.serialize(s, sys.C)
            Serialization.serialize(s, sys.is_proj)
            Serialization.serialize(s, sys.n)
        end
        SystemBackend.AffineChart(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.AFFINE_CHART)
            Serialization.serialize(s, sys.system)
            Serialization.serialize(s, sys.chart)
        end
        SystemBackend.Sliced(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.SLICED)
            Serialization.serialize(s, sys.system)
            Serialization.serialize(s, Matrix{ComplexF64}(sys.Aᵗ))
            Serialization.serialize(s, Vector{ComplexF64}(sys.b))
            Serialization.serialize(s, sys.chart)
        end
        SystemBackend.Randomized(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.RANDOMIZED)
            Serialization.serialize(s, sys.system)
            Serialization.serialize(s, Matrix{ComplexF64}(sys.A))
            Serialization.serialize(s, sys.perm)
        end
        SystemBackend.Composed(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.COMPOSED)
            Serialization.serialize(s, sys.g)
            Serialization.serialize(s, sys.f)
            Serialization.serialize(s, Vector{Float64}(sys.f_scale))
        end
        SystemBackend.BoundParameter(sys) => begin
            Serialization.serialize(s, SystemEvaluatorTag.BOUND_PARAMETER)
            Serialization.serialize(s, sys.system)
            Serialization.serialize(s, Vector{ComplexF64}(sys.p))
        end
    end
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{SystemEvaluator},
    )::SystemEvaluator
    tag = Serialization.deserialize(s)::SystemEvaluatorTag.T
    if tag == SystemEvaluatorTag.KERNELS
        return SystemEvaluator(Serialization.deserialize(s)::EvaluatorKernels)
    elseif tag == SystemEvaluatorTag.TOTAL_DEGREE
        degrees = Serialization.deserialize(s)::Vector{Int}
        scales = Serialization.deserialize(s)::Vector{Float64}
        return SystemEvaluator(TotalDegreeStartSystem(degrees, scales))
    elseif tag == SystemEvaluatorTag.MULTI_HOMOGENEOUS
        D = Serialization.deserialize(s)::Matrix{Int}
        k = Serialization.deserialize(s)::Vector{Int}
        groups = Serialization.deserialize(s)::Vector{Vector{Int}}
        C = Serialization.deserialize(s)::Vector{Matrix{ComplexF64}}
        is_proj = Serialization.deserialize(s)::Vector{Bool}
        n = Serialization.deserialize(s)::Int
        return SystemEvaluator(MultiHomogeneousStartSystem(D, k, groups, C, is_proj, n))
    elseif tag == SystemEvaluatorTag.AFFINE_CHART
        inner = Serialization.deserialize(s)::SystemEvaluator
        chart = Serialization.deserialize(s)::AffineChart
        return SystemEvaluator(AffineChartSystem(inner, chart))
    elseif tag == SystemEvaluatorTag.SLICED
        inner = Serialization.deserialize(s)::SystemEvaluator
        Aᵗ = FSMat{ComplexF64}(Serialization.deserialize(s)::Matrix{ComplexF64})
        b = FSVec{ComplexF64}(Serialization.deserialize(s)::Vector{ComplexF64})
        chart = Serialization.deserialize(s)::AffineChart
        return SystemEvaluator(LinearRowsSystem(inner, Aᵗ, b, chart))
    elseif tag == SystemEvaluatorTag.RANDOMIZED
        inner = Serialization.deserialize(s)::SystemEvaluator
        A = FSMat{ComplexF64}(Serialization.deserialize(s)::Matrix{ComplexF64})
        perm = Serialization.deserialize(s)::Vector{Int}
        return SystemEvaluator(RandomizedSystem(inner, A, perm))
    elseif tag == SystemEvaluatorTag.COMPOSED
        g = Serialization.deserialize(s)::SystemEvaluator
        f = Serialization.deserialize(s)::SystemEvaluator
        scale = Serialization.deserialize(s)::Vector{Float64}
        return SystemEvaluator(ComposedSystem(g, f, scale))
    else
        inner = Serialization.deserialize(s)::SystemEvaluator
        p = Serialization.deserialize(s)::Vector{ComplexF64}
        return SystemEvaluator(BoundParameterSystem(inner, p))
    end
end

function Serialization.serialize(s::Serialization.AbstractSerializer, sys::System)
    Serialization.serialize_type(s, typeof(sys))
    Serialization.serialize(s, collect(sys.polys))
    Serialization.serialize(s, collect(sys.parameters))
    Serialization.serialize(s, collect(sys.variables))
    Serialization.serialize(s, sys.kernels)
    Serialization.serialize(s, sys.degrees)
    Serialization.serialize(s, sys.equation_scales)
    Serialization.serialize(s, sys.variable_groups)
    Serialization.serialize(s, sys.projective_groups)
    Serialization.serialize(s, sys.group_degrees)
    return nothing
end

function Serialization.deserialize(
        s::Serialization.AbstractSerializer, ::Type{System},
    )::System
    polys = Serialization.deserialize(s)::Vector{Expression}
    parameters = Serialization.deserialize(s)::Vector{Expression}
    variables = Serialization.deserialize(s)::Vector{Expression}
    kernels = Serialization.deserialize(s)::EvaluatorKernels
    degrees = Serialization.deserialize(s)::Vector{Int}
    scales = Serialization.deserialize(s)::Vector{Float64}
    variable_groups = Serialization.deserialize(s)::Vector{Vector{Int}}
    projective_groups = Serialization.deserialize(s)::Vector{Vector{Int}}
    group_degrees = Serialization.deserialize(s)::Matrix{Int}
    return build_system(
        kernels, polys, parameters, variables, degrees, scales,
        variable_groups, projective_groups, group_degrees,
    )
end
