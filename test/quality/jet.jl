using Test
using JET: JET
using HomotopyContinuation: HomotopyContinuation
using HomotopyContinuationCore: HomotopyContinuationCore
using PolyhedralHomotopy: PolyhedralHomotopy
using MonodromyHomotopy: MonodromyHomotopy
using DoubleDoubles: DoubleDoubles
using StraightLinePrograms: StraightLinePrograms
using Adapt: Adapt
using Distributed: Distributed
using KernelAbstractions: KernelAbstractions
using SemialgebraicSets: SemialgebraicSets
using Serialization: Serialization

include(joinpath(dirname(dirname(@__DIR__)), "workloads", "workloads.jl"))
include(joinpath(dirname(dirname(@__DIR__)), "workloads", "distributed.jl"))
include(joinpath(dirname(dirname(@__DIR__)), "workloads", "gpu.jl"))
include(joinpath(dirname(@__DIR__), "helpers", "jet_analysis.jl"))
include(joinpath(@__DIR__, "exemptions.jl"))

const HC = HomotopyContinuation
const CORE = HomotopyContinuationCore
const EXTENSION_MODULES = (
    Base.get_extension(CORE, :DistributedExt),
    Base.get_extension(CORE, :KernelAbstractionsExt),
    Base.get_extension(HC, :SemialgebraicSetsExt),
)
const PACKAGE = (
    HC, CORE, PolyhedralHomotopy, MonodromyHomotopy,
    StraightLinePrograms, DoubleDoubles,
)
const TARGETS = (PACKAGE..., EXTENSION_MODULES...)

# `FixedParameterHomotopy` forwards to methods the wrapped user homotopy must define.
function extension_contract(report)
    report isa JET.MethodErrorReport || return false
    method = report.vst[end].linfo.def
    return method isa Method && occursin("FixedParameterHomotopy", string(method.sig))
end

errors(result) = filter(r -> !moshi_binding(r) && !extension_contract(r), JET.get_reports(result))

const ALL_WORKLOADS = (
    Workloads.workloads()...,
    DistributedWorkloads.workloads()...,
    GPUWorkloads.workloads()...,
)
function run_workload(v::Val{N}) where {N}
    N in DistributedWorkloads.workloads() && return DistributedWorkloads.run(v)
    N in GPUWorkloads.workloads() && return GPUWorkloads.run(v)
    return Workloads.run(v)
end

foreach(name -> run_workload(Val(name)), ALL_WORKLOADS)
const SPECIALIZATIONS = compiled_specializations(TARGETS)

# Negative control: verify `unexempted_dispatch` catches dynamic dispatch and
# respects callee-narrowed exemptions in an isolated local module. Run after
# `compiled_specializations` so JET's own inference does not pollute `SPECIALIZATIONS`.
module JETNegativeControl
    clean_add(x::Float64, y::Float64) = x + y
    dynamic_box(r::Base.RefValue{Any}) = r[] + 1.0
end

@static if isempty(VERSION.prerelease)
    @testset "JET negative controls" begin
        owners = (JETNegativeControl,)
        pattern = r"^test/quality/jet\.jl$"
        empty_ex = Dict{Tuple{Symbol, String, String}, String}()

        @test isempty(
            unexempted_dispatch(
                Tuple{typeof(JETNegativeControl.clean_add), Float64, Float64},
                owners, empty_ex; source_pattern = pattern,
            )
        )

        tt_dyn = Tuple{typeof(JETNegativeControl.dynamic_box), Base.RefValue{Any}}
        @test !isempty(unexempted_dispatch(tt_dyn, owners, empty_ex; source_pattern = pattern))

        wrong_callee = Dict((:dynamic_box, "test/quality/jet.jl", "Base") => "wrong callee")
        @test !isempty(unexempted_dispatch(tt_dyn, owners, wrong_callee; source_pattern = pattern))

        exact_ex = Dict((:dynamic_box, "test/quality/jet.jl", ":self") => "expected box")
        hit = Set{Tuple}()
        @test isempty(unexempted_dispatch(tt_dyn, owners, exact_ex, hit; source_pattern = pattern))
        @test (:dynamic_box, "test/quality/jet.jl", ":self") in hit
    end

    @testset "JET report_package" begin
        test_no_reports(errors(JET.report_package(HC; target_modules = PACKAGE)))
        test_no_reports(errors(JET.report_package(CORE; target_modules = PACKAGE)))
        test_no_reports(errors(JET.report_package(PolyhedralHomotopy; target_modules = PACKAGE)))
        test_no_reports(errors(JET.report_package(MonodromyHomotopy; target_modules = PACKAGE)))
        @testset "$(nameof(m))" for m in EXTENSION_MODULES
            @test m isa Module
            test_no_reports(errors(JET.report_package(m; target_modules = (m,))))
        end
    end

    test_jet_workloads(
        run_workload, ALL_WORKLOADS, SPECIALIZATIONS;
        targets = TARGETS, exemptions = EXEMPTIONS, ignore = extension_contract,
    )
end
