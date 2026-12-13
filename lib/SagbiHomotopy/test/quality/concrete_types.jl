using Test
using SagbiHomotopy: SagbiHomotopy as SH
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))

function parametric_instantiations!(found, T, seen)
    T in seen && return found
    push!(seen, T)
    if T isa Union
        parametric_instantiations!(found, T.a, seen)
        parametric_instantiations!(found, T.b, seen)
    elseif T isa DataType
        own = T.name.module === SH
        own && !isempty(T.parameters) && isconcretetype(T) && isstructtype(T) &&
            !(T <: Function) && push!(found, T)
        foreach(p -> parametric_instantiations!(found, p, seen), T.parameters)
        own && isconcretetype(T) &&
            foreach(F -> parametric_instantiations!(found, F, seen), fieldtypes(T))
    end
    return found
end

function workload_instantiations()
    outputs = map(name -> SagbiWorkloads.run(Val(name)), SagbiWorkloads.workloads())
    found, seen = Set{DataType}(), Set{Any}()
    for name in names(SH; all = true)
        isdefined(SH, name) || continue
        for method in methods(getfield(SH, name))
            method.module === SH || continue
            for mi in Base.specializations(method)
                mi isa Core.MethodInstance && parametric_instantiations!(found, mi.specTypes, seen)
            end
        end
    end
    foreach(output -> parametric_instantiations!(found, typeof(output), seen), outputs)
    return found
end

@testset "CheckConcreteStructs" begin
    for name in names(SH; all = true)
        isdefined(SH, name) || continue
        T = getfield(SH, name)
        T isa Type || continue
        (isabstracttype(T) || T isa UnionAll) && continue
        isstructtype(T) || continue
        parentmodule(T) === SH || continue
        @testset "$name" begin
            @test all_concrete(T; verbose = false)
        end
    end
    @testset "$T" for T in sort!(collect(workload_instantiations()); by = string)
        @test all_concrete(T; verbose = false)
    end
end
