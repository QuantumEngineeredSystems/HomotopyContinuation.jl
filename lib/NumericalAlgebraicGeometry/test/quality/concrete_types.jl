using Test
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry as NAG
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))

# Concrete instantiations of package parametric structs reachable from a type:
# its parameters, union members and, for package types, its field types.
function parametric_instantiations!(found, T, seen)
    T in seen && return found
    push!(seen, T)
    if T isa Union
        parametric_instantiations!(found, T.a, seen)
        parametric_instantiations!(found, T.b, seen)
    elseif T isa DataType
        own = T.name.module === NAG
        own && !isempty(T.parameters) && isconcretetype(T) && isstructtype(T) &&
            !(T <: Function) && push!(found, T)
        foreach(p -> parametric_instantiations!(found, p, seen), T.parameters)
        own && isconcretetype(T) &&
            foreach(F -> parametric_instantiations!(found, F, seen), fieldtypes(T))
    end
    return found
end

# Instantiations in the signatures the workloads compiled and in the values they return.
function workload_instantiations()
    outputs = map(name -> GeometryWorkloads.run(Val(name)), GeometryWorkloads.workloads())
    found, seen = Set{DataType}(), Set{Any}()
    for name in names(NAG; all = true)
        isdefined(NAG, name) || continue
        for method in methods(getfield(NAG, name))
            method.module === NAG || continue
            for mi in Base.specializations(method)
                mi isa Core.MethodInstance && parametric_instantiations!(found, mi.specTypes, seen)
            end
        end
    end
    foreach(output -> parametric_instantiations!(found, typeof(output), seen), outputs)
    return found
end

@testset "CheckConcreteStructs" begin
    for name in names(NAG; all = true)
        isdefined(NAG, name) || continue
        T = getfield(NAG, name)
        T isa Type || continue
        (isabstracttype(T) || T isa UnionAll) && continue
        isstructtype(T) || continue
        parentmodule(T) === NAG || continue
        @testset "$name" begin
            @test all_concrete(T; verbose = false)
        end
    end
    @testset "$T" for T in sort!(collect(workload_instantiations()); by = string)
        @test all_concrete(T; verbose = false)
    end
end
