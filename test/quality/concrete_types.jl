using Test
using CheckConcreteStructs: all_concrete
using HomotopyContinuation
using DoubleDoubles: DoubleDoubles
using StraightLinePrograms: StraightLinePrograms
using DynamicPolynomials: @polyvar

include(joinpath(dirname(dirname(@__DIR__)), "workloads", "workloads.jl"))

# Types from other packages (e.g. FunctionWrapper aliases) are filtered by parentmodule.
const _CONCRETE_SKIP = Set{Symbol}()
const PACKAGE = (HomotopyContinuation, StraightLinePrograms, DoubleDoubles)

# Concrete instantiations of package parametric structs reachable from a type:
# its parameters, union members and, for package types, its field types.
function parametric_instantiations!(found, T, seen)
    T in seen && return found
    push!(seen, T)
    if T isa Union
        parametric_instantiations!(found, T.a, seen)
        parametric_instantiations!(found, T.b, seen)
    elseif T isa DataType
        own = T.name.module in PACKAGE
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
    outputs = map(name -> Workloads.run(Val(name)), Workloads.workloads())
    found, seen = Set{DataType}(), Set{Any}()
    for mod in PACKAGE, name in names(mod; all = true)
        isdefined(mod, name) || continue
        for method in methods(getfield(mod, name))
            method.module in PACKAGE || continue
            for mi in Base.specializations(method)
                mi isa Core.MethodInstance && parametric_instantiations!(found, mi.specTypes, seen)
            end
        end
    end
    foreach(output -> parametric_instantiations!(found, typeof(output), seen), outputs)
    return found
end

@testset "CheckConcreteStructs" begin
    # Non-parametric structs
    for mod in PACKAGE, name in names(mod; all = true)
        name in _CONCRETE_SKIP && continue
        isdefined(mod, name) || continue
        T = getfield(mod, name)
        T isa Type || continue
        isabstracttype(T) && continue
        T isa UnionAll && continue
        isstructtype(T) || continue
        # Skip types defined in other packages (e.g. FunctionWrapper aliases)
        parentmodule(T) === mod || continue
        @testset "$name" begin
            @test all_concrete(T; verbose = false)
        end
    end

    # Parametric structs, at every concrete instantiation the workloads produce.
    @testset "$T" for T in sort!(collect(workload_instantiations()); by = string)
        @test all_concrete(T; verbose = false)
    end
end

@testset "concrete public result and option types" begin
    @test isconcretetype(typeof(Monodromy()))
end
