# Shared CheckConcreteStructs contract helper for root and subpackage
# `concrete_types.jl` scripts. Requires `Test` and `CheckConcreteStructs.all_concrete`
# to be in scope.

function parametric_instantiations!(found, T, seen, modules)
    T in seen && return found
    push!(seen, T)
    if T isa Union
        parametric_instantiations!(found, T.a, seen, modules)
        parametric_instantiations!(found, T.b, seen, modules)
    elseif T isa DataType
        own = T.name.module in modules
        own && !isempty(T.parameters) && isconcretetype(T) && isstructtype(T) &&
            !(T <: Function) && push!(found, T)
        foreach(p -> parametric_instantiations!(found, p, seen, modules), T.parameters)
        own && isconcretetype(T) &&
            foreach(F -> parametric_instantiations!(found, F, seen, modules), fieldtypes(T))
    end
    return found
end

function workload_instantiations(modules, run, workloads)
    outputs = map(name -> run(Val(name)), workloads)
    found, seen = Set{DataType}(), Set{Any}()
    for mod in modules, name in names(mod; all = true)
        isdefined(mod, name) || continue
        for method in methods(getfield(mod, name))
            method.module in modules || continue
            for mi in Base.specializations(method)
                mi isa Core.MethodInstance &&
                    parametric_instantiations!(found, mi.specTypes, seen, modules)
            end
        end
    end
    foreach(output -> parametric_instantiations!(found, typeof(output), seen, modules), outputs)
    return found
end

function test_concrete_types(modules, run, workloads)
    @testset "CheckConcreteStructs" begin
        for mod in modules, name in names(mod; all = true)
            isdefined(mod, name) || continue
            T = getfield(mod, name)
            T isa Type || continue
            (isabstracttype(T) || T isa UnionAll) && continue
            isstructtype(T) || continue
            parentmodule(T) === mod || continue
            label = length(modules) == 1 ? "$name" : "$(nameof(mod)).$name"
            @testset "$label" begin
                @test all_concrete(T; verbose = false)
            end
        end
        @testset "$T" for T in sort!(collect(workload_instantiations(modules, run, workloads)); by = string)
            @test all_concrete(T; verbose = false)
        end
    end
    return nothing
end
