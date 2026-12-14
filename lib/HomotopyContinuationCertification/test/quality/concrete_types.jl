using Test
using HomotopyContinuationCertification: HomotopyContinuationCertification as Cert
using NumericalAlgebraicGeometry: NumericalAlgebraicGeometry
using CheckConcreteStructs: all_concrete

include(joinpath(dirname(dirname(@__DIR__)), "workloads.jl"))

const CHECKED_MODULES = (
    Cert,
    Base.get_extension(Cert, :NumericalAlgebraicGeometryExt),
)

# Concrete instantiations of package parametric structs reachable from a type:
# its parameters, union members and, for package types, its field types.
function parametric_instantiations!(found, T, seen)
    T in seen && return found
    push!(seen, T)
    if T isa Union
        parametric_instantiations!(found, T.a, seen)
        parametric_instantiations!(found, T.b, seen)
    elseif T isa DataType
        own = T.name.module in CHECKED_MODULES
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
    outputs = map(name -> CertificationWorkloads.run(Val(name)), CertificationWorkloads.workloads())
    found, seen = Set{DataType}(), Set{Any}()
    for mod in CHECKED_MODULES
        for name in names(mod; all = true)
            isdefined(mod, name) || continue
            for method in methods(getfield(mod, name))
                method.module in CHECKED_MODULES || continue
                for mi in Base.specializations(method)
                    mi isa Core.MethodInstance && parametric_instantiations!(found, mi.specTypes, seen)
                end
            end
        end
    end
    foreach(output -> parametric_instantiations!(found, typeof(output), seen), outputs)
    return found
end

@testset "CheckConcreteStructs" begin
    for mod in CHECKED_MODULES
        for name in names(mod; all = true)
            isdefined(mod, name) || continue
            T = getfield(mod, name)
            T isa Type || continue
            (isabstracttype(T) || T isa UnionAll) && continue
            isstructtype(T) || continue
            parentmodule(T) === mod || continue
            @testset "$(nameof(mod)).$name" begin
                @test all_concrete(T; verbose = false)
            end
        end
    end
    @testset "$T" for T in sort!(collect(workload_instantiations()); by = string)
        @test all_concrete(T; verbose = false)
    end
end
