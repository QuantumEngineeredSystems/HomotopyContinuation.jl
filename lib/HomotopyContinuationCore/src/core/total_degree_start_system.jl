struct TotalDegreeStartSystem <: AbstractSystem
    degrees::Vector{Int}
    scales::FSVec{Float64}
end

function TotalDegreeStartSystem(
        degrees::Vector{Int}, scales::AbstractVector{Float64},
    )::TotalDegreeStartSystem
    length(degrees) == length(scales) || throw(
        ArgumentError(
            "degrees and scales must have the same length, got $(length(degrees)) and $(length(scales)).",
        ),
    )
    return TotalDegreeStartSystem(degrees, FSVec{Float64}(collect(Float64, scales)))
end

TotalDegreeStartSystem(degrees::Vector{Int})::TotalDegreeStartSystem =
    TotalDegreeStartSystem(degrees, ones(Float64, length(degrees)))

clone_system(F::TotalDegreeStartSystem)::TotalDegreeStartSystem =
    TotalDegreeStartSystem(copy(F.degrees), copy(F.scales))

Base.size(F::TotalDegreeStartSystem)::Tuple{Int, Int} =
    (length(F.degrees), length(F.degrees))

@inline function td_pow(x, degree::Int)
    degree == 1 && return x
    degree == 2 && return x * x
    degree == 3 && return (x * x) * x
    if degree == 4
        x2 = x * x
        return x2 * x2
    end
    return Base.power_by_squaring(x, degree)
end

@inline total_degree_value(x, degree::Int) = td_pow(x, degree) - one(x)
@inline total_degree_jacobian_entry(x, degree::Int) =
    degree <= 1 ? (degree == 1 ? one(x) : zero(x)) : degree * td_pow(x, degree - 1)

function evaluate!(
        u::FSVec{ComplexF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = F.scales[i] * total_degree_value(x[i], F.degrees[i])
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexDF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = ComplexF64(F.scales[i] * total_degree_value(x[i], F.degrees[i]))
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexDF64}, ::FSVec{ComplexF64},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = F.scales[i] * total_degree_value(x[i], F.degrees[i])
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{ComplexF64}, U::FSMat{ComplexF64},
        F::TotalDegreeStartSystem, x::FSVec{ComplexF64}, ::FSVec{ComplexF64},
    )::Nothing
    fill!(U, zero(ComplexF64))
    @inbounds for i in eachindex(u)
        degree = F.degrees[i]
        s_i = F.scales[i]
        x_i = x[i]
        u[i] = s_i * total_degree_value(x_i, degree)
        U[i, i] = s_i * total_degree_jacobian_entry(x_i, degree)
    end
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{1}, ::TotalDegreeStartSystem,
        ::FSVec{ComplexF64}, ::TaylorVector{2, ComplexF64},
    )::Nothing
    fill!(u, zero(ComplexF64))
    return nothing
end

function taylor!(
        u::FSVec{ComplexF64}, ::Val{K}, F::TotalDegreeStartSystem,
        tx::TaylorVector{N, ComplexF64},
        ::Union{FSVec{ComplexF64}, TaylorVector{<:Any, ComplexF64}},
    )::Nothing where {K, N}
    @inbounds for i in eachindex(u)
        u[i] = F.scales[i] * taylor_op_pow_int(tx[i], F.degrees[i])[K]
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, ::Val{2},
        F::TotalDegreeStartSystem, tx::TaylorVector{3, ComplexF64},
        ::FSVec{ComplexF64},
    )::Nothing
    data = tx.data
    @inbounds for i in eachindex(u_prev, u_curr)
        s_i = F.scales[i]
        d = F.degrees[i]
        if d == 2
            x0 = data[1, i]
            x1 = data[2, i]
            x2 = data[3, i]
            u_prev[i] = (2.0 * s_i) * (x0 * x1)
            u_curr[i] = s_i * (2.0 * (x0 * x2) + x1 * x1)
        elseif d == 1
            u_prev[i] = s_i * data[2, i]
            u_curr[i] = s_i * data[3, i]
        elseif d == 3
            x0 = data[1, i]
            x1 = data[2, i]
            x2 = data[3, i]
            x0_2 = x0 * x0
            u_prev[i] = (3.0 * s_i) * (x0_2 * x1)
            u_curr[i] = (3.0 * s_i) * (x0_2 * x2 + x0 * (x1 * x1))
        else
            p_i = taylor_op_pow_int(tx[i], d)
            u_prev[i] = s_i * p_i[1]
            u_curr[i] = s_i * p_i[2]
        end
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{ComplexF64}, u_curr::FSVec{ComplexF64}, ::Val{3},
        F::TotalDegreeStartSystem, tx::TaylorVector{4, ComplexF64},
        ::FSVec{ComplexF64},
    )::Nothing
    data = tx.data
    @inbounds for i in eachindex(u_prev, u_curr)
        s_i = F.scales[i]
        d = F.degrees[i]
        if d == 2
            x0 = data[1, i]
            x1 = data[2, i]
            x2 = data[3, i]
            x3 = data[4, i]
            u_prev[i] = s_i * (2.0 * (x0 * x2) + x1 * x1)
            u_curr[i] = (2.0 * s_i) * (x0 * x3 + x1 * x2)
        elseif d == 1
            u_prev[i] = s_i * data[3, i]
            u_curr[i] = s_i * data[4, i]
        elseif d == 3
            x0 = data[1, i]
            x1 = data[2, i]
            x2 = data[3, i]
            x3 = data[4, i]
            x0_2 = x0 * x0
            x1_2 = x1 * x1
            u_prev[i] = (3.0 * s_i) * (x0_2 * x2 + x0 * x1_2)
            u_curr[i] = s_i * (3.0 * (x0_2 * x3 + 2.0 * (x0 * x1 * x2)) + x1_2 * x1)
        else
            p_i = taylor_op_pow_int(tx[i], d)
            u_prev[i] = s_i * p_i[2]
            u_curr[i] = s_i * p_i[3]
        end
    end
    return nothing
end
