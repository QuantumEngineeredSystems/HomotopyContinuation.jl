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
        x::FSVec{ComplexDF64}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = ComplexF64(F.scales[i] * total_degree_value(x[i], F.degrees[i]))
    end
    return nothing
end

function evaluate!(
        u::FSVec{ComplexDF64}, F::TotalDegreeStartSystem,
        x::FSVec{ComplexDF64}, ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing
    @inbounds for i in eachindex(u)
        u[i] = F.scales[i] * total_degree_value(x[i], F.degrees[i])
    end
    return nothing
end

function evaluate_and_jacobian!(
        u::FSVec{T}, U::FSMat{T},
        F::TotalDegreeStartSystem, x::FSVec{T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
    fill!(U, zero(T))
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
        u::FSVec{T}, ::Val{1}, ::TotalDegreeStartSystem,
        ::FSVec{T}, ::TaylorVector{2, P},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    fill!(u, zero(T))
    return nothing
end

function taylor!(
        u::FSVec{T}, ::Val{K}, F::TotalDegreeStartSystem,
        tx::TaylorVector{N, T},
        ::Union{FSVec{P}, TaylorVector{<:Any, P}},
    )::Nothing where {K, N, T <: Union{ComplexF64, ComplexDF64}, P <: Union{ComplexF64, ComplexDF64}}
    @inbounds for i in eachindex(u)
        u[i] = F.scales[i] * taylor_op_pow_int(tx[i], F.degrees[i])[K]
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, ::Val{2},
        F::TotalDegreeStartSystem, tx::TaylorVector{3, T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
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
            u_prev[i] = s_i * (3.0 * (x0_2 * x1))
            u_curr[i] = s_i * (3.0 * (x0_2 * x2 + x0 * (x1 * x1)))
        else
            p_i = taylor_op_pow_int(tx[i], d)
            u_prev[i] = s_i * p_i[1]
            u_curr[i] = s_i * p_i[2]
        end
    end
    return nothing
end

function taylor_pair!(
        u_prev::FSVec{T}, u_curr::FSVec{T}, ::Val{3},
        F::TotalDegreeStartSystem, tx::TaylorVector{4, T},
        ::Union{FSVec{ComplexF64}, FSVec{ComplexDF64}},
    )::Nothing where {T <: Union{ComplexF64, ComplexDF64}}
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
            u_prev[i] = s_i * (3.0 * (x0_2 * x2 + x0 * x1_2))
            u_curr[i] = s_i * (3.0 * (x0_2 * x3 + 2.0 * (x0 * x1 * x2)) + x1_2 * x1)
        else
            p_i = taylor_op_pow_int(tx[i], d)
            u_prev[i] = s_i * p_i[2]
            u_curr[i] = s_i * p_i[3]
        end
    end
    return nothing
end
