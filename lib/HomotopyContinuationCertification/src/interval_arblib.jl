# Endpoints are rounded outward so that the enclosure is preserved.
function IComplexF64(
        z::Arblib.AcbLike,
        a::Arblib.Arf = Arblib.Arf(; prec = 53),
        b::Arblib.Arf = Arblib.Arf(; prec = 53),
    )
    Arblib.get_interval!(a, b, Arblib.realref(z); prec = 53)
    re = Interval(Arblib.get_d(a, RoundDown), Arblib.get_d(b, RoundUp))
    Arblib.get_interval!(a, b, Arblib.imagref(z); prec = 53)
    im = Interval(Arblib.get_d(a, RoundDown), Arblib.get_d(b, RoundUp))
    return IComplexF64(re, im)
end

function acb_matrix(x::AbstractVector{IComplexF64})::AcbMatrix
    n = length(x)
    y = AcbMatrix(n, 1; prec = 53)
    @inbounds for i in 1:n
        Arblib.ref(y, i, 1)[] = x[i]
    end
    return y
end

function Base.convert(
        ::Type{T},
        x::AbstractVector{IComplexF64},
    ) where {
        T <: Union{Arblib.AcbVector, Arblib.AcbRefVector, Arblib.AcbMatrix, Arblib.AcbRefMatrix},
    }
    n = length(x)
    if T <: Union{Arblib.AcbMatrix, Arblib.AcbRefMatrix}
        y = T(n, 1; prec = 53)
        @inbounds for i in 1:n
            Arblib.ref(y, i, 1)[] = x[i]
        end
        return y
    end
    y = T(n; prec = 53)
    @inbounds for i in 1:n
        y[i] = x[i]
    end
    return y
end

function Base.setindex!(z::Union{Arblib.Acb, Arblib.AcbRef}, x::IComplexF64)
    rz = Arblib.realref(z)
    iz = Arblib.imagref(z)
    Arblib.midref(rz)[] = mid(real(x))
    Arblib.midref(iz)[] = mid(imag(x))
    Arblib.radref(rz)[] = rad(real(x))
    Arblib.radref(iz)[] = rad(imag(x))
    return z
end
function Base.setindex!(
        A::Union{Arblib.AcbMatrix, Arblib.AcbRefMatrix},
        x::IComplexF64,
        i::Integer,
        j::Integer,
    )
    Arblib.ref(A, i, j)[] = x
    return A
end
