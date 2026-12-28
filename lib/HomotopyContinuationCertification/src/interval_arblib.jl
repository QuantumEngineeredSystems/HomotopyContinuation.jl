# Outward-rounded conversion bridges between `CertifiedIntervals.IComplexF64` and `Arblib.Acb`.

function acb_to_icomplex(
        z::Arblib.AcbLike,
        a::Arblib.Arf = Arblib.Arf(; prec = 53),
        b::Arblib.Arf = Arblib.Arf(; prec = 53),
    )::IComplexF64
    Arblib.get_interval!(a, b, Arblib.realref(z); prec = 53)
    re = Interval(Arblib.get_d(a, RoundDown), Arblib.get_d(b, RoundUp))
    Arblib.get_interval!(a, b, Arblib.imagref(z); prec = 53)
    im = Interval(Arblib.get_d(a, RoundDown), Arblib.get_d(b, RoundUp))
    return IComplexF64(re, im)
end

function set_acb!(z::Union{Arblib.Acb, Arblib.AcbRef}, x::IComplexF64)
    rz = Arblib.realref(z)
    iz = Arblib.imagref(z)
    Arblib.midref(rz)[] = mid(real(x))
    Arblib.midref(iz)[] = mid(imag(x))
    Arblib.radref(rz)[] = rad(real(x))
    Arblib.radref(iz)[] = rad(imag(x))
    return z
end

function acb_matrix(x::AbstractVector{IComplexF64})::AcbMatrix
    n = length(x)
    y = AcbMatrix(n, 1; prec = 53)
    @inbounds for i in 1:n
        set_acb!(Arblib.ref(y, i, 1), x[i])
    end
    return y
end

function acb_ref_vector(x::AbstractVector{IComplexF64})::AcbRefVector
    n = length(x)
    y = AcbRefVector(n; prec = 53)
    @inbounds for i in 1:n
        set_acb!(y[i], x[i])
    end
    return y
end
