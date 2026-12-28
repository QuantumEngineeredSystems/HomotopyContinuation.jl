using Test
using AllocCheck: check_allocs
import HomotopyContinuationCertification as Cert
using CertifiedIntervals:
    Interval, IComplexF64,
    mid, diam, rad, mag, mig, hull, isinterior, sqr, inf_norm_bound
using HomotopyContinuationCertification: CertificationCache

@testset "AllocCheck: certification pure kernels" begin
    @testset "Interval{Float64} arithmetic" begin
        I = Interval{Float64}
        @test isempty(check_allocs(+, (I, I); ignore_throw = true))
        @test isempty(check_allocs(-, (I, I); ignore_throw = true))
        @test isempty(check_allocs(*, (I, I); ignore_throw = true))
        @test isempty(check_allocs(/, (I, I); ignore_throw = true))
        @test isempty(check_allocs(muladd, (I, I, I); ignore_throw = true))
        @test isempty(check_allocs(sqr, (I,); ignore_throw = true))
        @test isempty(check_allocs(mid, (I,); ignore_throw = true))
        @test isempty(check_allocs(diam, (I,); ignore_throw = true))
        @test isempty(check_allocs(rad, (I,); ignore_throw = true))
        @test isempty(check_allocs(mag, (I,); ignore_throw = true))
        @test isempty(check_allocs(mig, (I,); ignore_throw = true))
        @test isempty(check_allocs(hull, (I, I); ignore_throw = true))
        @test isempty(check_allocs(isinterior, (I, I); ignore_throw = true))
    end

    @testset "IComplexF64 arithmetic" begin
        Z = IComplexF64
        @test isempty(check_allocs(+, (Z, Z); ignore_throw = true))
        @test isempty(check_allocs(-, (Z, Z); ignore_throw = true))
        @test isempty(check_allocs(*, (Z, Z); ignore_throw = true))
        @test isempty(check_allocs(/, (Z, Z); ignore_throw = true))
        @test isempty(check_allocs(muladd, (Z, Z, Z); ignore_throw = true))
        @test isempty(check_allocs(mag, (Z,); ignore_throw = true))
        @test isempty(check_allocs(isinterior, (Z, Z); ignore_throw = true))
    end

    @testset "Krawczyk and preconditioner kernels" begin
        @test isempty(
            check_allocs(
                Cert.invert_preconditioner!,
                (Matrix{ComplexF64}, Matrix{ComplexF64}, Vector{Int});
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                Cert.sqr_mul!,
                (Vector{IComplexF64}, Matrix{ComplexF64}, Vector{IComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                Cert.sqr_mul!,
                (Matrix{IComplexF64}, Matrix{ComplexF64}, Matrix{IComplexF64});
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                inf_norm_bound,
                (Matrix{IComplexF64},);
                ignore_throw = true,
            )
        )
        @test isempty(
            check_allocs(
                Cert.ε_inflation_krawczyk,
                (
                    Vector{ComplexF64},
                    Cert.CertificationParameters,
                    Matrix{ComplexF64},
                    CertificationCache,
                );
                ignore_throw = true,
            )
        )
    end
end
