magF64(x, mag::Mag) = Arblib.get(Arblib.get!(mag, x))

function arb_ε_inflation_krawczyk(
        arb::AcbCertCache,
        p::CertificationParameters;
        prec::Int,
        refine::Bool = true,
    )
    C = arb.C
    r₀ = arb.r₀
    Δx₀ = arb.Δx₀
    x̃₀ = arb.x̃₀
    x₀ = arb.x₀
    x₁ = arb.x₁
    J_x₀ = arb.J_x₀
    M = arb.M
    δx = arb.δx
    m = arb.mag
    ip = arb_interval_params(p)
    # These buffers are free once their producer has run; reuse them as scratch.
    x̃₀′ = x̄₁ = Δx₀

    acc = Inf
    max_iters = 10
    tol = exp2(-prec + 8)
    refreshed = false
    for i in 1:max_iters
        acb_execute!(r₀, arb.eval_interpreter, x̃₀, ip)
        Arblib.mul!(Δx₀, C, r₀)
        acc_new = Arblib.get(Arblib.bound_inf_norm!(m, Δx₀))
        norm_x = Arblib.get(Arblib.bound_inf_norm!(m, x̃₀))
        scale_x = max(1.0, norm_x)
        if acc_new > acc
            if refine && !refreshed && acc <= 1.0e-4 * scale_x
                acb_execute_jacobian!(J_x₀, arb.jac_interpreter, x̃₀, ip)
                Arblib.approx_inv!(C, J_x₀)
                refreshed = true
                Arblib.mul!(Δx₀, C, r₀)
                acc_new = Arblib.get(Arblib.bound_inf_norm!(m, Δx₀))
                acc_new > acc && break
            else
                break
            end
        end
        # Break BEFORE updating `x̃₀` so `Δx₀ == C * F(x̃₀)` stays consistent for Krawczyk.
        (acc_new <= tol * scale_x || i == max_iters) && break
        acc = acc_new
        Arblib.sub!(x̃₀, x̃₀, Δx₀)
        Arblib.get_mid!(x̃₀, x̃₀)
        if refine && !refreshed && i >= 2 && acc <= 1.0e-4 * scale_x
            # Refresh Float64 preconditioner C once inside the root's local basin.
            acb_execute_jacobian!(J_x₀, arb.jac_interpreter, x̃₀, ip)
            Arblib.approx_inv!(C, J_x₀)
            refreshed = true
        end
    end

    # ε-inflation around mid(x̃₀). The radius increase 2^(prec/4) is dynamic to
    # avoid hitting the precision limit in poorly-conditioned situations.
    n = size(x̃₀, 1)
    Arblib.get_mid!(x₀, x̃₀)
    incr_factor = exp2(div(prec, 4))
    mach_eps = exp2(-prec)
    for i in 1:n
        m[] = max(magF64(Δx₀[i], m), mach_eps) * incr_factor
        Arblib.add_error!(x₀[i], m)
    end

    acb_execute_jacobian!(J_x₀, arb.jac_interpreter, x₀, ip)

    # M = C * J(x₀) - I
    Arblib.mul!(M, C, J_x₀)
    for i in 1:n
        Arblib.sub!(M[i, i], M[i, i], 1)
    end

    # Necessary condition ‖M‖ < 1/√2, lower-bounded by 0.7071.
    if Arblib.get(Arblib.bound_inf_norm!(m, M)) < 0.7071
        # x₁ = (x̃₀ - Δx₀) - (C * J(x₀) - I) * (x₀ - x̃₀)
        Arblib.sub!(δx, x₀, x̃₀)
        Arblib.mul!(x₁, M, δx)
        Arblib.sub!(x̃₀′, x̃₀, Δx₀)
        Arblib.sub!(x₁, x̃₀′, x₁)

        certified = Bool(Arblib.contains(x₀, x₁))
        Arblib.conjugate!(x̄₁, x₁)
        is_real = Bool(Arblib.contains(x₀, x̄₁))
    else
        certified = false
        is_real = false
    end

    if !certified
        Arblib.approx_inv!(C, J_x₀)
    end

    return certified, is_real
end

function extended_prec_certify_solution(
        F::System,
        solution_candidate::Vector{ComplexF64},
        x̃₀::AbstractVector,
        C::Matrix{ComplexF64},
        cert_params::CertificationParameters,
        cert_cache::CertificationCache,
        index::Int,
        is_real_system::Bool,
        ::Type{CertT},
        max_precision::Int,
        start_precision::Int,
        refine::Bool = true,
    ) where {CertT <: AbstractSolutionCertificate}
    n = size(C, 1)
    prec = start_precision
    arb = arb_cert_cache(cert_cache, prec)

    @inbounds for j in 1:n, i in 1:n
        Arblib.set!(arb.C[i, j], C[i, j])
    end
    @inbounds for i in 1:n
        Arblib.set!(arb.x̃₀[i], x̃₀[i])
    end

    # Precision is raised only while the next step fits `max_precision`, so a failed
    # certificate reports the precision last attempted and the cache never overshoots.
    retried_at_prec = false
    while true
        certified, is_real =
            arb_ε_inflation_krawczyk(arb, cert_params; prec = prec, refine = refine)
        is_real_system || (is_real = false)

        if certified
            x₁ = AcbMatrix(arb.x₁)
            x₀ = AcbMatrix(arb.x₀)
            is_complex_sol = any(
                i -> !Bool(Arblib.contains_zero(Arblib.imagref(Arblib.ref(x₁, i, 1)))),
                1:n,
            )
            is_complex_sol && (is_real = false)
            solution = ComplexF64[ComplexF64(Arblib.ref(x₁, i, 1)) for i in 1:n]
            return arb_certificate(
                CertT, solution_candidate, is_real, is_complex_sol, index, prec,
                x₀, x₁, arb.x̃₀, arb.C, solution,
            )
        end

        if refine && !retried_at_prec
            # `arb_ε_inflation_krawczyk` just refreshed `arb.C = inv(J(x₀))` at full `prec`;
            # retry once at this precision before escalating.
            retried_at_prec = true
            continue
        end

        prec + 64 > max_precision && break
        next_prec = prec + 64
        next_arb = arb_cert_cache(cert_cache, next_prec)
        @inbounds for j in 1:n, i in 1:n
            Arblib.set!(next_arb.C[i, j], arb.C[i, j])
        end
        @inbounds for i in 1:n
            Arblib.set!(next_arb.x̃₀[i], arb.x̃₀[i])
        end
        prec = next_prec
        arb = next_arb
        retried_at_prec = false
    end

    return uncertified_certificate(CertT, solution_candidate, index, prec)
end
