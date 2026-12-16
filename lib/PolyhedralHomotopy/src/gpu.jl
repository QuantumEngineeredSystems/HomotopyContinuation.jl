function lower_tracking_plan(
        plan::TrackingPlan{PolyhedralRoute, PolyhedralStart},
        selected_idxs::Vector{Int},
    )::GPUHomotopySpec
    r = plan_route(plan)
    topts = tracker_options(plan)
    eopts = endgame_options(plan)
    m, n = size(r.support_system)
    m == n || return gpu_polyhedral_spec(
        r.support_system, ComplexF64[], ComplexF64[],
        Matrix{Float64}(undef, 0, 0), Float64[], Float64[], Int32[],
        Vector{ComplexF64}[], selected_idxs, topts, eopts,
    )
    np = sum(length, r.start_coeffs; init = 0)
    (np > 0 && np == sum(length, r.target_coeffs; init = 0)) || return gpu_polyhedral_spec(
        r.support_system, ComplexF64[], ComplexF64[],
        Matrix{Float64}(undef, 0, 0), Float64[], Float64[], Int32[],
        Vector{ComplexF64}[], selected_idxs, topts, eopts,
    )

    nstarts = length(plan.starts)
    nstarts == 0 && return gpu_polyhedral_spec(
        r.support_system, ComplexF64[], ComplexF64[],
        Matrix{Float64}(undef, 0, 0), Float64[], Float64[], Int32[],
        Vector{ComplexF64}[], selected_idxs, topts, eopts,
    )

    starts = plan.starts
    unique_cells = starts.cells
    cell_idx = starts.cell_index
    starts_vec = start_points(starts)

    ncells = length(unique_cells)
    start_p = Vector{ComplexF64}(undef, np)
    target_p = Vector{ComplexF64}(undef, np)
    pos = 0
    @inbounds for (sc, tc) in zip(r.start_coeffs, r.target_coeffs)
        for j in eachindex(sc, tc)
            pos += 1
            start_p[pos] = sc[j]
            target_p[pos] = tc[j]
        end
    end

    # Log-time toric weights normalized per cell by 1 / s_min so min positive weight is 1.0.
    # Under s = exp(-τ), τ decreases monotonically from τ0 -> 0 with no Stage 1/2 restart.
    poly_w = Matrix{Float64}(undef, np, ncells)
    poly_w_max = Vector{Float64}(undef, ncells)
    poly_tau0 = Vector{Float64}(undef, ncells)
    raw = Vector{Float64}(undef, np)
    @inbounds for c in 1:ncells
        cell = unique_cells[c]
        l = 1
        s_max = 0.0
        s_min = Inf
        for (i, Ai) in enumerate(r.support)
            wi = r.lifting[i]
            betai = cell.β[i]
            mi = size(Ai, 2)
            ai, bi = cell.indices[i]
            for j in 1:mi
                if j == ai || j == bi
                    raw[l] = 0.0
                else
                    sij = Float64(wi[j]) - betai
                    for k in 1:n
                        sij += Float64(Ai[k, j]) * cell.normal[k]
                    end
                    raw[l] = sij
                    s_max = max(s_max, sij)
                    s_min = min(s_min, sij)
                end
                l += 1
            end
        end
        if isfinite(s_min) && s_min > 0.0
            inv_smin = inv(s_min)
            for j in 1:np
                poly_w[j, c] = raw[j] * inv_smin
            end
            poly_w_max[c] = s_max * inv_smin
            poly_tau0[c] = 32.0
        else
            for j in 1:np
                poly_w[j, c] = 0.0
            end
            poly_w_max[c] = 0.0
            poly_tau0[c] = 0.0
        end
    end

    return gpu_polyhedral_spec(
        r.support_system, start_p, target_p,
        poly_w, poly_w_max, poly_tau0, cell_idx,
        starts_vec, selected_idxs, topts, eopts,
    )
end

@inline gpu_start_point(s::PolyhedralStart)::Vector{ComplexF64} =
    Vector{ComplexF64}(view(s.points, :, s.col))
@inline extract_endgame_tracker(ws::PolyhedralWorkerState)::EndgameTracker = ws.coeff_tracker
