"""
    GPUHomotopyKind

Classification of a work unit lowered for [`GPUExecutor`](@ref):

* `UNSUPPORTED`: no GPU lowering exists; delegate to [`fallback_executor`](@ref).
* `TOTAL_DEGREE`: `H(x, t) = γ t G(x) + (1 - t) F(x)` with an inline total-degree start
  system `G_i(x) = s_i (x_i^{d_i} - 1)`.
* `START_TARGET`: `H(x, t) = γ t G(x) + (1 - t) F(x)` with two straight-line programs.
* `PARAMETER`: `H(x, t) = F(x; t p₁ + (1 - t) p₀)`.
* `PARAMETER_SWEEP`: parameter homotopy swept across a batch of target parameters `p₀`.
* `POLYHEDRAL`: two-phase polyhedral homotopy (Phase 1 log-time toric homotopy per mixed
  cell followed by Phase 2 coefficient homotopy).
* `MONODROMY_LOOP`: 3-segment vector-parameter monodromy loop `p -> p₁ -> p₂ -> p`.
* `SUBSPACE_EXTRINSIC`: Grassmannian geodesic moving extrinsic affine slice rows.
* `SUBSPACE_INTRINSIC`: Grassmannian geodesic in intrinsic subspace coordinates.
"""
@enumx GPUHomotopyKind::Int8 begin
    UNSUPPORTED
    TOTAL_DEGREE
    START_TARGET
    PARAMETER
    PARAMETER_SWEEP
    POLYHEDRAL
    MONODROMY_LOOP
    SUBSPACE_EXTRINSIC
    SUBSPACE_INTRINSIC
end

"""
    GPUPathStatus

Outcome recorded per path by the device kernels of [`GPUExecutor`](@ref):

* `TRACKING`: still advancing across chunked launches.
* `CONVERGED`: reached `t = 0` and passed `ComplexF64` endpoint polish, residual, and
  condition checks on device.
* `NEEDS_POLISH`: reached `t = 0` on device, needs CPU `ComplexF64` refinement and
  endpoint verification.
* `HANDOFF`: paused at `t > 0` for CPU `EndgameTracker` continuation via `track!`.
* `RETRY_CPU`: track from the start solution on the CPU fallback executor.
* `AT_INFINITY`: diverging path confirmed on device by stabilized negative valuation and
  coordinate growth in the endgame.
* `SINGULAR_CONVERGED`: singular endpoint converged on device via Cauchy circle endgame
  and corank-1 deflation.
"""
@enumx GPUPathStatus::Int8 begin
    TRACKING
    CONVERGED
    NEEDS_POLISH
    HANDOFF
    RETRY_CPU
    AT_INFINITY
    SINGULAR_CONVERGED
end

"""
    GPUSLPData

Flat, serialization- and device-ready straight-line program extracted from a
[`System`](@ref) for [`GPUExecutor`](@ref). An empty instance has `n_instr == 0` and
`m == 0`.
"""
struct GPUSLPData
    args::Vector{DeviceInstructionArgs}
    runs::Vector{DeviceRun}
    constants::Vector{ComplexF64}
    u_rows::Vector{Int32}
    u_slots::Vector{Int32}
    U_assignments::Vector{JacobianAssignment}
    param_offset::Int32
    var_offset::Int32
    n_runs::Int32
    tape_len::Int32
    m::Int32
    n::Int32
    np::Int32
    all_u_assigned::Bool
    all_U_assigned::Bool
    algebraic::Bool
end

function empty_gpu_slp()::GPUSLPData
    return GPUSLPData(
        DeviceInstructionArgs[], DeviceRun[], ComplexF64[], Int32[], Int32[],
        JacobianAssignment[], Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), true, true, true,
    )
end

function build_gpu_slp(seq::InstructionSequence, n::Int, np::Int)::GPUSLPData
    prog = compile_device_program(seq)
    return GPUSLPData(
        prog.args,
        prog.runs,
        prog.constants,
        prog.u_rows,
        prog.u_slots,
        prog.U_assignments,
        prog.param_offset,
        prog.var_offset,
        Int32(length(prog.runs)),
        prog.scratch_len,
        Int32(seq.output_dim),
        Int32(n),
        Int32(np),
        seq.all_u_assigned,
        seq.all_U_assigned,
        prog.algebraic,
    )
end

"""
    GPULinearRows

Compressed sparse-row representation of affine equations `c ⋅ x - rhs = 0` (from
[`AffineChart`](@ref) or [`SlicedSystem`](@ref)) for [`GPUExecutor`](@ref).
"""
struct GPULinearRows
    offsets::Vector{Int32}
    vars::Vector{Int32}
    coeffs::Vector{ComplexF64}
    rhs::Vector{ComplexF64}
end

empty_gpu_linear_rows()::GPULinearRows =
    GPULinearRows(Int32[1], Int32[], ComplexF64[], ComplexF64[])

function append_chart_rows!(
        offsets::Vector{Int32}, vars::Vector{Int32}, coeffs::Vector{ComplexF64},
        rhs::Vector{ComplexF64}, chart::AffineChart,
    )::Nothing
    @inbounds for k in eachindex(chart.groups, chart.normals)
        g = chart.groups[k]
        c = chart.normals[k]
        for l in eachindex(g, c)
            push!(vars, Int32(g[l]))
            push!(coeffs, c[l])
        end
        push!(rhs, one(ComplexF64))
        push!(offsets, Int32(length(vars) + 1))
    end
    return nothing
end

function append_subspace_rows!(
        offsets::Vector{Int32}, vars::Vector{Int32}, coeffs::Vector{ComplexF64},
        rhs::Vector{ComplexF64}, Aᵗ::FSMat{ComplexF64}, b::FSVec{ComplexF64},
    )::Nothing
    n = size(Aᵗ, 1)
    k = size(Aᵗ, 2)
    @inbounds for row in 1:k
        for j in 1:n
            c = Aᵗ[j, row]
            iszero(c) && continue
            push!(vars, Int32(j))
            push!(coeffs, c)
        end
        push!(rhs, b[row])
        push!(offsets, Int32(length(vars) + 1))
    end
    return nothing
end

function chart_linear_rows(chart::AffineChart)::GPULinearRows
    isempty(chart) && return empty_gpu_linear_rows()
    offsets = Int32[1]
    vars = Int32[]
    coeffs = ComplexF64[]
    rhs = ComplexF64[]
    append_chart_rows!(offsets, vars, coeffs, rhs, chart)
    return GPULinearRows(offsets, vars, coeffs, rhs)
end

"""
    GPUSubspaceData

Grassmannian geodesic data for [`GPUHomotopyKind`](@ref)`.SUBSPACE_EXTRINSIC` and
`SUBSPACE_INTRINSIC`. Empty when `isempty(Θ)`.
"""
struct GPUSubspaceData
    Q::Matrix{ComplexF64}
    Q_cos::Matrix{ComplexF64}
    γ1::Matrix{ComplexF64}
    Θ::Vector{Float64}
    a0::Vector{ComplexF64}
    b0::Vector{ComplexF64}
    a_minus_b::Vector{ComplexF64}
    intrinsic::Bool
end

const EMPTY_F64_MAT = Matrix{Float64}(undef, 0, 0)
const EMPTY_CF64_MAT = Matrix{ComplexF64}(undef, 0, 0)
const EMPTY_GPU_SUBSPACE = GPUSubspaceData(
    EMPTY_CF64_MAT, EMPTY_CF64_MAT, EMPTY_CF64_MAT,
    Float64[], ComplexF64[], ComplexF64[], ComplexF64[], false,
)

"""
    GPUHomotopySpec

Concrete lowered description of a [`PathWork`](@ref) unit for [`GPUExecutor`](@ref).
When `kind == GPUHomotopyKind.UNSUPPORTED`, the caller delegates to
[`fallback_executor`](@ref).
"""
struct GPUHomotopySpec
    kind::GPUHomotopyKind.T
    target_jac::GPUSLPData
    target_eval::GPUSLPData
    start_jac::GPUSLPData
    td_degrees::Vector{Int32}
    td_scales::Vector{Float64}
    γ::ComplexF64
    start_p::Vector{ComplexF64}
    target_p::Vector{ComplexF64}
    target_ps::Matrix{ComplexF64}
    n_starts::Int
    first_target::Int
    target_rows::GPULinearRows
    homotopy_rows::GPULinearRows
    rand_A::Matrix{ComplexF64}
    rand_perm::Vector{Int32}
    poly_w::Matrix{Float64}
    poly_w_max::Vector{Float64}
    poly_tau0::Vector{Float64}
    poly_cell_idx::Vector{Int32}
    subspace::GPUSubspaceData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    chart::AffineChart
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
    n::Int
    m_target_full::Int
end

function unsupported_gpu_spec()::GPUHomotopySpec
    eslp = empty_gpu_slp()
    erows = empty_gpu_linear_rows()
    return GPUHomotopySpec(
        GPUHomotopyKind.UNSUPPORTED,
        eslp, eslp, eslp,
        Int32[], Float64[], one(ComplexF64),
        ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
        0, 1, erows, erows,
        EMPTY_CF64_MAT, Int32[],
        EMPTY_F64_MAT, Float64[], Float64[], Int32[],
        EMPTY_GPU_SUBSPACE,
        Vector{ComplexF64}[], Int[], AffineChart(),
        TrackerOptions(), EndgameOptions(), 0, 0,
    )
end

struct LoweredSystem
    ok::Bool
    jac::GPUSLPData
    eval::GPUSLPData
    rows::GPULinearRows
    n::Int
    m_full::Int
end

function unsupported_lowered_system()::LoweredSystem
    eslp = empty_gpu_slp()
    return LoweredSystem(false, eslp, eslp, empty_gpu_linear_rows(), 0, 0)
end

function lower_system_evaluator(
        S::SystemEvaluator, extra_chart::AffineChart = AffineChart(),
    )::LoweredSystem
    offsets = Int32[1]
    vars = Int32[]
    coeffs = ComplexF64[]
    rhs = ComplexF64[]
    return lower_system_evaluator!(S, extra_chart, offsets, vars, coeffs, rhs)
end

function lower_system_evaluator!(
        S::SystemEvaluator, extra_chart::AffineChart,
        offsets::Vector{Int32}, vars::Vector{Int32},
        coeffs::Vector{ComplexF64}, rhs::Vector{ComplexF64},
    )::LoweredSystem
    return @match S begin
        SystemBackend.Kernels(ev) => begin
            m, n = size(ev)
            np = nparameters(ev)
            seqs = instruction_sequences(EvaluatorKernels(ev))
            jac = build_gpu_slp(seqs.jacobian, n, np)
            ev_slp = build_gpu_slp(seqs.evaluate, n, np)
            isempty(extra_chart) || append_chart_rows!(offsets, vars, coeffs, rhs, extra_chart)
            rows = GPULinearRows(offsets, vars, coeffs, rhs)
            LoweredSystem(true, jac, ev_slp, rows, n, m + length(rhs))
        end
        SystemBackend.AffineChart(sys) => begin
            inner = lower_system_evaluator!(sys.system, AffineChart(), offsets, vars, coeffs, rhs)
            inner.ok || return inner
            append_chart_rows!(offsets, vars, coeffs, rhs, sys.chart)
            isempty(extra_chart) || append_chart_rows!(offsets, vars, coeffs, rhs, extra_chart)
            rows = GPULinearRows(offsets, vars, coeffs, rhs)
            LoweredSystem(true, inner.jac, inner.eval, rows, inner.n, Int(inner.jac.m) + length(rhs))
        end
        SystemBackend.Sliced(sys) => begin
            inner = lower_system_evaluator!(sys.system, AffineChart(), offsets, vars, coeffs, rhs)
            inner.ok || return inner
            append_subspace_rows!(offsets, vars, coeffs, rhs, sys.Aᵗ, sys.b)
            isempty(sys.chart) || append_chart_rows!(offsets, vars, coeffs, rhs, sys.chart)
            isempty(extra_chart) || append_chart_rows!(offsets, vars, coeffs, rhs, extra_chart)
            rows = GPULinearRows(offsets, vars, coeffs, rhs)
            LoweredSystem(true, inner.jac, inner.eval, rows, inner.n, Int(inner.jac.m) + length(rhs))
        end
        _ => unsupported_lowered_system()
    end
end

function lower_cloneable_system(F::CloneableSystem)::LoweredSystem
    return lower_system_evaluator(system_evaluator(F))
end

# Guard against huge systems whose per-path n x n Jacobian would thrash device memory.
const MAX_GPU_VARS = 64

# Cap total cell x monomial weight-table entries for polyhedral GPU lowering (~32 MiB).
const MAX_GPU_POLYHEDRAL_WEIGHTS = 4_000_000

"""
    gpu_polyhedral_spec(support_system, start_p, target_p, poly_w, poly_w_max, poly_tau0,
                        poly_cell_idx, starts, selected_idxs, tracker_options,
                        endgame_options) -> GPUHomotopySpec

Build a [`GPUHomotopySpec`](@ref) for a two-phase polyhedral homotopy lowered by
`PolyhedralHomotopy`. Returns `GPUHomotopyKind.UNSUPPORTED` when dimensions exceed GPU
limits.
"""
function gpu_polyhedral_spec(
        support_system::EvaluatorKernels,
        start_p::Vector{ComplexF64},
        target_p::Vector{ComplexF64},
        poly_w::Matrix{Float64},
        poly_w_max::Vector{Float64},
        poly_tau0::Vector{Float64},
        poly_cell_idx::Vector{Int32},
        starts::Vector{Vector{ComplexF64}},
        selected_idxs::Vector{Int},
        tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )::GPUHomotopySpec
    m, n = size(support_system)
    np = length(start_p)
    (m == n && 1 <= n <= MAX_GPU_VARS && np > 0 && length(target_p) == np) ||
        return unsupported_gpu_spec()
    length(poly_w) <= MAX_GPU_POLYHEDRAL_WEIGHTS || return unsupported_gpu_spec()
    seqs = instruction_sequences(support_system)
    jac_slp = build_gpu_slp(seqs.jacobian, n, np)
    eval_slp = build_gpu_slp(seqs.evaluate, n, np)
    return GPUHomotopySpec(
        GPUHomotopyKind.POLYHEDRAL,
        jac_slp, eval_slp, empty_gpu_slp(),
        Int32[], Float64[], one(ComplexF64),
        start_p, target_p, EMPTY_CF64_MAT,
        length(starts), 1,
        empty_gpu_linear_rows(), empty_gpu_linear_rows(),
        EMPTY_CF64_MAT, Int32[],
        poly_w, poly_w_max, poly_tau0, poly_cell_idx,
        EMPTY_GPU_SUBSPACE,
        starts, selected_idxs, AffineChart(),
        tracker_options, endgame_options,
        n, n,
    )
end

"""
    gpu_monodromy_spec(sys_eval, base, chart, tracker_options, endgame_options) -> GPUHomotopySpec

Build a [`GPUHomotopySpec`](@ref) for a vector-parameter monodromy loop lowered by
`MonodromyHomotopy`. Returns `GPUHomotopyKind.UNSUPPORTED` when the system cannot be
lowered for GPU execution.
"""
function gpu_monodromy_spec(
        sys_eval::SystemEvaluator,
        base::Vector{ComplexF64},
        chart::AffineChart,
        tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )::GPUHomotopySpec
    sys_l = lower_system_evaluator(sys_eval)
    sys_l.ok || return unsupported_gpu_spec()
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
    h_rows = chart_linear_rows(chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return unsupported_gpu_spec()
    return GPUHomotopySpec(
        GPUHomotopyKind.MONODROMY_LOOP,
        sys_l.jac, sys_l.eval, empty_gpu_slp(),
        Int32[], Float64[], one(ComplexF64),
        copy(base), ComplexF64[], EMPTY_CF64_MAT,
        0, 1,
        sys_l.rows, h_rows,
        EMPTY_CF64_MAT, Int32[],
        EMPTY_F64_MAT, Float64[], Float64[], Int32[],
        EMPTY_GPU_SUBSPACE,
        Vector{ComplexF64}[], Int[], chart,
        tracker_options, endgame_options,
        n, sys_l.m_full,
    )
end

"""
    lower_tracking_plan(plan::TrackingPlan, selected_idxs::Vector{Int}) -> GPUHomotopySpec

Lower a [`TrackingPlan`](@ref) (optionally restricted to `selected_idxs`) into a
[`GPUHomotopySpec`](@ref). Companion solver packages extend this for their own route types.
"""
lower_tracking_plan(::TrackingPlan, ::Vector{Int})::GPUHomotopySpec = unsupported_gpu_spec()

function lower_tracking_plan(
        plan::TrackingPlan{TotalDegreeRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    )::GPUHomotopySpec
    r = plan.route
    target = lower_system_evaluator(system_evaluator(r.target), r.chart)
    target.ok || return unsupported_gpu_spec()
    n = target.n
    (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
    has_rand = !isempty(r.perm)
    m_final = has_rand ? n : target.m_full
    m_final == n || return unsupported_gpu_spec()
    rand_A = has_rand ? Matrix{ComplexF64}(r.A) : EMPTY_CF64_MAT
    rand_perm = has_rand ? Int32.(r.perm) : Int32[]

    return @match r.start begin
        SystemBackend.TotalDegreeStart(td) => begin
            length(td.degrees) == n || return unsupported_gpu_spec()
            starts_vec = start_points(plan.starts)
            GPUHomotopySpec(
                GPUHomotopyKind.TOTAL_DEGREE,
                target.jac, target.eval, empty_gpu_slp(),
                Int32.(td.degrees), Vector{Float64}(td.scales), r.γ,
                ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
                length(starts_vec), 1,
                target.rows, empty_gpu_linear_rows(),
                rand_A, rand_perm,
                EMPTY_F64_MAT, Float64[], Float64[], Int32[],
                EMPTY_GPU_SUBSPACE,
                starts_vec, selected_idxs, AffineChart(),
                plan.tracker_options, plan.endgame_options,
                n, target.m_full,
            )
        end
        SystemBackend.Kernels(ev) => begin
            ms, ns = size(ev)
            (ms == n && ns == n && nparameters(ev) == 0) || return unsupported_gpu_spec()
            seqs = instruction_sequences(EvaluatorKernels(ev))
            start_jac = build_gpu_slp(seqs.jacobian, n, 0)
            starts_vec = start_points(plan.starts)
            GPUHomotopySpec(
                GPUHomotopyKind.START_TARGET,
                target.jac, target.eval, start_jac,
                Int32[], Float64[], r.γ,
                ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
                length(starts_vec), 1,
                target.rows, empty_gpu_linear_rows(),
                rand_A, rand_perm,
                EMPTY_F64_MAT, Float64[], Float64[], Int32[],
                EMPTY_GPU_SUBSPACE,
                starts_vec, selected_idxs, AffineChart(),
                plan.tracker_options, plan.endgame_options,
                n, target.m_full,
            )
        end
        _ => unsupported_gpu_spec()
    end
end

function lower_tracking_plan(
        plan::TrackingPlan{<:StartTargetRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    )::GPUHomotopySpec
    r = plan.route
    start_l = lower_cloneable_system(r.start)
    target_l = lower_cloneable_system(r.target)
    (start_l.ok && target_l.ok) || return unsupported_gpu_spec()
    (length(start_l.rows.rhs) == 0 && length(target_l.rows.rhs) == 0) ||
        return unsupported_gpu_spec()
    n = target_l.n
    (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
    h_rows = chart_linear_rows(r.chart)
    (
        Int(start_l.jac.m) == Int(target_l.jac.m) &&
            Int(target_l.jac.m) + length(h_rows.rhs) == n
    ) ||
        return unsupported_gpu_spec()
    return GPUHomotopySpec(
        GPUHomotopyKind.START_TARGET,
        target_l.jac, target_l.eval, start_l.jac,
        Int32[], Float64[], r.γ,
        ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
        length(plan.starts), 1,
        empty_gpu_linear_rows(), h_rows,
        EMPTY_CF64_MAT, Int32[],
        EMPTY_F64_MAT, Float64[], Float64[], Int32[],
        EMPTY_GPU_SUBSPACE,
        plan.starts, selected_idxs, AffineChart(),
        plan.tracker_options, plan.endgame_options,
        n, Int(target_l.jac.m),
    )
end

function lower_tracking_plan(
        plan::TrackingPlan{<:ParameterRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    )::GPUHomotopySpec
    r = plan.route
    sys_l = lower_system_evaluator(system_evaluator(r.system))
    sys_l.ok || return unsupported_gpu_spec()
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
    h_rows = chart_linear_rows(r.chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return unsupported_gpu_spec()
    return GPUHomotopySpec(
        GPUHomotopyKind.PARAMETER,
        sys_l.jac, sys_l.eval, empty_gpu_slp(),
        Int32[], Float64[], one(ComplexF64),
        copy(r.start_parameters), copy(r.target_parameters), EMPTY_CF64_MAT,
        length(plan.starts), 1,
        sys_l.rows, h_rows,
        EMPTY_CF64_MAT, Int32[],
        EMPTY_F64_MAT, Float64[], Float64[], Int32[],
        EMPTY_GPU_SUBSPACE,
        plan.starts, selected_idxs, AffineChart(),
        plan.tracker_options, plan.endgame_options,
        n, sys_l.m_full,
    )
end

function lower_tracking_plan(
        plan::TrackingPlan{SubspaceRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    )::GPUHomotopySpec
    r = plan.route
    ev = system_evaluator(r.system)
    if r.coords == SubspaceCoords.EXTRINSIC
        sys_l = lower_system_evaluator(ev)
        sys_l.ok || return unsupported_gpu_spec()
        n = sys_l.n
        (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
        h_rows = chart_linear_rows(r.chart)
        k = codim(r.start)
        (k >= 1 && sys_l.m_full + k + length(h_rows.rhs) == n) ||
            return unsupported_gpu_spec()
        H = ExtrinsicSubspaceHomotopy(ev, r.start => r.target; gamma = r.gamma)
        sub = GPUSubspaceData(
            H.path.Q, H.path.Q_cos, H.path.γ1, H.path.Θ,
            Vector{ComplexF64}(H.a0), Vector{ComplexF64}(H.b0),
            Vector{ComplexF64}(H.a_minus_b), false,
        )
        return GPUHomotopySpec(
            GPUHomotopyKind.SUBSPACE_EXTRINSIC,
            sys_l.jac, sys_l.eval, empty_gpu_slp(),
            Int32[], Float64[], r.gamma,
            ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
            length(plan.starts), 1,
            sys_l.rows, h_rows,
            EMPTY_CF64_MAT, Int32[],
            EMPTY_F64_MAT, Float64[], Float64[], Int32[],
            sub,
            plan.starts, selected_idxs, r.chart,
            plan.tracker_options, plan.endgame_options,
            n, sys_l.m_full,
        )
    else
        charted = isempty(r.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, r.chart))
        sys_l = lower_system_evaluator(charted)
        sys_l.ok || return unsupported_gpu_spec()
        n_amb = sys_l.n
        d = dim(r.start)
        (1 <= d <= MAX_GPU_VARS && 1 <= n_amb <= MAX_GPU_VARS) ||
            return unsupported_gpu_spec()
        sys_l.m_full == d || return unsupported_gpu_spec()
        H = IntrinsicSubspaceHomotopy(charted, r.start => r.target; gamma = r.gamma)
        sub = GPUSubspaceData(
            H.path.Q, H.path.Q_cos, H.path.γ1, H.path.Θ,
            copy(intrinsic(H.start).b), copy(intrinsic(H.target).b),
            Vector{ComplexF64}(H.a_minus_b), true,
        )
        return GPUHomotopySpec(
            GPUHomotopyKind.SUBSPACE_INTRINSIC,
            sys_l.jac, sys_l.eval, empty_gpu_slp(),
            Int32[], Float64[], r.gamma,
            ComplexF64[], ComplexF64[], EMPTY_CF64_MAT,
            length(plan.starts), 1,
            sys_l.rows, empty_gpu_linear_rows(),
            EMPTY_CF64_MAT, Int32[],
            EMPTY_F64_MAT, Float64[], Float64[], Int32[],
            sub,
            plan.starts, selected_idxs, r.chart,
            plan.tracker_options, plan.endgame_options,
            d, sys_l.m_full,
        )
    end
end

"""
    gpu_homotopy_spec(work::PathWork) -> GPUHomotopySpec

Lower `work` into a flat [`GPUHomotopySpec`](@ref) for [`GPUExecutor`](@ref). Returns
a spec with `kind == GPUHomotopyKind.UNSUPPORTED` when `work` has no GPU lowering.
"""
gpu_homotopy_spec(::PathWork)::GPUHomotopySpec = unsupported_gpu_spec()

gpu_homotopy_spec(plan::TrackingPlan)::GPUHomotopySpec =
    lower_tracking_plan(plan, Int[])

gpu_homotopy_spec(w::SelectedPaths)::GPUHomotopySpec =
    lower_tracking_plan(w.plan, w.idxs)

function gpu_homotopy_spec(
        w::SweepWork{<:TrackingPlan{ParameterRetargetRoute, Vector{ComplexF64}}, Vector{ComplexF64}},
    )::GPUHomotopySpec
    plan = w.plan
    r = plan.route
    sys_l = lower_system_evaluator(system_evaluator(r.system))
    sys_l.ok || return unsupported_gpu_spec()
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return unsupported_gpu_spec()
    h_rows = chart_linear_rows(r.chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return unsupported_gpu_spec()
    np = length(r.start_parameters)
    ntargets = length(w.qs)
    target_ps = Matrix{ComplexF64}(undef, np, ntargets)
    @inbounds for j in 1:ntargets
        q = w.qs[j]
        length(q) == np || return unsupported_gpu_spec()
        for i in 1:np
            target_ps[i, j] = q[i]
        end
    end
    return GPUHomotopySpec(
        GPUHomotopyKind.PARAMETER_SWEEP,
        sys_l.jac, sys_l.eval, empty_gpu_slp(),
        Int32[], Float64[], one(ComplexF64),
        copy(r.start_parameters), ComplexF64[], target_ps,
        w.npaths, w.first_target,
        sys_l.rows, h_rows,
        EMPTY_CF64_MAT, Int32[],
        EMPTY_F64_MAT, Float64[], Float64[], Int32[],
        EMPTY_GPU_SUBSPACE,
        plan.starts, Int[], AffineChart(),
        plan.tracker_options, plan.endgame_options,
        n, sys_l.m_full,
    )
end

"""
    gpu_start_point(start) -> Vector{ComplexF64}

Extract the coordinate vector from a start-solution entry of a [`TrackingPlan`](@ref).
"""
@inline gpu_start_point(x::Vector{ComplexF64})::Vector{ComplexF64} = x

@inline work_start_solution(plan::TrackingPlan, i::Int)::Vector{ComplexF64} =
    gpu_start_point(plan.starts[i])
@inline work_start_solution(w::SelectedPaths, k::Int)::Vector{ComplexF64} =
    gpu_start_point(w.plan.starts[w.idxs[k]])
@inline work_start_solution(w::SweepWork, f::Int)::Vector{ComplexF64} =
    gpu_start_point(w.plan.starts[fldmod1(f, w.npaths)[2]])

@inline work_path_number(::TrackingPlan, i::Int)::Int = i
@inline work_path_number(w::SelectedPaths, k::Int)::Int = w.idxs[k]
@inline work_path_number(w::SweepWork, f::Int)::Int = fldmod1(f, w.npaths)[2]

@inline work_projective_groups(plan::TrackingPlan)::Vector{Vector{Int}} =
    plan.projective_groups
@inline work_projective_groups(w::SelectedPaths)::Vector{Vector{Int}} =
    w.plan.projective_groups
@inline work_projective_groups(w::SweepWork)::Vector{Vector{Int}} = w.plan.projective_groups

"""
    extract_endgame_tracker(worker) -> EndgameTracker

Extract the [`EndgameTracker`](@ref) held by a worker state for CPU handoff from
[`GPUExecutor`](@ref).
"""
@inline extract_endgame_tracker(eg::EndgameTracker)::EndgameTracker = eg
@inline extract_endgame_tracker(ws::AmbientWorkerState)::EndgameTracker = ws.tracker
@inline extract_endgame_tracker(ws::SubspaceTracker)::EndgameTracker = ws.tracker
@inline extract_endgame_tracker(st::SweepState)::EndgameTracker =
    extract_endgame_tracker(st.worker)

@inline finalize_gpu_handoff_result(::Any, pr::PathResult)::PathResult = pr
@inline finalize_gpu_handoff_result(ws::SubspaceTracker, pr::PathResult)::PathResult =
    ws.coords == SubspaceCoords.INTRINSIC ? to_ambient(pr, ws.intrinsic) : pr

function subspace_endpoint_to_ambient(
        sub::GPUSubspaceData, u::Vector{ComplexF64}, t::Float64,
    )::Vector{ComplexF64}
    sub.intrinsic || return u
    n_amb, d = size(sub.Q_cos)
    x = Vector{ComplexF64}(undef, n_amb)
    if t == 0.0
        @inbounds for i in 1:n_amb
            acc = sub.b0[i]
            for j in 1:d
                acc += sub.Q_cos[i, j] * u[j]
            end
            x[i] = acc
        end
    else
        @inbounds for i in 1:n_amb
            x[i] = sub.b0[i] + t * sub.a_minus_b[i]
        end
        @inbounds for j in 1:d
            s, c = sincos(t * sub.Θ[j])
            uj = u[j]
            for i in 1:n_amb
                x[i] += (sub.Q_cos[i, j] * c + sub.Q[i, j] * s) * uj
            end
        end
    end
    return x
end

function prepare_worker_for_item!(worker, ::TrackingPlan, ::Int)::Nothing
    return nothing
end

function prepare_worker_for_item!(worker, ::SelectedPaths, ::Int)::Nothing
    return nothing
end

function prepare_worker_for_item!(state::SweepState, w::SweepWork, f::Int)::Nothing
    k = fld1(f, w.npaths)
    if state.targeted != k
        retarget!(state.worker, w.qs[k - w.first_target + 1])
        state.targeted = k
    end
    return nothing
end

function gpu_converged_path_result(
        x::Vector{ComplexF64},
        x₀::Vector{ComplexF64},
        ω::Float64,
        μ::Float64,
        res::Float64,
        cond_est::Float64,
        acc::Int,
        rej::Int,
        path_num::Int,
        proj::Vector{Vector{Int}},
    )::PathResult
    pr = PathResult(
        PathCode.SUCCESS,
        x,
        0.0,
        μ,
        ω,
        μ,
        res,
        cond_est,
        1,
        false,
        acc,
        rej,
        0,
        false,
        copy(x),
        0.0,
        path_num,
        copy(x₀),
        Float64[],
        1,
        Vector{Int}[],
    )
    return with_projective_groups(pr, proj)
end

function gpu_at_infinity_path_result(
        x::Vector{ComplexF64},
        x₀::Vector{ComplexF64},
        t::Float64,
        ω::Float64,
        μ::Float64,
        cond_est::Float64,
        acc::Int,
        rej::Int,
        path_num::Int,
        proj::Vector{Vector{Int}},
    )::PathResult
    pr = PathResult(
        PathCode.AT_INFINITY,
        x,
        t,
        μ,
        ω,
        μ,
        NaN,
        cond_est,
        0,
        false,
        acc,
        rej,
        1,
        false,
        copy(x),
        t,
        path_num,
        copy(x₀),
        Float64[],
        1,
        Vector{Int}[],
    )
    return with_projective_groups(pr, proj)
end

function gpu_singular_path_result(
        x::Vector{ComplexF64},
        x₀::Vector{ComplexF64},
        ω::Float64,
        μ::Float64,
        res::Float64,
        cond_est::Float64,
        winding::Int,
        acc::Int,
        rej::Int,
        path_num::Int,
        proj::Vector{Vector{Int}},
    )::PathResult
    pr = PathResult(
        PathCode.SUCCESS,
        x,
        0.0,
        μ,
        ω,
        μ,
        res,
        cond_est,
        winding,
        true,
        acc,
        rej,
        1,
        false,
        copy(x),
        0.0,
        path_num,
        copy(x₀),
        Float64[],
        1,
        Vector{Int}[],
    )
    return with_projective_groups(pr, proj)
end

function finish_one_gpu_path(
        worker, work::PathWork{PathResult}, item::Int,
        x::Vector{ComplexF64}, t::Float64, ω::Float64, μ::Float64,
        res::Float64, cond_est::Float64, acc::Int, rej::Int,
        status::GPUPathStatus.T, winding::Int = 1,
        subspace::GPUSubspaceData = EMPTY_GPU_SUBSPACE,
    )::PathResult
    x₀ = work_start_solution(work, item)
    pnum = work_path_number(work, item)
    proj = work_projective_groups(work)

    if status == GPUPathStatus.CONVERGED && all(isfinite, x)
        xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
        return gpu_converged_path_result(xa, x₀, ω, μ, res, cond_est, acc, rej, pnum, proj)
    elseif status == GPUPathStatus.AT_INFINITY
        xa = subspace_endpoint_to_ambient(subspace, x, t)
        return gpu_at_infinity_path_result(xa, x₀, t, ω, μ, cond_est, acc, rej, pnum, proj)
    elseif status == GPUPathStatus.SINGULAR_CONVERGED && all(isfinite, x)
        xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
        return gpu_singular_path_result(
            xa, x₀, ω, μ, res, cond_est, max(winding, 2), acc, rej, pnum, proj,
        )
    end

    prepare_worker_for_item!(worker, work, item)
    eg = extract_endgame_tracker(worker)

    if status == GPUPathStatus.NEEDS_POLISH && all(isfinite, x)
        tr = eg.tracker
        ts = tr.state
        reset_state!(eg.state)
        eg.state.target = complex(0.0)
        init!(eg.val)
        reinit!(ts.segment, complex(0.0), complex(0.0))
        copyto!(ts.x, x)
        init!(ts.norm, ts.x)
        init!(ts.jacobian)
        ts.code = TrackerCode.SUCCESS
        ts.accuracy = isfinite(μ) ? max(μ, eps()) : 1.0e-4
        ts.ω = isfinite(ω) && ω > 0.0 ? ω : 1.0
        ts.μ = ts.accuracy
        ts.accepted_steps = acc
        ts.rejected_steps = rej
        ts.ext_accepted_steps = 0
        ts.ext_rejected_steps = 0
        ts.used_extended_prec = false
        ts.extended_prec = false
        ts.keep_extended_prec = false
        eg.state.endpoint_linearized = false
        if ts.accuracy > 1.0e-13
            ts.accuracy = refine!(tr, ts.x, complex(0.0), ts.accuracy, 1.0e-14, 5)
            ts.μ = max(ts.accuracy, eps())
        end
        tracking_stopped!(eg)
        if eg.state.code == EndgameCode.SUCCESS &&
                eg.state.accuracy <= max(1.0e-10, eg.options.singular_accuracy)
            pr = PathResult(eg; path_number = pnum, start_solution = copy(x₀))
            return with_projective_groups(finalize_gpu_handoff_result(worker, pr), proj)
        end
        return work(worker, item)
    end

    if status == GPUPathStatus.HANDOFF && t > 0.0 && all(isfinite, x)
        code = track!(eg, x, complex(t) => complex(0.0), TrackSeed())
        if code == EndgameCode.SUCCESS || code == EndgameCode.AT_INFINITY ||
                code == EndgameCode.AT_ZERO
            pr = PathResult(eg; path_number = pnum, start_solution = copy(x₀))
            pr = update_path_result(
                pr;
                accepted_steps = accepted_steps(pr) + acc,
                rejected_steps = rejected_steps(pr) + rej,
            )
            return with_projective_groups(finalize_gpu_handoff_result(worker, pr), proj)
        end
    end

    return work(worker, item)
end

struct GPUFinishWork{W <: PathWork{PathResult}} <: PathWork{PathResult}
    work::W
    first_item::Int
    xs::Matrix{ComplexF64}
    ts::Vector{Float64}
    ωs::Vector{Float64}
    μs::Vector{Float64}
    residuals::Vector{Float64}
    conds::Vector{Float64}
    accs::Vector{Int32}
    rejs::Vector{Int32}
    statuses::Vector{Int32}
    windings::Vector{Int32}
    subspace::GPUSubspaceData
end

path_worker(fw::GPUFinishWork) = path_worker(fw.work)
builds_independent_workers(fw::GPUFinishWork)::Bool = builds_independent_workers(fw.work)

function (fw::GPUFinishWork)(worker, item::Int)::PathResult
    k = item - fw.first_item + 1
    n = size(fw.xs, 2)
    x = Vector{ComplexF64}(undef, n)
    @inbounds for i in 1:n
        x[i] = fw.xs[k, i]
    end
    st = GPUPathStatus.T(fw.statuses[k])
    w = isempty(fw.windings) ? 1 : Int(fw.windings[k])
    return finish_one_gpu_path(
        worker, fw.work, item, x,
        fw.ts[k], fw.ωs[k], fw.μs[k], fw.residuals[k], fw.conds[k],
        Int(fw.accs[k]), Int(fw.rejs[k]), st, w, fw.subspace,
    )
end

function all_gpu_finished(xs::Matrix{ComplexF64}, statuses::Vector{Int32})::Bool
    N, n = size(xs)
    st_conv = Int32(GPUPathStatus.CONVERGED)
    st_inf = Int32(GPUPathStatus.AT_INFINITY)
    st_sing = Int32(GPUPathStatus.SINGULAR_CONVERGED)
    @inbounds for k in 1:N
        st = statuses[k]
        if st == st_inf
            continue
        elseif st == st_conv || st == st_sing
            for i in 1:n
                isfinite(xs[k, i]) || return false
            end
        else
            return false
        end
    end
    return true
end

function finish_gpu_batch_fast!(
        work::PathWork{PathResult},
        items::UnitRange{Int},
        xs::Matrix{ComplexF64},
        ts::Vector{Float64},
        ωs::Vector{Float64},
        μs::Vector{Float64},
        residuals::Vector{Float64},
        conds::Vector{Float64},
        accs::Vector{Int32},
        rejs::Vector{Int32},
        statuses::Vector{Int32},
        windings::Vector{Int32},
        subspace::GPUSubspaceData,
        report::P,
        stop::S,
    )::Vector{PathResult} where {P, S}
    N = length(items)
    n = size(xs, 2)
    proj = work_projective_groups(work)
    out = Vector{PathResult}(undef, N)
    first_item = first(items)
    count_done = 0
    st_inf = Int32(GPUPathStatus.AT_INFINITY)
    st_sing = Int32(GPUPathStatus.SINGULAR_CONVERGED)
    has_w = !isempty(windings)
    @inbounds for k in 1:N
        item = first_item + k - 1
        x = Vector{ComplexF64}(undef, n)
        for i in 1:n
            x[i] = xs[k, i]
        end
        x₀ = work_start_solution(work, item)
        pnum = work_path_number(work, item)
        st = statuses[k]
        pr = if st == st_inf
            xa = subspace_endpoint_to_ambient(subspace, x, ts[k])
            gpu_at_infinity_path_result(
                xa, x₀, ts[k], ωs[k], μs[k], conds[k], Int(accs[k]), Int(rejs[k]), pnum, proj,
            )
        elseif st == st_sing
            w = has_w ? max(Int(windings[k]), 2) : 2
            xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
            gpu_singular_path_result(
                xa, x₀, ωs[k], μs[k], residuals[k], conds[k], w,
                Int(accs[k]), Int(rejs[k]), pnum, proj,
            )
        else
            xa = subspace_endpoint_to_ambient(subspace, x, 0.0)
            gpu_converged_path_result(
                xa, x₀, ωs[k], μs[k], residuals[k], conds[k],
                Int(accs[k]), Int(rejs[k]), pnum, proj,
            )
        end
        count_done = k
        out[k] = pr
        report(item, pr)
        stops_after(stop, pr) && break
    end
    count_done < N && resize!(out, count_done)
    return out
end

const EMPTY_INT32_VEC = Int32[]

"""
    finish_gpu_batch!(fallback, pool, work, items, xs, ts, ωs, μs, residuals, conds,
                      accs, rejs, statuses, report, stop[, windings]) -> Vector{PathResult}

Convert a batch of device path outcomes back into ordered [`PathResult`](@ref)s using
`fallback` and `pool`, preserving position-ordered `report` and `stop` semantics.
When every path in the batch completed on device, avoids constructing CPU trackers.
"""
function finish_gpu_batch!(
        fallback::AbstractExecutor,
        pool::WorkerPool,
        work::W,
        items::UnitRange{Int},
        xs::Matrix{ComplexF64},
        ts::Vector{Float64},
        ωs::Vector{Float64},
        μs::Vector{Float64},
        residuals::Vector{Float64},
        conds::Vector{Float64},
        accs::Vector{Int32},
        rejs::Vector{Int32},
        statuses::Vector{Int32},
        report::P,
        stop::S,
        windings::Vector{Int32} = EMPTY_INT32_VEC,
        subspace::GPUSubspaceData = EMPTY_GPU_SUBSPACE,
    )::Vector{PathResult} where {W <: PathWork{PathResult}, P, S}
    if all_gpu_finished(xs, statuses)
        return finish_gpu_batch_fast!(
            work, items, xs, ts, ωs, μs, residuals, conds, accs, rejs,
            statuses, windings, subspace, report, stop,
        )
    end
    fw = GPUFinishWork(
        work, first(items), xs, ts, ωs, μs, residuals, conds, accs, rejs,
        statuses, windings, subspace,
    )
    return map_paths(local_ntasks(fallback), pool, fw, items, report, stop)
end

"""
    gpu_monodromy_wave_target(trackers) -> Int

Target wave size (in paths) for speculative multi-loop monodromy generation on `trackers`.
Returns `0` for CPU trackers, which queue one loop per generation.
"""
gpu_monodromy_wave_target(::Any)::Int = 0

"""
    pack_monodromy_wave(jobs, rng::UnitRange{Int}, spec::GPUHomotopySpec)

Pack a contiguous wave `jobs[rng]` of vector-parameter monodromy loop jobs into flat
host matrices `(starts_x, p0s, p1s, p2s)` of shape `(N, n)` and `(N, np)` (coalesced
across lanes), normalized onto `spec.chart` when non-empty. Implemented by
`MonodromyHomotopy`.
"""
function pack_monodromy_wave end

"""
    finish_gpu_monodromy_wave!(fallback, pool, work, spec, jobs, rng, admit,
                               xs, ωs, μs, residuals, conds, accs, rejs, statuses,
                               dup_of) -> Bool

Convert a wave of device monodromy loop outcomes into monodromy results, re-tracking any
non-converged jobs on `fallback`, and feed all jobs in `rng` to `admit` in exact job order.
Entries of `dup_of` with `owner > 0` indicate intra-wave duplicates already verified on
device. Returns `true` when `admit` requests termination. Implemented by
`MonodromyHomotopy`.
"""
function finish_gpu_monodromy_wave! end

map_paths(::GPUExecutor, ::WorkerPool, ::PathWork, ::UnitRange{Int}, report, stop) =
    gpu_ext_missing()
with_queue_workers(::F, ::GPUExecutor, ::PathWork, ::Type) where {F} = gpu_ext_missing()
