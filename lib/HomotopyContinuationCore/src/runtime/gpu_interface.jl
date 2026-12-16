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

function make_gpu_spec(
        kind::GPUHomotopyKind.T;
        target_jac::GPUSLPData = empty_gpu_slp(),
        target_eval::GPUSLPData = empty_gpu_slp(),
        start_jac::GPUSLPData = empty_gpu_slp(),
        td_degrees::Vector{Int32} = Int32[],
        td_scales::Vector{Float64} = Float64[],
        γ::ComplexF64 = one(ComplexF64),
        start_p::Vector{ComplexF64} = ComplexF64[],
        target_p::Vector{ComplexF64} = ComplexF64[],
        target_ps::Matrix{ComplexF64} = EMPTY_CF64_MAT,
        n_starts::Int = 0,
        first_target::Int = 1,
        target_rows::GPULinearRows = empty_gpu_linear_rows(),
        homotopy_rows::GPULinearRows = empty_gpu_linear_rows(),
        rand_A::Matrix{ComplexF64} = EMPTY_CF64_MAT,
        rand_perm::Vector{Int32} = Int32[],
        poly_w::Matrix{Float64} = EMPTY_F64_MAT,
        poly_w_max::Vector{Float64} = Float64[],
        poly_tau0::Vector{Float64} = Float64[],
        poly_cell_idx::Vector{Int32} = Int32[],
        subspace::GPUSubspaceData = EMPTY_GPU_SUBSPACE,
        starts::Vector{Vector{ComplexF64}} = Vector{ComplexF64}[],
        selected_idxs::Vector{Int} = Int[],
        chart::AffineChart = AffineChart(),
        tracker_options::TrackerOptions = TrackerOptions(),
        endgame_options::EndgameOptions = EndgameOptions(),
        n::Int = 0,
        m_target_full::Int = 0,
    )::GPUHomotopySpec
    return GPUHomotopySpec(
        kind, target_jac, target_eval, start_jac,
        td_degrees, td_scales, γ,
        start_p, target_p, target_ps,
        n_starts, first_target,
        target_rows, homotopy_rows,
        rand_A, rand_perm,
        poly_w, poly_w_max, poly_tau0, poly_cell_idx,
        subspace, starts, selected_idxs, chart,
        tracker_options, endgame_options,
        n, m_target_full,
    )
end

unsupported_gpu_spec()::GPUHomotopySpec = make_gpu_spec(GPUHomotopyKind.UNSUPPORTED)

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

lower_cloneable_system(F::CloneableSystem)::LoweredSystem =
    lower_system_evaluator(system_evaluator(F))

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
    return make_gpu_spec(
        GPUHomotopyKind.POLYHEDRAL;
        target_jac = build_gpu_slp(seqs.jacobian, n, np),
        target_eval = build_gpu_slp(seqs.evaluate, n, np),
        start_p, target_p, n_starts = length(starts),
        poly_w, poly_w_max, poly_tau0, poly_cell_idx,
        starts, selected_idxs, tracker_options, endgame_options,
        n, m_target_full = n,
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
    return make_gpu_spec(
        GPUHomotopyKind.MONODROMY_LOOP;
        target_jac = sys_l.jac, target_eval = sys_l.eval,
        start_p = copy(base),
        target_rows = sys_l.rows, homotopy_rows = h_rows,
        chart, tracker_options, endgame_options,
        n, m_target_full = sys_l.m_full,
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
            make_gpu_spec(
                GPUHomotopyKind.TOTAL_DEGREE;
                target_jac = target.jac, target_eval = target.eval,
                td_degrees = Int32.(td.degrees), td_scales = Vector{Float64}(td.scales),
                γ = r.γ, n_starts = length(starts_vec),
                target_rows = target.rows, rand_A, rand_perm,
                starts = starts_vec, selected_idxs,
                tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
                n, m_target_full = target.m_full,
            )
        end
        SystemBackend.Kernels(ev) => begin
            ms, ns = size(ev)
            (ms == n && ns == n && nparameters(ev) == 0) || return unsupported_gpu_spec()
            seqs = instruction_sequences(EvaluatorKernels(ev))
            starts_vec = start_points(plan.starts)
            make_gpu_spec(
                GPUHomotopyKind.START_TARGET;
                target_jac = target.jac, target_eval = target.eval,
                start_jac = build_gpu_slp(seqs.jacobian, n, 0),
                γ = r.γ, n_starts = length(starts_vec),
                target_rows = target.rows, rand_A, rand_perm,
                starts = starts_vec, selected_idxs,
                tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
                n, m_target_full = target.m_full,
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
    return make_gpu_spec(
        GPUHomotopyKind.START_TARGET;
        target_jac = target_l.jac, target_eval = target_l.eval, start_jac = start_l.jac,
        γ = r.γ, n_starts = length(plan.starts), homotopy_rows = h_rows,
        starts = plan.starts, selected_idxs,
        tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
        n, m_target_full = Int(target_l.jac.m),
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
    return make_gpu_spec(
        GPUHomotopyKind.PARAMETER;
        target_jac = sys_l.jac, target_eval = sys_l.eval,
        start_p = copy(r.start_parameters), target_p = copy(r.target_parameters),
        n_starts = length(plan.starts),
        target_rows = sys_l.rows, homotopy_rows = h_rows,
        starts = plan.starts, selected_idxs,
        tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
        n, m_target_full = sys_l.m_full,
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
        return make_gpu_spec(
            GPUHomotopyKind.SUBSPACE_EXTRINSIC;
            target_jac = sys_l.jac, target_eval = sys_l.eval,
            γ = r.gamma, n_starts = length(plan.starts),
            target_rows = sys_l.rows, homotopy_rows = h_rows,
            subspace = sub, starts = plan.starts, selected_idxs, chart = r.chart,
            tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
            n, m_target_full = sys_l.m_full,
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
        return make_gpu_spec(
            GPUHomotopyKind.SUBSPACE_INTRINSIC;
            target_jac = sys_l.jac, target_eval = sys_l.eval,
            γ = r.gamma, n_starts = length(plan.starts),
            target_rows = sys_l.rows,
            subspace = sub, starts = plan.starts, selected_idxs, chart = r.chart,
            tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
            n = d, m_target_full = sys_l.m_full,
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
    return make_gpu_spec(
        GPUHomotopyKind.PARAMETER_SWEEP;
        target_jac = sys_l.jac, target_eval = sys_l.eval,
        start_p = copy(r.start_parameters), target_ps,
        n_starts = w.npaths, first_target = w.first_target,
        target_rows = sys_l.rows, homotopy_rows = h_rows,
        starts = plan.starts,
        tracker_options = plan.tracker_options, endgame_options = plan.endgame_options,
        n, m_target_full = sys_l.m_full,
    )
end
