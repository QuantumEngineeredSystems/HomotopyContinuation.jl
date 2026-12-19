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

Grassmannian geodesic data for [`GPUExtrinsicSubspaceSpec`](@ref) and
[`GPUIntrinsicSubspaceSpec`](@ref). Empty when `isempty(Θ)`.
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

const EMPTY_GPU_SUBSPACE = GPUSubspaceData(
    Matrix{ComplexF64}(undef, 0, 0), Matrix{ComplexF64}(undef, 0, 0),
    Matrix{ComplexF64}(undef, 0, 0), Float64[], ComplexF64[], ComplexF64[], ComplexF64[],
    false,
)

"""
    GPUHomotopySpec

Supertype of the lowered, device-ready descriptions of a [`PathWork`](@ref) unit for
[`GPUExecutor`](@ref). Each concrete subtype is one homotopy route, and the
KernelAbstractions extension builds its device homotopy by dispatch on that subtype.
[`GPUUnsupportedSpec`](@ref) marks work without a GPU lowering; every other subtype has a
field `tracking::`[`GPUTrackingData`](@ref).
"""
abstract type GPUHomotopySpec end

"""
    GPUUnsupportedSpec()

Lowering of work that [`GPUExecutor`](@ref) cannot track on the device; the executor
delegates it to [`fallback_executor`](@ref).
"""
struct GPUUnsupportedSpec <: GPUHomotopySpec end

"""
    GPUTrackingData

Data shared by every supported [`GPUHomotopySpec`](@ref): the lowered target system
(`target_jac`, `target_eval`, its affine rows `target_rows` and its total row count
`m_target_full`), the number `n` of tracked unknowns, and the `tracker_options` and
`endgame_options` of the path tracker.
"""
struct GPUTrackingData
    target_jac::GPUSLPData
    target_eval::GPUSLPData
    target_rows::GPULinearRows
    n::Int
    m_target_full::Int
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end

"""
    GPUTotalDegreeSpec <: GPUHomotopySpec

`H(x, t) = γ t G(x) + (1 - t) F(x)` with the total-degree start system
`G_i(x) = scales[i] (x_i^{degrees[i]} - 1)`, tracked from `starts` (restricted to
`selected_idxs` when non-empty). A non-empty `rand_perm` randomizes an overdetermined
target by `rand_A`.
"""
struct GPUTotalDegreeSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    degrees::Vector{Int32}
    scales::Vector{Float64}
    γ::ComplexF64
    rand_A::Matrix{ComplexF64}
    rand_perm::Vector{Int32}
end

"""
    GPUStartTargetSpec <: GPUHomotopySpec

`H(x, t) = γ t G(x) + (1 - t) F(x)` with the start system `G` lowered to `start_jac`, the
affine rows `homotopy_rows` appended to both, tracked from `starts` (restricted to
`selected_idxs` when non-empty). A non-empty `rand_perm` randomizes an overdetermined
target by `rand_A`.
"""
struct GPUStartTargetSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    start_jac::GPUSLPData
    γ::ComplexF64
    homotopy_rows::GPULinearRows
    rand_A::Matrix{ComplexF64}
    rand_perm::Vector{Int32}
end

"""
    GPUParameterSpec <: GPUHomotopySpec

`H(x, t) = F(x; t start_p + (1 - t) target_p)` with the affine rows `homotopy_rows`,
tracked from `starts` (restricted to `selected_idxs` when non-empty).
"""
struct GPUParameterSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    start_p::Vector{ComplexF64}
    target_p::Vector{ComplexF64}
    homotopy_rows::GPULinearRows
end

"""
    GPUParameterSweepSpec <: GPUHomotopySpec

Parameter homotopy from `start_p` to each column of `target_ps`. Item `k` tracks start
`mod1(k, n_starts)` towards target `cld(k, n_starts) - first_target + 1`.
"""
struct GPUParameterSweepSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    n_starts::Int
    first_target::Int
    start_p::Vector{ComplexF64}
    target_ps::Matrix{ComplexF64}
    homotopy_rows::GPULinearRows
end

"""
    GPUPolyhedralSpec <: GPUHomotopySpec

Two-phase polyhedral homotopy: a log-time toric homotopy per mixed cell with the
normalized lifting weights `w[:, c]`, their maximum `w_max[c]` and start time `tau0[c]`,
followed by the coefficient homotopy from `start_p` to `target_p`. Start `i` lies in cell
`cell_idx[i]`; `starts` is restricted to `selected_idxs` when non-empty.
"""
struct GPUPolyhedralSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    start_p::Vector{ComplexF64}
    target_p::Vector{ComplexF64}
    w::Matrix{Float64}
    w_max::Vector{Float64}
    tau0::Vector{Float64}
    cell_idx::Vector{Int32}
end

"""
    GPUMonodromyLoopSpec <: GPUHomotopySpec

Three-segment vector-parameter monodromy loop `p -> p₁ -> p₂ -> p` with the affine rows
`homotopy_rows` of `chart`. The loop parameters arrive per wave, not with the spec.
"""
struct GPUMonodromyLoopSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    homotopy_rows::GPULinearRows
    chart::AffineChart
end

"""
    GPUExtrinsicSubspaceSpec <: GPUHomotopySpec

Grassmannian geodesic `subspace` moving extrinsic affine slice rows, with the affine rows
`homotopy_rows`, tracked from `starts` (restricted to `selected_idxs` when non-empty).
"""
struct GPUExtrinsicSubspaceSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    homotopy_rows::GPULinearRows
    subspace::GPUSubspaceData
end

"""
    GPUIntrinsicSubspaceSpec <: GPUHomotopySpec

Grassmannian geodesic `subspace` in intrinsic subspace coordinates, tracked from the
ambient `starts` (restricted to `selected_idxs` when non-empty).
"""
struct GPUIntrinsicSubspaceSpec <: GPUHomotopySpec
    tracking::GPUTrackingData
    starts::Vector{Vector{ComplexF64}}
    selected_idxs::Vector{Int}
    subspace::GPUSubspaceData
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

lower_cloneable_system(F::CloneableSystem)::LoweredSystem =
    lower_system_evaluator(system_evaluator(F))

# Guard against huge systems whose per-path n x n Jacobian would thrash device memory.
const MAX_GPU_VARS = 64

# Cap total cell x monomial weight-table entries for polyhedral GPU lowering (~32 MiB).
const MAX_GPU_POLYHEDRAL_WEIGHTS = 4_000_000

function tracking_data(
        sys::LoweredSystem, n::Int, tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    )::GPUTrackingData
    return GPUTrackingData(
        sys.jac, sys.eval, sys.rows, n, sys.m_full, tracker_options, endgame_options,
    )
end

"""
    gpu_polyhedral_spec(f, support_system, start_p, target_p, w, w_max, tau0, cell_idx,
                        starts, selected_idxs, tracker_options, endgame_options)

Call `f` with the [`GPUPolyhedralSpec`](@ref) of a two-phase polyhedral homotopy lowered
by `PolyhedralHomotopy`, or with [`GPUUnsupportedSpec`](@ref) when its dimensions exceed
the GPU limits, and return the result of `f`.
"""
function gpu_polyhedral_spec(
        f::F,
        support_system::EvaluatorKernels,
        start_p::Vector{ComplexF64},
        target_p::Vector{ComplexF64},
        w::Matrix{Float64},
        w_max::Vector{Float64},
        tau0::Vector{Float64},
        cell_idx::Vector{Int32},
        starts::Vector{Vector{ComplexF64}},
        selected_idxs::Vector{Int},
        tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    ) where {F}
    m, n = size(support_system)
    np = length(start_p)
    (m == n && 1 <= n <= MAX_GPU_VARS && np > 0 && length(target_p) == np) ||
        return f(GPUUnsupportedSpec())
    length(w) <= MAX_GPU_POLYHEDRAL_WEIGHTS || return f(GPUUnsupportedSpec())
    seqs = instruction_sequences(support_system)
    tracking = GPUTrackingData(
        build_gpu_slp(seqs.jacobian, n, np), build_gpu_slp(seqs.evaluate, n, np),
        empty_gpu_linear_rows(), n, n, tracker_options, endgame_options,
    )
    return f(
        GPUPolyhedralSpec(
            tracking, starts, selected_idxs, start_p, target_p, w, w_max, tau0, cell_idx,
        ),
    )
end

"""
    gpu_monodromy_spec(f, sys_eval, chart, tracker_options, endgame_options)

Call `f` with the [`GPUMonodromyLoopSpec`](@ref) of a vector-parameter monodromy loop
lowered by `MonodromyHomotopy`, or with [`GPUUnsupportedSpec`](@ref) when the system
cannot be lowered for GPU execution, and return the result of `f`.
"""
function gpu_monodromy_spec(
        f::F,
        sys_eval::SystemEvaluator,
        chart::AffineChart,
        tracker_options::TrackerOptions,
        endgame_options::EndgameOptions,
    ) where {F}
    sys_l = lower_system_evaluator(sys_eval)
    sys_l.ok || return f(GPUUnsupportedSpec())
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
    h_rows = chart_linear_rows(chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return f(GPUUnsupportedSpec())
    tracking = tracking_data(sys_l, n, tracker_options, endgame_options)
    return f(GPUMonodromyLoopSpec(tracking, h_rows, chart))
end

"""
    lower_tracking_plan(f, plan::TrackingPlan, selected_idxs::Vector{Int})

Call `f` with the [`GPUHomotopySpec`](@ref) of `plan` (restricted to `selected_idxs` when
non-empty), or with [`GPUUnsupportedSpec`](@ref) when its route has no GPU lowering, and
return the result of `f`. Companion solver packages extend this for their own route types.
"""
lower_tracking_plan(f::F, ::TrackingPlan, ::Vector{Int}) where {F} = f(GPUUnsupportedSpec())

function lower_tracking_plan(
        f::F,
        plan::TrackingPlan{TotalDegreeRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    ) where {F}
    r = plan.route
    target = lower_system_evaluator(system_evaluator(r.target), r.chart)
    target.ok || return f(GPUUnsupportedSpec())
    n = target.n
    (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
    has_rand = !isempty(r.perm)
    m_final = has_rand ? n : target.m_full
    m_final == n || return f(GPUUnsupportedSpec())
    rand_A = has_rand ? Matrix{ComplexF64}(r.A) : Matrix{ComplexF64}(undef, 0, 0)
    rand_perm = has_rand ? Int32.(r.perm) : Int32[]
    tracking = tracking_data(target, n, plan.tracker_options, plan.endgame_options)

    return @match r.start begin
        SystemBackend.TotalDegreeStart(td) => begin
            length(td.degrees) == n || return f(GPUUnsupportedSpec())
            f(
                GPUTotalDegreeSpec(
                    tracking, start_points(plan.starts), selected_idxs,
                    Int32.(td.degrees), Vector{Float64}(td.scales), r.γ, rand_A, rand_perm,
                ),
            )
        end
        SystemBackend.Kernels(ev) => begin
            ms, ns = size(ev)
            (ms == n && ns == n && nparameters(ev) == 0) || return f(GPUUnsupportedSpec())
            seqs = instruction_sequences(EvaluatorKernels(ev))
            f(
                GPUStartTargetSpec(
                    tracking, start_points(plan.starts), selected_idxs,
                    build_gpu_slp(seqs.jacobian, n, 0), r.γ, empty_gpu_linear_rows(),
                    rand_A, rand_perm,
                ),
            )
        end
        _ => f(GPUUnsupportedSpec())
    end
end

function lower_tracking_plan(
        f::F,
        plan::TrackingPlan{<:StartTargetRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    ) where {F}
    r = plan.route
    start_l = lower_cloneable_system(r.start)
    target_l = lower_cloneable_system(r.target)
    (start_l.ok && target_l.ok) || return f(GPUUnsupportedSpec())
    (length(start_l.rows.rhs) == 0 && length(target_l.rows.rhs) == 0) ||
        return f(GPUUnsupportedSpec())
    n = target_l.n
    (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
    h_rows = chart_linear_rows(r.chart)
    m_target = Int(target_l.jac.m)
    (Int(start_l.jac.m) == m_target && m_target + length(h_rows.rhs) == n) ||
        return f(GPUUnsupportedSpec())
    tracking = GPUTrackingData(
        target_l.jac, target_l.eval, empty_gpu_linear_rows(), n, m_target,
        plan.tracker_options, plan.endgame_options,
    )
    return f(
        GPUStartTargetSpec(
            tracking, plan.starts, selected_idxs, start_l.jac, r.γ, h_rows,
            Matrix{ComplexF64}(undef, 0, 0), Int32[],
        ),
    )
end

function lower_tracking_plan(
        f::F,
        plan::TrackingPlan{<:ParameterRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    ) where {F}
    r = plan.route
    sys_l = lower_system_evaluator(system_evaluator(r.system))
    sys_l.ok || return f(GPUUnsupportedSpec())
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
    h_rows = chart_linear_rows(r.chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return f(GPUUnsupportedSpec())
    tracking = tracking_data(sys_l, n, plan.tracker_options, plan.endgame_options)
    return f(
        GPUParameterSpec(
            tracking, plan.starts, selected_idxs,
            copy(r.start_parameters), copy(r.target_parameters), h_rows,
        ),
    )
end

function lower_tracking_plan(
        f::F,
        plan::TrackingPlan{SubspaceRoute, Vector{ComplexF64}},
        selected_idxs::Vector{Int},
    ) where {F}
    r = plan.route
    ev = system_evaluator(r.system)
    if r.coords == SubspaceCoords.EXTRINSIC
        sys_l = lower_system_evaluator(ev)
        sys_l.ok || return f(GPUUnsupportedSpec())
        n = sys_l.n
        (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
        h_rows = chart_linear_rows(r.chart)
        k = codim(r.start)
        (k >= 1 && sys_l.m_full + k + length(h_rows.rhs) == n) ||
            return f(GPUUnsupportedSpec())
        H = ExtrinsicSubspaceHomotopy(ev, r.start => r.target; gamma = r.gamma)
        sub = GPUSubspaceData(
            H.path.Q, H.path.Q_cos, H.path.γ1, H.path.Θ,
            Vector{ComplexF64}(H.a0), Vector{ComplexF64}(H.b0),
            Vector{ComplexF64}(H.a_minus_b), false,
        )
        tracking = tracking_data(sys_l, n, plan.tracker_options, plan.endgame_options)
        return f(GPUExtrinsicSubspaceSpec(tracking, plan.starts, selected_idxs, h_rows, sub))
    else
        charted = isempty(r.chart) ? ev : SystemEvaluator(AffineChartSystem(ev, r.chart))
        sys_l = lower_system_evaluator(charted)
        sys_l.ok || return f(GPUUnsupportedSpec())
        n_amb = sys_l.n
        d = dim(r.start)
        (1 <= d <= MAX_GPU_VARS && 1 <= n_amb <= MAX_GPU_VARS) ||
            return f(GPUUnsupportedSpec())
        sys_l.m_full == d || return f(GPUUnsupportedSpec())
        H = IntrinsicSubspaceHomotopy(charted, r.start => r.target; gamma = r.gamma)
        sub = GPUSubspaceData(
            H.path.Q, H.path.Q_cos, H.path.γ1, H.path.Θ,
            copy(intrinsic(H.start).b), copy(intrinsic(H.target).b),
            Vector{ComplexF64}(H.a_minus_b), true,
        )
        tracking = tracking_data(sys_l, d, plan.tracker_options, plan.endgame_options)
        return f(GPUIntrinsicSubspaceSpec(tracking, plan.starts, selected_idxs, sub))
    end
end

"""
    gpu_homotopy_spec(f, work::PathWork)

Call `f` with the [`GPUHomotopySpec`](@ref) that lowers `work` for [`GPUExecutor`](@ref),
or with [`GPUUnsupportedSpec`](@ref) when `work` has no GPU lowering, and return the
result of `f`.
"""
gpu_homotopy_spec(f::F, ::PathWork) where {F} = f(GPUUnsupportedSpec())

gpu_homotopy_spec(f::F, plan::TrackingPlan) where {F} = lower_tracking_plan(f, plan, Int[])

gpu_homotopy_spec(f::F, w::SelectedPaths) where {F} = lower_tracking_plan(f, w.plan, w.idxs)

function gpu_homotopy_spec(
        f::F,
        w::SweepWork{<:TrackingPlan{ParameterRetargetRoute, Vector{ComplexF64}}, Vector{ComplexF64}},
    ) where {F}
    plan = w.plan
    r = plan.route
    sys_l = lower_system_evaluator(system_evaluator(r.system))
    sys_l.ok || return f(GPUUnsupportedSpec())
    n = sys_l.n
    (1 <= n <= MAX_GPU_VARS) || return f(GPUUnsupportedSpec())
    h_rows = chart_linear_rows(r.chart)
    (sys_l.m_full + length(h_rows.rhs) == n) || return f(GPUUnsupportedSpec())
    np = length(r.start_parameters)
    ntargets = length(w.qs)
    target_ps = Matrix{ComplexF64}(undef, np, ntargets)
    @inbounds for j in 1:ntargets
        q = w.qs[j]
        length(q) == np || return f(GPUUnsupportedSpec())
        for i in 1:np
            target_ps[i, j] = q[i]
        end
    end
    tracking = tracking_data(sys_l, n, plan.tracker_options, plan.endgame_options)
    return f(
        GPUParameterSweepSpec(
            tracking, plan.starts, w.npaths, w.first_target,
            copy(r.start_parameters), target_ps, h_rows,
        ),
    )
end
