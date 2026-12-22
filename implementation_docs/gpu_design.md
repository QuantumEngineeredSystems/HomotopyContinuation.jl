# GPU executor design (proposal)

This is a proposal for #406, #407 and #408, written against `main` at 2f52dedf. It is not yet a description of the code. Once the open questions at the end are decided, the agreed parts move into `api_design.md` and `00_architecture.md`, and this file is deleted.

Core means `lib/HomotopyContinuationCore`. "The ext" means `Core/ext/KernelAbstractionsExt/`, the package extension that loads when the user loads KernelAbstractions.

## Words used here

- **GPU code**: code that runs on the GPU. It may not allocate, throw, use runtime dispatch, or touch `Float64` (some cards have no FP64). CPU code is everything else, including the code that prepares and launches GPU work. The code currently calls these "device" and "host"; this proposal renames them to GPU and CPU everywhere, including type names such as today's `DeviceSLP` and `Device*Homotopy`.
- **Kernel**: one function launched on the GPU for many paths at once.
- **Lane**: one path inside such a batch. Lane `p` is row `p` of the batch arrays.
- **Lane step**: one predictor, Newton corrector and step-control step for one lane.
- **Tape**: the compiled straight-line program that evaluates the system and its Jacobian.
- **LU**: the LU factorisation used to solve the linear systems of Newton's method.
- **Route**: one way of producing paths, e.g. total degree, parameter continuation, polyhedral, monodromy.

## 0. Facts this design rests on

- KernelAbstractions must stay an optional (weak) dependency. Loading `KernelAbstractions` and `Adapt` costs +516 ms on `using HomotopyContinuationCore` (609 to 1125 ms, +85%) and +611 ms on `using HomotopyContinuation` (793 to 1404 ms, +77%), fresh process, median of 5.
- `Adapt` alone is free: it loads in 0.4 ms, and HC loads in 809 ms with it versus 816 ms without, within noise. Adapt can be a hard dependency of Core.
- A package extension is not an interface. Anything a companion package calls must be a `public` name in some package's `src`, or a method of one.
- There is precedent for shared CPU/GPU numerics in `src`: `src/tracking/step_control.jl` holds the scalar step-control rules (`verify_newton`, `accepted_step_size`, `trust_region_step`, ...) that both the CPU tracker and the GPU kernels call. This design extends that idea: numerics that are safe on the GPU live in `src`, and only launching lives in the ext.
- Not yet measured: the load-time cost of moving about 3k lines of `@inline` GPU numerics from the ext into Core `src`. Step 1 of the migration measures it with a 1% gate.

### What is wrong with the code today

1. **Companion logic lives inside Core.** Monodromy has `GPUMonodromyLoopSpec` (src/runtime/gpu_interface.jl:289), `gpu_monodromy_spec` (:442), the hooks `pack_monodromy_wave` and `finish_gpu_monodromy_wave!` (src/runtime/gpu_handoff.jl:350, 363), its own kernels and dedup (ext/monodromy_kernels.jl, 284 lines) and its own wave driver (ext/monodromy_driver.jl, 358 lines). Polyhedral has the same shape: `GPUPolyhedralSpec`, `gpu_polyhedral_spec`, toric kernels (ext/kernels.jl:280-420), `run_phase_bulk!(::DevicePolyhedralHomotopy)` and `run_f32_polyhedral_retries!`.
2. **Two parallel type families per route.** Nine CPU-side specs `GPU*Spec` (gpu_interface.jl:176-316) and nine GPU-side types `Device*Homotopy` (ext/types.jl:128-519), connected by nine `device_homotopy` methods. Every GPU-side type repeats `target_jac, target_eval, target_rows, n`.
3. **Closed `Union`s as the extension point.** `ParamDrivenHomotopy`, `LinearRowParamHomotopy` (ext/eval.jl:1-12), the phase union of `newton_correct_lane!` (ext/step_helpers.jl:247) and the `has_fused_ht` list (ext/types.jl:316-324). Adding a route means editing all of them.
4. **Duplicated lane numerics.** `init_monodromy_seg_lane!` re-implements `init_t1_lane!` and `init_tangent_lane!`. `eval_monodromy_seg_ht_soa!` re-implements `eval_homotopy_param_ht_soa!` with identical arithmetic. `polish_monodromy_base_f64!` is a variant of `polish_fp64_lane!`. The monodromy chunk kernel is a variant of `gpu_track_chunk_kernel!` with its own step policy. The wave driver re-implements the batch driver's double buffering.
5. **Duplicated tapes.** `CertDeviceSLP` (Certification ext:17-112) is `DeviceSLP` with interval constants, and `launch_cert_kernel!` is `launch_kernel!`, each with its own exemption entry.
6. **Tuples used as records.** Six-tuples from `batch_buffer_dims`, nine- and ten-tuples of outcomes (`MonodromyWaveResult`, the returns of `download_f64_batch`), nine-tuples of lane scalars (`load_lane_scalars`).

### Where `api_design.md` is silent or stale

- It says nothing about the GPU executor beyond "one scheme that also fits a later `GPUExecutor`". §4 lists neither `GPUExecutor` nor `GPUPrecision`, though both are exported.
- §4 names the protocol function `with_loop_trackers`; the code has `with_queue_workers` and `map_queue!`.
- §4 promises that serial, threaded and distributed runs give the same answer. On the GPU the honest promise is weaker and should be written down: the same solution set and the same certification verdicts, not bit-identical endpoints.

## 1. Concepts and layers

| Concept | Meaning | Lives in |
|---|---|---|
| **GPU target** | The target system `F` prepared once for the GPU: Jacobian tape, evaluation tape, extra affine rows, `n`. The same for every route. | Core `src/gpu/` |
| **Path** | How `H(x, t)` deforms the target as `t` goes from 1 to 0: a start-system blend, a straight line in parameter space, moving linear rows, a moving coordinate frame, or a toric path. A path can have several **segments** (a monodromy loop has 3; polyhedral has a toric segment and then a straight one). | Core `src/gpu/`; parameter paths are open to companions |
| **GPU homotopy** | `GPUHomotopy(target, path)`: plain data, one struct used on both CPU and GPU, converted to a precision and a backend with Adapt. | Core `src/gpu/` |
| **Lane state** | `LaneState`: t, previous t, step size, ω, μ, accepted and rejected counts, current segment. | Core `src/gpu/` |
| **Lane step** | Predictor, Newton corrector and step control on one lane, calling the shared rules of `step_control.jl`. Generic in the element type. | Core `src/gpu/lane.jl` |
| **Endpoint stage** | What happens at `t = 0`: Newton polish with residual and condition checks, double-double polish, Cauchy endgame, endpoint dedup. | numerics in Core `src/gpu/`, kernels in the ext |
| **Batch** | `N` lanes in GPU arrays, their CPU copies, and the active set (`BatchWorkspace`). | struct in Core `src`, allocation in the ext |
| **Path kernel** | A thin `@kernel`: load the lane, run lane steps for one chunk, store the lane. One family: track, cooperative track, init, polish, endgame, dedup. | the ext only |
| **Precision tier** | `GPUPrecision.FLOAT64 / MIXED / FLOAT32`, escalation from FP32 to FP64, and double-double polish. A driver decision; a route never sees it. | the ext driver |
| **Handoff** | The per-lane `GPUPathStatus` and the CPU finish: CPU endgame for paths the GPU could not finish, CPU retry, result assembly. | Core `src/runtime/` |
| **Other GPU computations** | GPU work that is not path tracking (today only Krawczyk certification). It reuses the tape, the lane LU and `launch_kernel!`. | the owning package's KernelAbstractions extension |

Dependencies, with one new hard dependency (Adapt):

```text
DoubleDoubles
   ↑
StraightLinePrograms            (tape compiler)
   ↑
Core src  ── Adapt              primitives → core → tracking → gpu → runtime → solving
   ↑            gpu/ = target, paths, GPUHomotopy, lane step, endpoint numerics,
   │                   lane LU, BatchWorkspace and GPUOutcome structs, launch_kernel!
Core ext (KernelAbstractions)   kernels, allocation, synchronisation, drivers,
   │                            precision tiers, GPU map_paths and map_queue!
   ↑ (methods of Core public names only)
Polyhedral, Monodromy, NAG, Sagbi src   CPU-side lowering to GPUHomotopy; no extension
Certification ext (KernelAbstractions)  Krawczyk kernel on Core's public GPU names
```

The new `gpu` layer sits between `tracking` and `runtime`. Nothing in `src/gpu/` touches a GPU backend; everything that does is in an extension.

## 2. How a route plugs in

A route **lowers its work to a `GPUProblem`** in its own `src`:

```julia
struct GPUProblem{H <: GPUHomotopy}       # Core src, public
    homotopy::H                           # Float64 data on the CPU
    tracker_options::TrackerOptions
    endgame_options::EndgameOptions
end
gpu_problem(f, work::PathWork)            # public; default f(UnsupportedGPUWork())
```

`gpu_problem` replaces `gpu_homotopy_spec` and `lower_tracking_plan`, which are two spellings of one concept today. The building blocks are public: `GPUTarget(sys::SystemEvaluator, chart)` (which hides `GPUSLPData` and `GPULinearRows`) and the Core path kinds below.

A route whose work is a **queue** of jobs (monodromy today) also implements, by dispatch on its work type:

```julia
lane_start!(x::AbstractVector, lane_params::AbstractMatrix, work, job)   # CPU: pack one job
gpu_result(work, job, outcome::GPUOutcome) -> R                          # CPU: finish one job
```

Jobs that do not converge on the GPU are run as `work(worker, job)` on the CPU by Core, in job order, as `finish_gpu_monodromy_wave!` does today. `GPUOutcome` (public, replaces every outcome tuple) carries `x, t, ω, μ, residual, cond, accepted, rejected, winding, status, duplicate_of`. These two functions replace the two monodromy hooks in Core: they belong to queues, not to monodromy.

A **new kind of path** is open to companions when it is a path in parameter space, which covers every companion today:

```julia
abstract type AbstractParameterPath end                                     # public
nsegments(path) -> Int32                                                    # public, default 1
parameter_endpoints(path, lane, item, segment, i) -> (p_start_i, p_target_i)  # public
```

Each segment is the straight line `t p_start + (1 - t) p_target`. Start-system blends, moving rows, moving frames and the toric path stay closed and owned by Core: each needs its own Jacobian chain rule, and opening them would expose the tape internals.

### Every route under this contract

| Route | Lowered in | Path | GPU code the owner writes |
|---|---|---|---|
| Total degree | Core src | `StartBlend(TotalDegreeStart(degrees, scales), γ, randomizer)` | none |
| Start-target, symbolic `Homotopy` | Core src | `StartBlend(TapeStart(start_jac), γ, homotopy_rows)` | none |
| Parameter (`Continuation`) | Core src | `ParameterLine(start_p, target_p)` | none |
| Parameter sweep | Core src | `ParameterSweep(start_p, target_ps, n_starts, first_target)` | none |
| Polyhedral | PolyhedralHomotopy/src/gpu.jl | 2 segments: `ToricPath(w, w_max, τ0, cell)`, then `ParameterLine` | none |
| Extrinsic subspace (also NAG `move_slice`) | Core src | `GeodesicRows(Q, Q_cos, Θ, b0, a - b)` | none |
| Intrinsic subspace | Core src | `GeodesicFrame(...)` | none |
| Monodromy loops | MonodromyHomotopy/src | `LanePolygon(vertices)`: 3 segments, per-lane vertices filled by `lane_start!` | none |
| Certification (Krawczyk) | Certification ext | not a path | the Krawczyk kernel only |

How a monodromy loop runs on the shared path kernel: the segment index is a field of `LaneState`. `parameter_endpoints(::LanePolygon, lane, _, seg, i)` picks the two vertices of segment `seg` for that lane. When a lane reaches `t = 0` and `seg < nsegments(path)`, the shared lane function `next_segment!` restarts it at `t = 1` on the next segment (today's `init_monodromy_seg_lane!`, which is `init_t1_lane!` without resetting the counts). For one-segment paths `nsegments` is a constant and the branch compiles away. The spatial-hash dedup becomes a Core endpoint stage that fills `GPUOutcome.duplicate_of`: deduplicating endpoints is already a Core concept (`UniquePoints`).

**Two routes that do not exist yet, as a test of the contract:**

- *Complex detour for a real parameter path* (api_design.md §12). The route lowers `p → q → p₁` with a random complex `q` to a two-segment `LanePolygon`, or defines its own `AbstractParameterPath`. No kernel, no Core edit.
- *Newton refinement of a batch of points* (`newton` on many points, pre-refinement before certification, NAG membership tests). This is a new computation, not a new homotopy, so it lands in Core: a `RefineWork`, a constant path at `t = 0`, and a kernel of about 30 lines in the ext that reuses `correct_at_fixed_t!` and `polish_fp64_lane!`. This is where the design stops being open: new homotopies need no Core edit, new computations do, and each is a small composition of existing lane functions.

## 3. Three architectures

### A. One GPU path tracker in Core (recommended)

Core owns every tracking kernel and driver. Routes lower to `GPUHomotopy` values and, for queues, implement `lane_start!` and `gpu_result`. Companions write no GPU code.

- **New public names (13):** `GPUProblem`, `gpu_problem`, `GPUHomotopy`, `GPUTarget`, `AbstractParameterPath`, `parameter_endpoints`, `nsegments`, `LanePolygon`, `lane_start!`, `gpu_result`, `GPUOutcome`, and for other GPU computations `GPUTape` (today's `DeviceSLP`, made generic over the element type), the lane LU (§4) and `launch_kernel!`. The path kinds used by Polyhedral (`ToricPath`, `ParameterLine`) are public as constructors.
- **Public names removed (17):** the nine `GPU*Spec` types, `GPUHomotopySpec`, `GPUUnsupportedSpec`, `GPUTrackingData`, `GPUSLPData`, `GPULinearRows`, `GPUSubspaceData`, `gpu_homotopy_spec`, `lower_tracking_plan`, `gpu_polyhedral_spec`, `gpu_monodromy_spec`, `pack_monodromy_wave`, `finish_gpu_monodromy_wave!`. Net about −5 public names, and the remaining ones are concepts rather than plumbing.
- **Companions own:** CPU-side lowering (Polyhedral's weights, Monodromy's loop packing and admission) and result assembly. Certification owns its Krawczyk kernel.
- **Deleted:** the spec layer and the `device_homotopy` methods (about 450 lines), the monodromy kernels and wave driver (about 640 lines, replaced by a GPU `map_queue!` of about 150 lines that reuses the batch driver), the closed unions, `CertDeviceSLP` and its helpers (about 100 lines), `launch_cert_kernel!` and one exemption entry.
- **Load time and compile time:** no KernelAbstractions in Core, Adapt is free. A run that uses both a parameter route and monodromy compiles one chunk kernel per `(path type, T)` instead of two kernel families.
- **Runtime:** the shared chunk kernel carries the monodromy policy as data (`GPUTrackerParams` gains `min_step_floor`, `max_consecutive_rejections`, `final_segment_handoff`), so the arithmetic is copied, not changed. Expected neutral; checked by A/B on the monodromy and sweep benchmarks.
- **#407:** there is one lane step for every route, so each #407 item is decided in one place: moved onto `step_control.jl`, or kept as a documented field of `GPUTrackerParams`. #408 then changes CPU and GPU together through `verify_newton`.
- **Risks:** Core is where new *computations* (not homotopies) must be added. The open contract is deliberately narrow (parameter paths). Moving numerics into `src` brings them under StrictMode, JET and ExplicitImports, which is a gain but a large first diff.

### B. Public GPU toolkit; companions write their own kernels

Core publishes the lane functions and the batch machinery; Monodromy (and later Polyhedral) keep their own kernels and drivers in their own KernelAbstractions extensions.

- **Public names:** about 30 (`PathBatchBuffers`, `BatchWorkspace`, `BatchDims`, `LaneState`, `GPUTrackerParams`, `predict_standard_step!`, `newton_correct_lane!`, `accepted_dt`, `rejected_dt`, `step_quality_abort`, `commit_accepted_point!`, `inf_norm_soa`, `solve_tangent_lane!`, `init_t1_lane!`, `polish_fp64_lane!`, LU, norms, allocation stubs, ...), all internal numerics frozen into an interface.
- **Duplication stays:** every companion that writes kernels re-implements chunking, compaction, double buffering and precision tiers. The monodromy driver already does.
- **Load time:** each companion extension loads and compiles separately when KernelAbstractions is loaded.
- **#407 cannot converge:** each companion kernel keeps its own step policy.
- **Risk:** a companion extension would call methods defined in Core's extension. Julia cannot declare that dependency, so precompile workloads depend on load order.

### C. A plus a public pipeline of stages

As A, but the driver runs a list of stages declared by the route, e.g. `stages(::LanePolygon) = (Track(), Polish(), Dedup())`. Companions can add a stage by writing its kernel in their own extension.

- **Public names:** A plus `AbstractStage`, the stage types, `stages`, and the toolkit of B for custom stages (about 12 more).
- **Gain over A:** a new computation can live outside Core; Krawczyk becomes a stage after a Core refinement stage.
- **Cost:** a stage interpreter, B's public toolkit, and B's load-order risk for every custom stage. Today only one non-tracking GPU computation exists (Krawczyk), and it does not need the tracking driver.

### Recommendation

**A.** It removes the most code, shrinks the public interface, gives every route one lane step (the only way #407 can converge), keeps KernelAbstractions out of every companion except Certification, and keeps the single runtime-critical inner loop in one place. The stage structure inside the Core driver stays internal and data-like, so C remains a later, local change if a second non-tracking GPU computation appears.

## 4. Linear algebra and certification

### What exists today

1. **CPU LU** (`MatrixWorkspace`, src/primitives/linear_algebra/factorize.jl): split-complex generated kernels for small `n`, blocked LAPACK from `LAPACK_LU_MIN`, optional row scaling. Used by CPU tracking. This is what keeps CPU results bit-identical and it stays.
2. **Lane LU** (`lu_factorize_soa!` / `lu_backsub_soa!`, ext/linalg.jl): row equilibration, `cabs1` pivoting, reciprocal pivots, no finiteness check. Used by GPU tracking at every precision, plus a cooperative shared-memory variant.
3. **Certification LU** (`lu_factor!` / `lu_solve!` / `lu_inverse!`, Certification src/certification.jl:1131-1210): unblocked, no scaling, max-norm pivoting, division, finiteness checked. Used on the CPU for `n < 24` and inside the GPU Krawczyk kernel. LAPACK for larger `n` on the CPU.

### What Krawczyk needs from the LU

The Krawczyk operator `K(X) = x̃ - C F(x̃) + (I - C J(X)) (X - x̃)` is evaluated in interval arithmetic. If `K(X) ⊂ int X`, then `X` contains a unique zero, for **any** matrix `C`. So the LU that builds the preconditioner `C` only has to give a finite `C` (a NaN or Inf must make the test fail) and the same `C` for the same input. Its accuracy affects only how often certification succeeds and how wide the boxes are. **Nothing in certification needs its own LU arithmetic.** The three LUs differ for historical and memory-layout reasons.

### Options

- *One LU everywhere.* Not possible without changing CPU tracking, whose LU layout is what makes it fast and bit-identical.
- *Two LUs by memory layout, delete the certification LU.* (i) The CPU LU for CPU tracking, unchanged. (ii) One lane LU in Core `src/gpu/linalg.jl`, written over `AbstractMatrix` so that a lane is `view(J, p, :, :)`, generic in the element type, plus a `lane_inverse!` that checks finiteness. It serves GPU tracking, GPU certification and CPU certification for `n < 24`. CPU certificates for `n < 24` change in their last bits.
- *Two LUs by memory layout, keep the certification LU on the CPU.* The GPU Krawczyk kernel moves to the lane LU; the CPU keeps `lu_factor!` / `lu_inverse!`, narrowed to `Matrix{ComplexF64}`. CPU certificates stay bit-identical. The only gain is that GPU tracking and GPU certification share code.

### Exact numerical changes if the certification LU is deleted

- **CPU tracking:** none.
- **GPU tracking:** none, as long as the lane LU over views performs the same operations as the current one. Checked by bit identity of all twelve GPU workloads on the KernelAbstractions CPU backend.
- **CPU certification, `n < 24`:** `C` and the refined `x̃` change in the last bits (row equilibration and `cabs1` pivoting can change the pivot order on badly scaled rows; multiplying by reciprocals rounds differently). `n ≥ 24` (LAPACK) is unchanged. A certified, real or complex verdict can in principle flip on a borderline box.
- **GPU certification:** identical to the new CPU certificates for `n < 24`.
- **Soundness:** unchanged, by the argument above.

Either way, the tape becomes `GPUTape{C}`, generic over the element type, so interval tapes use it and `CertDeviceSLP`, `build_cert_slp`, `evaluate_cert_tape!` and `extract_cert_u!/J!` (Certification ext:17-112) are deleted.

## 5. Migration plan

Each step is bit-identical unless marked. Each runs locally only the GPU workloads (`workloads/gpu.jl`, twelve workloads on `KernelAbstractions.CPU()`) and the affected test files. "Bit-identical" means a scratch script hashes every field of every result of those workloads and of the `test/extensions/gpu.jl` solves, on `main` and on the branch.

1. **Adapt into Core; GPU numerics into `src/gpu/`.** Move the lane LU, evaluation, step helpers, the plain lane helpers of ext/kernels.jl, and every struct of ext/types.jl into `src/gpu/{types,linalg,eval,lane}.jl`, internal, renamed from `Device*` to `GPU*`. Allocation stays in the ext. Check: bit identity; `using` time A/B with a 1% gate.
2. **One homotopy type family.** `GPUHomotopy(target, path)` replaces the nine `GPU*Spec` and nine `Device*Homotopy` types; a precision adaptor (`adapt(Precision{T}(), H)`) replaces the nine `device_homotopy` methods; `GPUProblem` and `gpu_problem` replace `GPUTrackingData`, `gpu_homotopy_spec` and `lower_tracking_plan`; the closed unions become dispatch on the path. Check: bit identity; first GPU call A/B.
3. **Records instead of tuples.** `LaneState`, `BatchDims`, `GPUOutcome`. Check: bit identity; runtime A/B.
4. **Monodromy on the shared kernel; GPU `map_queue!` in Core.** `LanePolygon`, the segment field, `next_segment!`, the monodromy step policy as `GPUTrackerParams` fields, the dedup endpoint stage, `lane_start!` and `gpu_result`. Delete ext/monodromy_*.jl and both hooks; `GPUMonodromyLoopSpec` and `gpu_monodromy_spec` leave Core. Check: bit identity of the monodromy workloads; runtime A/B on a large monodromy run. **Closes #406.**
5. **Polyhedral lowering out of Core.** `GPUPolyhedralSpec`, `gpu_polyhedral_spec` and `run_f32_polyhedral_retries!` become the two-segment `ToricPath` / `ParameterLine` problem lowered in PolyhedralHomotopy/src/gpu.jl. Check: bit identity of the polyhedral workloads.
6. **Step-control unification (numerics change).** Every #407 item moves onto `step_control.jl` or becomes a documented `GPUTrackerParams` field; the monodromy and standard polish become one. Check: outcome comparison on the reference systems (solution counts, failures, accuracy), 20-system runtime geomean against `main`, independent review before pushing. **Closes #407.** #408 is its own reviewed PR.
7. **Lane LU over views; tape generic in the element type.** GPU tracking bit-identical.
8. **Certification on the lane LU.** Depends on question 3 below. Check: CPU certificates for `n ≥ 24` bit-identical; for `n < 24`, equal verdict counts and every certified box re-certifies with Arb at `max_precision`; GPU and CPU certificates equal on the KernelAbstractions CPU backend. If the CPU certification LU is kept, CPU certificates must be bit-identical everywhere.
9. **Spec update.** `api_design.md` §4 gains the GPU executor, its public names and the "same solution set and verdicts" promise; `with_loop_trackers` is corrected.

Risks across the plan:

- **Extension load order** disappears for tracking under A, since no companion has a GPU extension. Certification's extension calls only methods of Core `src` and of KernelAbstractions, never methods defined in Core's extension.
- **Quality gates.** Exemption keys are `(function, file)` pairs, so step 1 moves them with the code. StrictMode's file list can then include `src/gpu/*.jl`, a new guarantee for GPU numerics. Every new public name needs a contract docstring.
- **FP32-only GPUs.** The precision adaptor must convert every `Float64` field of a path (γ, weights, τ0) to `T`; the FP32-only test in `test/extensions/gpu.jl` covers this.
- **Load time** of the larger Core `src`: measured in step 1, before anything is built on it.

## 6. #408: the ω update after a contraction

`verify_newton` in `src/tracking/step_control.jl` updates the Lipschitz estimate ω after the first Newton iteration (`k = 0`) as

```julia
ω_new = 2 * norm_Δx / (norm_Δx_next * norm_Δx_next)
ω = ω_new < ω ? ω_new : max(T(0.25) * ω, T(0.1))
```

This is inherited unchanged from HC.jl v2. The Newton-Kantorovich contraction `‖Δx₁‖ ≤ (ω/2) ‖Δx₀‖²` gives the estimate `ω̂ = 2 ‖Δx₁‖ / ‖Δx₀‖²`, so numerator and denominator look swapped. The CPU tracker then applies `accepted_ω = max(ω_newton, ω/2, 0.1)`, so a fix only changes the result when `ω̂` falls between `ω/2` and `ω`. Two candidate fixes:

- **Minimal:** `ω_new = 2 * norm_Δx_next / norm_Δx^2`, keeping the else branch that divides ω by 4.
- **Principled:** `ω = min(ω̂, ω)`. Noise in `‖Δx₁‖` can only make `ω̂` larger, never smaller, so taking the minimum is safe.

Both will be compared against `main` on the reference systems (solutions found, failures, accepted and rejected steps, runtime) before one is chosen and reviewed independently.

## 7. Open questions

1. **Architecture.** A (one GPU path tracker in Core), B (public GPU toolkit, companions write kernels) or C (A plus a public stage pipeline)? The recommendation is A.
2. **Naming.** This proposal uses "GPU" for everything that runs on the GPU and renames today's `Device*` names accordingly (`DeviceSLP` → `GPUTape`, `Device*Homotopy` → `GPUHomotopy`). Is `GPUProblem` / `gpu_problem` / `GPUOutcome` / `gpu_result` the right vocabulary, or should the queue protocol (`lane_start!`, `gpu_result`) use names that do not mention the GPU, since it is a protocol of queues?
3. **Certification LU.** Delete the certification LU (CPU certificates for `n < 24` change in their last bits, still sound), or keep it on the CPU (CPU certificates stay bit-identical, less code removed)?
4. **How open is the path contract.** Only parameter paths are open to companions. Is that enough, or should a companion be able to define a path with its own Jacobian structure (which would expose the tape)?
5. **The GPU promise in `api_design.md`.** Is "same solution set and same certification verdicts, not bit-identical endpoints" the guarantee we want to write down for `GPUExecutor`?
6. **#408 fix.** Minimal or principled, after the comparison in §6?
