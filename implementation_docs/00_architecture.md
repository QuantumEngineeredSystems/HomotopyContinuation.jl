# Architecture

This document describes the current implementation. Planned redesigns belong in GitHub issues so current-state documentation does not become a second roadmap.

## Design rule

**Problem data stays data.** System identity, coefficients, dimensions, path counts, seeds, tolerances, and other unbounded inputs must not propagate through the numerical stack as type parameters. Static specialization is reserved for a bounded family of package-owned algorithmic choices where it produces a measured benefit.

The corresponding hot-path goals are concrete layouts, predictable dispatch, no boxing, and zero steady-state heap allocation where the numerical contract requires it.

## Frontends and lowering

Two user-facing symbolic frontends feed one `System`. `System` stores `Expression`s, so DynamicPolynomials input is converted once at construction and everything after it, from slicing and regeneration to the compiled code, is the same for both frontends:

```text
DynamicPolynomials ──→ Expression
                           │
         ┌─────────────────┴─────────────────┐
  sum of monomials                    any other expression
  (lowered term by term,              (lowered structurally,
   Jacobian from exponents)            Jacobian by differentiation)
         └─────────────────┬─────────────────┘
                           ↓
                         SExpr
                           ↓
                 canonicalization + CSE
                           ↓
                   InstructionSequence
```

User `Expression`s and execution instructions are Moshi tagged unions with concrete storage. `SExpr` nodes are interned in one `SGraph` arena and named by `Int32` ids, so CSE equality and hashing are integer operations. A sum of monomials gets its Jacobian from its exponents; any other expression is differentiated symbolically before lowering. The tape compiler performs instruction selection/fusion, ordering, and register allocation once during setup.

## Evaluation backends

An `InstructionSequence` is data shared by the available evaluator modes:

- `CompileMode.INTERPRETED`: evaluation, Jacobian, and Taylor coefficients execute through the tape interpreter;
- `CompileMode.COMPILED`: evaluation and Jacobian use RuntimeGeneratedFunctions; Taylor remains interpreted;
- `CompileMode.COMPILED_ALL`: evaluation, Jacobian, and Taylor kernels use generated functions.

The generated function is a kernel implementation detail. System-specific generated callable types must not propagate into the tracker/solver type graph.

`SystemEvaluator` is the stable numerical interface around a system evaluator. `HomotopyEvaluator` provides the analogous boundary for homotopies. Both expose concrete package-owned call signatures to tracking even when setup originated from different symbolic representations or evaluator modes.

## Systems and homotopies

`System` owns the source representation and metadata needed by public introspection/setup operations together with its numerical evaluator. Composition, fixed-parameter systems, randomized systems, affine charts, sliced systems, and the supported homotopy types adapt that data into the same evaluator contracts.

`FSVec{T}` and `FSMat{T}` are the package's concrete runtime-sized buffer aliases. Their length/shape is deliberately not part of the Julia type.

## Tracking kernel

The tracking stack is package-owned numerical state:

```text
HomotopyEvaluator
       ↓
    Tracker
   ├─ Predictor
   ├─ NewtonCorrector
   ├─ Jacobian / MatrixWorkspace
   └─ WeightedNorm
       ↓
 EndgameTracker
   ├─ Valuation
   ├─ singular endgame
   └─ infinity detection
```

Mutable buffers are allocated at construction and reused. Predictor/Newton/endgame strategy may change during a path; genuinely dynamic finite state remains runtime state rather than being forced into type parameters.

The linear-algebra layer owns LU/QR workspaces, condition estimation, scaling, and extended-precision refinement. Numerical primitives are independent of the symbolic frontend.

## Solver orchestration and execution

Public `solve` and `HC.init` normalize a problem, through `solve_cache`, into route-specific setup state. Builders construct fresh worker state containing an evaluator and tracker. A worker owns all mutable numerical scratch storage.

`SerialExecutor`, `ThreadedExecutor`, and `DistributedExecutor` determine where path work runs. Threaded execution creates worker-local state per task. The Distributed extension transports serialization-safe problem data and reconstructs process-local numerical machinery rather than treating raw function-pointer-bearing evaluator wrappers as wire data.

Higher-level core algorithms (parameter sweeps, subspace continuation, monodromy, and trace completeness checks) reuse the same path-tracking machinery while owning their algorithm-specific orchestration/state.

## Results

Tracking produces immutable `PathResult` records. Solver routes assemble these into `Result` or route-specific result types and apply clustering, multiplicity, filtering, or trace semantics above the tracker. Numerical result/status enums are explicit semantic values rather than Symbols.

## Sublibraries and umbrella package

Eight subpackages live under `lib/`, with `HomotopyContinuation` at the repository root acting as the user-facing umbrella re-exporting the core solver, polyhedral, and monodromy APIs (plus the `SemialgebraicSets` extension):

- `lib/DoubleDoubles`: leaf double-double arithmetic (`DoubleF64`, `ComplexDF64`).
- `lib/StraightLinePrograms`: symbolic expressions, CSE, straight-line program tapes, interpreted/in-place/generated kernels, and Taylor arithmetic.
- `lib/HomotopyContinuationCore`: linear-algebra primitives, systems, homotopies, adaptive path/endgame tracking, execution runtime (`SerialExecutor`, `ThreadedExecutor`, `DistributedExecutor` via `DistributedExt`), and core solvers (`TotalDegree`, `Continuation`, `ParameterSweep`, subspace sweeps).
- `lib/PolyhedralHomotopy`: polyhedral (BKK-optimal) start systems (`Polyhedral`) and `mixed_volume` built on `HomotopyContinuationCore` and `MixedSubdivisions`.
- `lib/MonodromyHomotopy`: monodromy group-action path tracking (`Monodromy`), duplicate-check seam, and completeness verification (`trace_test`) built on `HomotopyContinuationCore`.
- `lib/HomotopyContinuationCertification`: interval/Arb evaluation, arbitrary-precision tape execution (`InPlaceInterpreter`), Krawczyk-style certification (`certify`), and certified monodromy/witness-set extensions (`MonodromyHomotopyExt`, `NumericalAlgebraicGeometryExt`), keeping Arblib out of the core package.
- `lib/NumericalAlgebraicGeometry`: witness sets (`Witness`), regeneration (`Regeneration`), numerical irreducible decomposition (`IrreducibleDecomposition`), deflation, membership, and witness-set intersection built on `HomotopyContinuationCore` and `MonodromyHomotopy`.
- `lib/SagbiHomotopy`: SAGBI / Khovanskii-basis homotopies (`Sagbi`, `SagbiSystem`) with sparse direct continuation and saturation propagation built on `HomotopyContinuationCore` and `PolyhedralHomotopy`.

## Dependency direction

Dependencies are strictly acyclic and point one way:

```text
DoubleDoubles
   ↑
StraightLinePrograms
   ↑
HomotopyContinuationCore (primitives → core → tracking → runtime → solving)
   ↑                           ↑                        ↑
PolyhedralHomotopy     MonodromyHomotopy     HomotopyContinuationCertification
   ↑        ↑              ↑        ↑        (weakdeps: MonodromyHomotopy, NAG)
   │        │              │        │
   │   SagbiHomotopy       │   NumericalAlgebraicGeometry
   │                       │
   └─── HomotopyContinuation (umbrella) ───┘
```

Optional extensions and the higher-level sublibraries depend only on the declared `export` and `public` interfaces of their upstream packages, and the numerical tracking core does not depend on higher-level solvers or optional integration layers.

When changing architecture, preserve this separation and keep policy at the highest layer that actually owns it.
