# HomotopyContinuation.jl

[![Tests](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Tests.yml/badge.svg?branch=main)](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Tests.yml)
[![Quality](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Quality.yml/badge.svg?branch=main)](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Quality.yml)
[![Lint](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Lint.yml/badge.svg?branch=main)](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Lint.yml)
[![Performance](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Performance.yml/badge.svg?branch=main)](https://github.com/QuantumEngineeredSystems/HomotopyContinuation.jl/actions/workflows/Performance.yml)

Numerical homotopy continuation for polynomial and analytic systems in Julia.

HomotopyContinuation.jl provides path tracking, total-degree and polyhedral solvers, parameter continuation, subspace methods, monodromy, and serial/threaded/distributed execution behind one solver interface.

## Quick start

```julia
using HomotopyContinuation

@polyvar x y
F = System([x^2 + y - 1, x * y - 2])
result = solve(F)

solutions(result)
real_solutions(result)
```

Polynomial input uses the MultivariatePolynomials ecosystem through `@polyvar`. Analytic expressions that include division, non-integer powers, or supported transcendental functions can be built with `@var` and passed through the same `System` interface.

## Solvers and continuation workflows

The core package includes:

- total-degree and polyhedral start systems;
- square, overdetermined, affine/projective, and multi-homogeneous workflows;
- parameter and custom homotopies;
- intrinsic and extrinsic subspace continuation and sweeps;
- monodromy and trace completeness checks;
- `SerialExecutor()`, `ThreadedExecutor()`, and `DistributedExecutor()` execution;
- interpreted and RuntimeGeneratedFunctions-backed evaluation modes through `CompileMode`.

Mutable numerical state is owned by per-worker trackers/evaluators, so the same solver semantics are available across execution modes without sharing hot-path scratch storage.

## Companion packages (`lib/`)

This repository is organized as a multi-package workspace:

- `lib/DoubleDoubles`: allocation-free double-double arithmetic (`DoubleF64`, `ComplexDF64`).
- `lib/StraightLinePrograms`: symbolic expressions, CSE, straight-line program tapes, interpreter, Taylor arithmetic, and compiled lowering.
- `lib/HomotopyContinuationCertification`: rigorous interval/Arb certification (`certify`, `certify_membership`, certified monodromy duplicates), keeping Arblib out of the core package.
- `lib/NumericalAlgebraicGeometry`: witness sets, regeneration, numerical irreducible decomposition, deflation, membership, and witness-set intersection.
- `lib/SagbiHomotopy`: SAGBI / Khovanskii-basis homotopies with sparse direct continuation and saturation propagation.

```julia
using HomotopyContinuation
using HomotopyContinuationCertification

certify(F, solutions(result))
```

## Development

The current architecture is documented in [`implementation_docs/00_architecture.md`](implementation_docs/00_architecture.md), with durable implementation constraints in [`implementation_docs/01_decisions.md`](implementation_docs/01_decisions.md). [`implementation_docs/dev.md`](implementation_docs/dev.md) is the short contributor guide.

Historical migration/status/debt notes are intentionally not maintained as active documentation. Any still-actionable work from them must have an owning GitHub issue before the note is removed; Git history preserves the original analysis.

Common commands:

```sh
make test           # core + all subpackages
make test-dd        # DoubleDoubles only
make test-slp       # StraightLinePrograms only
make test-cert      # certification only
make test-nag       # numerical algebraic geometry only
make test-sagbi     # SAGBI homotopy only
make test-extensive # long reference solves
make jet            # JET package and workload analysis
make invalidations  # load-time method invalidation ceiling
make budgets        # retargeting and iterator allocation budgets
make benchmark      # steady-state benchmarks
make ttfx           # fresh-process first-use workloads
make format         # Runic
make deps           # instantiate development environments
```

Run `make help` for the complete maintained command surface.