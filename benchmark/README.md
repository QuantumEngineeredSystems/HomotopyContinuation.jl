# Benchmarks and Frozen Performance Budgets

This directory holds the runtime and first-use (TTFX) benchmarks together with the frozen performance and compiler budgets enforced in CI.

## Harnesses and Commands

```sh
# Fresh-process first-use latency across workloads/
make ttfx

# Microbenchmarks (primitives, interpreter, core, tracking, compile modes, solving)
make benchmark

# Load-time invalidation ceiling and retargeting / ResultIterator budgets
make invalidations
make budgets
```

## CI Regression Policy

- **Performance (`.github/workflows/Performance.yml`)**: Runs same-runner A/B runtime benchmarks on PRs with `MilesCranmer/AirspeedVelocity.jl` (`benchmark/benchmarks.jl`, comparing `main` vs PR head on time, memory, and load time), and a strict same-runner A/B **Four-Timing Gate** (`benchmark/ttfx/four_timings.jl` and `benchmark/ttfx/compare_four_timings.jl`, comparing PR `base` vs `head` across `4. warm`, `3. cold (TTFX)`, `2. load`, and `1. precompile`, with reverse-order confirmation on flagged metrics that fails CI on confirmed regressions).
- **Static, invalidation, and allocation gates (`.github/workflows/Quality.yml`)**: Runs parallel per-package `aqua`, `allocations`, `budgets`, `concrete_types`, `explicit_imports`, `inference`, `instruction_count` (in `StraightLinePrograms`), `invalidations`, `jet`, and `StrictMode`.

## Frozen Compiler, Invalidation, and Allocation Budgets

### Load-Time Method Invalidations (`test/quality/invalidations.jl`)

Measured on `using HomotopyContinuation` after preloading all direct dependencies and weak dependencies (`deps` and `weakdeps` in `Project.toml`):

| Metric | Measured (Julia 1.13.4) | Enforced Ceiling |
| --- | ---: | ---: |
| Package-owned invalidation groups (`src/`, `ext/`) | 0 | `== 0` |
| Package-owned invalidated backedges | 0 | `== 0` |
| Total invalidated backedges (incl. Moshi `@data` `variants`) | 3 | `<= 3` |
| Total root method-table invalidations | 3 | `<= 3` |

### Retargeting, ParameterSweep-Step, and `ResultIterator` Budgets (`test/quality/budgets.jl`)

Each budget is exact zero or a comparison between two measurements of the same run. Measured on Julia `1.13.4` inside typed functions after warmup:

| Operation | Measured (bytes) | Enforced Property |
| --- | ---: | --- |
| `target_parameters!` / `set_parameters!` (`ParameterHomotopy` & `AffineChartHomotopy`) | 0 | `== 0` |
| `set_parameters!` + `track!` on `Tracker` and `EndgameTracker` | 0 | `== 0` |
| `ParameterSweep` extra target vs worker setup (2 paths) | 7,823 vs 17,225 | target `<` setup |
| `target_parameters!` / `set_parameters!` on cached subspace homotopy (`gamma = 1`) | 0 | `== 0` |
| `set_parameters!` on cached subspace homotopy (non-unit `gamma`) | 0 | `== 0` |
| `target_parameters!` on uncached subspace homotopy, before vs after 20 more retargets | 72,072 / 75,248 | equal |
| `ResultIterator` first / next `iterate`, `N = 4` vs `N = 256` start paths | 15,472 / 496 | equal across `N` |
| `ResultIterator` first / next `iterate`, 16 vs 81 `TotalDegree` paths | 21,056 / 656 | equal across path counts and steps |

### Code-Size Contracts

- **Tape instruction counts (`lib/StraightLinePrograms/test/quality/instruction_count.jl`)**: Enforces exact per-system upper bounds across 26 cyclic, chain, dense quadratic, and random sparse polynomial systems alongside ground-truth evaluation and Jacobian checks.
