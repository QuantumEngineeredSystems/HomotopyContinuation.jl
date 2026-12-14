# Benchmarks and Frozen Performance Budgets

This directory holds the runtime and first-use (TTFX) benchmarks together with the frozen performance and compiler budgets enforced in CI.

## Harnesses and Commands

```sh
# Fresh-process first-use latency across workloads/
make ttfx

# Microbenchmarks (primitives, interpreter, core, tracking, compile modes)
make benchmark

# Load-time invalidation ceiling and retargeting / ResultIterator budgets
make invalidations
make budgets
```

## CI Regression Policy

- **TTFX (`.github/workflows/TTFX.yml`)**: Runs `julia-actions/julia-ttfx-check` on `benchmark/ttfx/ttfx_check.jl` (total degree, polyhedral, and parameter continuation).
- **Static, invalidation, and allocation gates (`.github/workflows/Quality.yml`)**: Runs `aqua`, `allocations`, `budgets`, `concrete_types`, `explicit_imports`, `inference`, `instruction_count`, `invalidations`, and `StrictMode`.

## Isolated v2 vs v3 Comparison

Measured on Julia `1.13.4` (`-t 1 --gcthreads=1`), with the isolated harness of #173, comparing v2 `v2.24.1` (`upstream/main` `cfe6f044`, default `mixed` compilation) against v3 `v3.0.0-DEV` (`049046e5`, default `interpreted` evaluation, zero per-system codegen) in isolated environments and separate processes (`5` steady samples, `2` fresh-process TTFX samples):

| Workload | v2 TTFX (s) | v3 TTFX (s) | TTFX v2/v3 | v2 steady (ms) | v3 steady (ms) | Steady v2/v3 | Steps (v2/v3) | Sols (v2/v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_katsura4` | 42.414 | 1.088 | 38.98x | 9.10 | 7.08 | 1.29x | 759 / 838 | 16 / 16 |
| `total_degree_katsura5` | 37.442 | 1.058 | 35.40x | 14.89 | 19.87 | 0.75x | 1572 / 1910 | 32 / 32 |
| `polyhedral_cyclic5` | 63.317 | 1.823 | 34.73x | 33.29 | 32.53 | 1.02x | 4558 / 3739 | 70 / 70 |
| `polyhedral_cyclic6` | 71.042 | 2.013 | 35.29x | 195.66 | 130.29 | 1.50x | 13182 / 10588 | 156 / 156 |
| `parameter_continuation_katsura4` | 53.795 | 2.338 | 23.01x | 7.57 | 1.63 | 4.64x | 238 / 237 | 16 / 16 |
| `monodromy_katsura3` | 50.028 | 12.157 | 4.12x | 8.93 | 6.60 | 1.35x | 32 / 32 | 8 / 8 |
| `certify_katsura4` | 59.086 | 9.035 | 6.54x | 4.56 | 0.34 | 13.39x | - / - | 16 / 16 |

Key observations:
- Solution counts match v2 identically on all 7 workloads.
- First-solve TTFX is `4.1x` to `39.0x` faster in v3 (`1.06 s` to `2.34 s` on core continuation routes vs `37.4 s` to `71.0 s` in v2).
- Steady-state runtime in v3's default `interpreted` mode beats v2 (`mixed`) on 6 of 7 workloads (`1.02x` to `13.39x`). On `total_degree_katsura5`, v3 takes `1910` vs `1572` steps (`1.21x` more steps), accounting for most of the `0.75x` ratio against v2's compiled evaluation.

## Net Benefit of `src/precompile.jl`

Measured on Julia `1.13.4` (`-t 1 --gcthreads=1`, median of 3 fresh processes per workload) comparing `src/precompile.jl` disabled (`OFF`) against the shipped workload (`ON`). Standalone `using HomotopyContinuation` load time increases from `1.493 s` (`OFF`) to `2.254 s` (`ON`, `+0.761 s`), while first-solve latency drops by `38.3 s` to `76.0 s`:

| Workload | OFF load (s) | OFF first (s) | OFF total (s) | ON load (s) | ON first (s) | ON total (s) | Net delta (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_interpreted_serial` | 1.436 | 48.065 | 49.501 | 1.634 | 0.351 | 2.005 | -47.496 | 24.69x |
| `polyhedral_interpreted_serial` | 1.382 | 77.749 | 79.185 | 2.252 | 0.856 | 3.160 | -76.025 | 25.06x |
| `parameter_interpreted_serial` | 1.407 | 39.223 | 40.612 | 1.560 | 0.721 | 2.274 | -38.338 | 17.86x |
| `monodromy_serial` | 1.383 | 43.200 | 44.600 | 1.514 | 0.697 | 2.201 | -42.399 | 20.26x |
| `ttfx_check (3 default routes)` | 1.363 | 63.021 | 64.424 | 1.579 | 1.511 | 3.090 | -61.334 | 20.85x |

Because `src/precompile.jl` reduces total load-plus-first-solve latency by `17.9x` to `25.1x` for less than `0.8 s` of load overhead, it is retained.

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
| `start_parameters!` / `target_parameters!` / `set_parameters!` (`ParameterHomotopy` & `AffineChartHomotopy`) | 0 | `== 0` |
| `set_parameters!` + `track!` on `Tracker` and `EndgameTracker` | 0 | `== 0` |
| `ParameterSweep` extra target vs worker setup (2 paths) | 7,823 vs 17,225 | target `<` setup |
| `target_parameters!` / `set_parameters!` on cached subspace homotopy (`gamma = 1`) | 0 | `== 0` |
| `set_parameters!` on cached subspace homotopy (non-unit `gamma`) | 0 | `== 0` |
| `target_parameters!` on uncached subspace homotopy, before vs after 20 more retargets | 72,072 / 75,248 | equal |
| `ResultIterator` first / next `iterate`, `N = 4` vs `N = 256` start paths | 15,472 / 496 | equal across `N` |
| `ResultIterator` first / next `iterate`, 16 vs 81 `TotalDegree` paths | 21,056 / 656 | equal across path counts and steps |

### Code-Size Contracts

- **Tape instruction counts (`test/quality/instruction_count.jl`)**: Enforces exact per-system upper bounds across 26 cyclic, chain, dense quadratic, and random sparse polynomial systems alongside ground-truth evaluation and Jacobian checks.
