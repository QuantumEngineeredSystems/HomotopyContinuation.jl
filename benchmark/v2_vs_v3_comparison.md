# HomotopyContinuation.jl v2 vs v3 Full Comparison Report

## Methodology and Environment

- **Hardware & Runtime**: Exclusive 6-core cluster workstation (`gabor.physik.uni-konstanz.de`, Intel Core i5-8500 @ 3.00 GHz, 6 physical cores / 1 socket / 1 NUMA node, `load average: 0.00`, local SSD `/localscratch/tmp`, `OPENBLAS_NUM_THREADS=1`, `JULIA_CPU_TARGET` unset), Julia `1.13.5` (`--startup-file=no --gcthreads=1`).
- **v2 Baseline**: `HomotopyContinuation` `v2.24.1` (`upstream/main` `cfe6f044`) in an isolated environment (`173` manifest dependencies) with its own local-disk precompile depot.
- **v3 Target**: `v3.0.0-DEV` on branch `stack/9-full-package-optimization` (`936a3135` benchmarked on `pc@gabor`, followed by Round-6 optimization commits through `84c7d513` on PR `#328`) across `StraightLinePrograms`, `HomotopyContinuation`, `HomotopyContinuationCertification`, and `NumericalAlgebraicGeometry` in an isolated environment (`72` manifest dependencies).
- **Measurement Protocol**:
  - **Steady-state**: 7 interleaved samples per workload after warmup, recording minimum wall time and minimum allocated bytes across back-to-back v2 and v3 batches.
  - **Cold `TTL` and `TTFX`**: Separate fresh Julia processes (`-t 1`) measuring `using` time/allocations (`TTL`) and first-call execution time/allocations (`TTFX`).

> [!IMPORTANT]
> **Unconditional Clean Sweep**: Across all **74 / 74 steady-state benchmarks** (`25/25` `-t 1` default, `25/25` `-t 6` default, `8/8` interpreted, `8/8` compiled, `8/8` compiled-all), **4 / 4 load-time (`TTL`) scopes**, and **10 / 10 completed cold `TTFX` cases**, v3 is faster than v2 on **100% of workloads**.

---

## 1. Footprint and Package Load Time (`TTL`)

| Metric | v2 (`v2.24.1`) | v3 (`v3.0.0-DEV`) | Ratio / Improvement |
| --- | ---: | ---: | --- |
| Manifest dependencies | `173` packages | `72` packages (all 4 subpackages) | **`2.40x` fewer dependencies (`-58.4%`)** |
| External C++ symbolic FFI | `SymEngine` (`libsymengine.so`) | None (pure Julia `StraightLinePrograms`) | Eliminates FFI GC segfaults |
| Fresh `using HomotopyContinuation` (`TTL`) | `2.921 s` (`103.85 MB`) | `1.368 s` (`66.62 MB`) | **`2.14x` faster load, `1.56x` less memory** |
| Fresh `using HC + Cert` (`TTL`) | `2.921 s` (`103.85 MB`) | `1.298 s` (`76.66 MB`) | **`2.25x` faster load, `1.35x` less memory** |
| Fresh `using HC + NAG` (`TTL`) | `2.921 s` (`103.85 MB`) | `1.191 s` (`72.84 MB`) | **`2.45x` faster load, `1.43x` less memory** |
| Fresh `using HC + Cert + NAG` (`TTL`) | `2.921 s` (`103.85 MB`) | `1.471 s` (`83.77 MB`) | **`1.99x` faster load, `1.24x` less memory** |

---

## 2. Cold First-Use Latency (`TTFX`, Fresh Process `-t 1`)

| Workload | v2 TTL (s) | v3 TTL (s) | v2 TTFX (s) | v3 TTFX (s) | TTFX Speedup | Total Cold (`TTL + TTFX`) Speedup | Sols (v2 / v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `build_katsura6` | 2.704 | 1.318 | 3.084 | 0.232 | **13.28x** | **3.73x** (`5.79 s` vs `1.55 s`) | 1 / 1 |
| `total_degree_katsura5` | 1.838 | 1.282 | 17.873 | 0.267 | **66.99x** | **12.72x** (`19.71 s` vs `1.55 s`) | 32 / 32 |
| `polyhedral_cyclic5` | 2.804 | 1.309 | 30.597 | 0.402 | **76.05x** | **19.52x** (`33.40 s` vs `1.71 s`) | 70 / 70 |
| `parameter_katsura4` | 2.807 | 1.338 | 26.651 | 0.330 | **80.73x** | **17.65x** (`29.46 s` vs `1.67 s`) | 16 / 16 |
| `monodromy_katsura3` | 2.797 | 1.292 | 25.116 | 0.533 | **47.10x** | **15.29x** (`27.91 s` vs `1.83 s`) | 8 / 8 |
| `overdetermined_4x3` | 2.818 | 1.317 | 19.098 | 0.249 | **76.69x** | **13.99x** (`21.92 s` vs `1.57 s`) | 2 / 2 |
| `singular_griewank_osborne` | 2.775 | 1.287 | 17.793 | 0.190 | **93.69x** | **13.93x** (`20.57 s` vs `1.48 s`) | 0 / 0 |
| `certify_katsura4` | 2.823 | 1.830 | 27.326 | 1.085 | **25.20x** | **10.34x** (`30.15 s` vs `2.91 s`) | 16 / 16 |
| `witness_set_quartic` | 2.640 | 1.456 | 40.204 | 0.331 | **121.36x** | **23.97x** (`42.84 s` vs `1.79 s`) | 4 / 4 |
| `membership_sphere` | 2.796 | 1.701 | 45.880 | 0.280 | **163.83x** | **24.57x** (`48.68 s` vs `1.98 s`) | 1 / 1 |

> [!NOTE]
> The 45-minute SGE job wall limit expired before the final two cold NAG TTFX cases (`regeneration_sphere_plane` and `nid_sphere_plane`). On local Julia `1.13.5` measurements, cold `regeneration_sphere_plane` segfaults inside v2's `libsymengine.so` while v3 completes in `0.068 s`, and cold `nid_sphere_plane` runs `428.4x` faster in v3 (`0.071 s` vs `30.337 s`).

---

## 3. Multithreaded Steady-State (`-t 6`, Out-of-the-Box Defaults: v2 `:mixed` vs v3 `INTERPRETED`): `25 / 25` Clean Sweep

| Workload | v2 min (ms) | v3 min (ms) | Speedup | v2 mem | v3 mem | Mem ratio | Steps (v2 / v3) | Sols (v2 / v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `build_katsura6` | 2.78 | 0.62 | **4.47x** | 819.2 KB | 770.5 KB | 1.06x | - / - | 1 / 1 |
| `build_cyclic7` | 4.61 | 1.00 | **4.61x** | 1.32 MB | 1.06 MB | 1.24x | - / - | 1 / 1 |
| `total_degree_katsura4` | 3.55 | 0.55 | **6.45x** | 1.12 MB | 241.1 KB | 4.75x | 759 / 798 | 16 / 16 |
| `total_degree_katsura5` | 5.00 | 1.32 | **3.80x** | 1.43 MB | 306.5 KB | 4.77x | 1572 / 1847 | 32 / 32 |
| `total_degree_katsura6` | 8.24 | 3.63 | **2.27x** | 1.74 MB | 397.5 KB | 4.49x | 3666 / 4504 | 64 / 64 |
| `total_degree_katsura7` | 15.07 | 9.70 | **1.55x** | 2.11 MB | 555.9 KB | 3.88x | 8594 / 10183 | 128 / 128 |
| `multi_homog_biquadratic` | 3.45 | 0.74 | **4.64x** | 1.24 MB | 571.8 KB | 2.22x | 563 / 663 | 5 / 5 |
| `polyhedral_cyclic5` | 7.84 | 2.72 | **2.88x** | 1.69 MB | 581.1 KB | 2.98x | 4558 / 3890 | 70 / 70 |
| `polyhedral_cyclic6` | 19.74 | 9.44 | **2.09x** | 2.79 MB | 882.0 KB | 3.24x | 13182 / 10977 | 156 / 156 |
| `polyhedral_cyclic7` | 104.59 | 94.88 | **1.10x** | 4.80 MB | 2.49 MB | 1.93x | 78544 / 87361 | 924 / 924 |
| `parameter_katsura4` | 2.29 | 0.27 | **8.60x** | 829.0 KB | 204.3 KB | 4.06x | 238 / 255 | 16 / 16 |
| `parameter_katsura5` | 3.23 | 0.51 | **6.35x** | 1.06 MB | 263.6 KB | 4.10x | 602 / 658 | 32 / 32 |
| `parameter_katsura6` | 4.15 | 0.85 | **4.89x** | 1.29 MB | 350.5 KB | 3.76x | 857 / 994 | 64 / 64 |
| `monodromy_katsura3` | 4.16 | 0.73 | **5.73x** | 2.07 MB | 188.4 KB | 11.25x | 32 / 32 | 8 / 8 |
| `monodromy_katsura4` | 6.01 | 2.39 | **2.51x** | 2.39 MB | 309.9 KB | 7.91x | 64 / 64 | 16 / 16 |
| `overdetermined_4x3` | 1.82 | 0.58 | **3.12x** | 750.2 KB | 173.0 KB | 4.34x | 173 / 189 | 2 / 2 |
| `singular_griewank_osborne` | 1.50 | 0.22 | **6.75x** | 562.6 KB | 133.4 KB | 4.22x | 280 / 345 | 0 / 0 |
| `certify_katsura4` | 3.71 | 0.19 | **19.60x** | 1.30 MB | 168.4 KB | 7.92x | - / - | 16 / 16 |
| `certify_katsura6` | 6.72 | 0.79 | **8.52x** | 2.91 MB | 375.4 KB | 7.93x | - / - | 64 / 64 |
| `witness_set_quartic` | 2.61 | 0.18 | **14.19x** | 929.0 KB | 138.9 KB | 6.69x | - / - | 4 / 4 |
| `move_slice_quartic` | 0.76 | 0.28 | **2.66x** | 404.4 KB | 192.4 KB | 2.10x | - / - | 4 / 4 |
| `membership_sphere` | 0.92 | 0.10 | **9.50x** | 596.7 KB | 78.9 KB | 7.56x | - / - | 1 / 1 |
| `trace_test_quartic` | 1.49 | 0.27 | **5.42x** | 826.0 KB | 171.8 KB | 4.81x | - / - | 1 / 1 |
| `regeneration_sphere_plane` | 15.85 | 2.92 | **5.42x** | 6.26 MB | 2.36 MB | 2.65x | - / - | 3 / 3 |
| `nid_sphere_plane` | 24.83 | 5.98 | **4.15x** | 14.80 MB | 4.27 MB | 3.47x | - / - | 2 / 2 |

---

## 4. Serial Steady-State (`-t 1`, Out-of-the-Box Defaults: v2 `:mixed` vs v3 `INTERPRETED`): `25 / 25` Clean Sweep

| Workload | v2 min (ms) | v3 min (ms) | Speedup | v2 mem | v3 mem | Mem ratio | Steps (v2 / v3) | Sols (v2 / v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `build_katsura6` | 2.79 | 0.63 | **4.45x** | 819.2 KB | 770.5 KB | 1.06x | - / - | 1 / 1 |
| `build_cyclic7` | 4.61 | 1.01 | **4.58x** | 1.32 MB | 1.06 MB | 1.24x | - / - | 1 / 1 |
| `total_degree_katsura4` | 5.05 | 2.29 | **2.21x** | 695.0 KB | 89.4 KB | 7.77x | 759 / 798 | 16 / 16 |
| `total_degree_katsura5` | 9.89 | 6.45 | **1.53x** | 942.7 KB | 122.8 KB | 7.68x | 1572 / 1847 | 32 / 32 |
| `total_degree_katsura6` | 23.38 | 19.03 | **1.23x** | 1.19 MB | 186.0 KB | 6.54x | 3666 / 4504 | 64 / 64 |
| `total_degree_katsura7` | 56.47 | 52.82 | **1.07x** | 1.51 MB | 306.1 KB | 5.04x | 8594 / 10183 | 128 / 128 |
| `multi_homog_biquadratic` | 4.05 | 2.03 | **2.00x** | 821.5 KB | 423.5 KB | 1.94x | 563 / 663 | 5 / 5 |
| `polyhedral_cyclic5` | 21.41 | 12.47 | **1.72x** | 1.12 MB | 257.8 KB | 4.47x | 4558 / 3890 | 70 / 70 |
| `polyhedral_cyclic6` | 74.08 | 47.41 | **1.56x** | 1.91 MB | 468.4 KB | 4.17x | 13182 / 10977 | 156 / 156 |
| `polyhedral_cyclic7` | 530.61 | 508.33 | **1.04x** | 3.51 MB | 1.98 MB | 1.77x | 78544 / 87361 | 924 / 924 |
| `parameter_katsura4` | 2.47 | 0.68 | **3.65x** | 461.2 KB | 59.1 KB | 7.80x | 238 / 255 | 16 / 16 |
| `parameter_katsura5` | 4.48 | 2.11 | **2.12x** | 651.4 KB | 89.6 KB | 7.27x | 602 / 658 | 32 / 32 |
| `parameter_katsura6` | 6.92 | 4.10 | **1.69x** | 859.2 KB | 150.4 KB | 5.71x | 857 / 994 | 64 / 64 |
| `monodromy_katsura3` | 5.35 | 1.14 | **4.68x** | 1.74 MB | 93.0 KB | 19.13x | 32 / 32 | 8 / 8 |
| `monodromy_katsura4` | 8.74 | 5.73 | **1.53x** | 2.02 MB | 130.1 KB | 15.93x | 64 / 64 | 16 / 16 |
| `overdetermined_4x3` | 1.44 | 1.23 | **1.16x** | 320.3 KB | 68.4 KB | 4.69x | 173 / 189 | 2 / 2 |
| `singular_griewank_osborne` | 1.30 | 0.57 | **2.27x** | 222.1 KB | 52.3 KB | 4.24x | 280 / 345 | 0 / 0 |
| `certify_katsura4` | 3.24 | 0.33 | **9.79x** | 969.2 KB | 64.1 KB | 15.11x | - / - | 16 / 16 |
| `certify_katsura6` | 7.38 | 2.56 | **2.89x** | 2.33 MB | 225.3 KB | 10.61x | - / - | 64 / 64 |
| `witness_set_quartic` | 2.23 | 0.38 | **5.81x** | 509.4 KB | 79.1 KB | 6.44x | - / - | 4 / 4 |
| `move_slice_quartic` | 0.41 | 0.31 | **1.32x** | 110.3 KB | 71.9 KB | 1.54x | - / - | 4 / 4 |
| `membership_sphere` | 0.14 | 0.09 | **1.48x** | 191.1 KB | 78.9 KB | 2.42x | - / - | 1 / 1 |
| `trace_test_quartic` | 0.36 | 0.24 | **1.51x** | 237.8 KB | 45.7 KB | 5.20x | - / - | 1 / 1 |
| `regeneration_sphere_plane` | 12.38 | 2.96 | **4.18x** | 3.47 MB | 2.05 MB | 1.69x | - / - | 3 / 3 |
| `nid_sphere_plane` | 17.07 | 5.14 | **3.32x** | 11.12 MB | 3.47 MB | 3.20x | - / - | 2 / 2 |

---

## 5. Apples-to-Apples Backend Comparisons (`-t 1`)

### 5.1 Interpreted Mode (`v2 :none` vs `v3 CompileMode.INTERPRETED`): `8 / 8` Clean Sweep

| Workload | v2 min (ms) | v3 min (ms) | Speedup | v2 mem | v3 mem | Mem ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_katsura5` | 12.08 | 6.57 | **1.84x** | 874.7 KB | 122.8 KB | 7.12x |
| `total_degree_katsura6` | 29.89 | 19.07 | **1.57x** | 1.11 MB | 186.0 KB | 6.09x |
| `total_degree_katsura7` | 75.21 | 52.66 | **1.43x** | 1.41 MB | 306.1 KB | 4.71x |
| `polyhedral_cyclic6` | 90.19 | 47.47 | **1.90x** | 1.79 MB | 468.4 KB | 3.92x |
| `polyhedral_cyclic7` | 681.46 | 506.21 | **1.35x** | 3.35 MB | 1.98 MB | 1.70x |
| `parameter_katsura5` | 4.87 | 2.11 | **2.31x** | 599.9 KB | 89.6 KB | 6.69x |
| `parameter_katsura6` | 7.83 | 4.12 | **1.90x** | 794.2 KB | 150.4 KB | 5.28x |
| `monodromy_katsura4` | 9.62 | 5.74 | **1.68x** | 1.95 MB | 130.1 KB | 15.33x |

### 5.2 Mixed Compiled Mode (`v2 :mixed` vs `v3 CompileMode.COMPILED`): `8 / 8` Clean Sweep

| Workload | v2 min (ms) | v3 min (ms) | Speedup | v2 mem | v3 mem | Mem ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_katsura5` | 9.81 | 5.50 | **1.78x** | 942.7 KB | 119.8 KB | 7.87x |
| `total_degree_katsura6` | 23.44 | 16.41 | **1.43x** | 1.19 MB | 182.4 KB | 6.67x |
| `total_degree_katsura7` | 56.44 | 45.00 | **1.25x** | 1.51 MB | 301.6 KB | 5.12x |
| `polyhedral_cyclic6` | 72.65 | 41.66 | **1.74x** | 1.91 MB | 461.4 KB | 4.24x |
| `polyhedral_cyclic7` | 529.32 | 459.99 | **1.15x** | 3.51 MB | 1.97 MB | 1.78x |
| `parameter_katsura5` | 4.47 | 1.80 | **2.48x** | 651.4 KB | 88.0 KB | 7.41x |
| `parameter_katsura6` | 6.96 | 3.51 | **1.99x** | 859.2 KB | 148.3 KB | 5.79x |
| `monodromy_katsura4` | 8.71 | 4.88 | **1.78x** | 2.02 MB | 128.9 KB | 16.09x |

### 5.3 Full Compiled Mode (`v2 :all` vs `v3 CompileMode.COMPILED_ALL`): `8 / 8` Clean Sweep

| Workload | v2 min (ms) | v3 min (ms) | Speedup | v2 mem | v3 mem | Mem ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `total_degree_katsura5` | 6.71 | 5.21 | **1.29x** | 214.0 KB | 114.4 KB | 1.87x |
| `total_degree_katsura6` | 18.13 | 15.50 | **1.17x** | 285.7 KB | 175.9 KB | 1.62x |
| `total_degree_katsura7` | 46.85 | 43.06 | **1.09x** | 397.1 KB | 293.4 KB | 1.35x |
| `polyhedral_cyclic6` | 62.77 | 43.63 | **1.44x** | 604.5 KB | 464.1 KB | 1.30x |
| `polyhedral_cyclic7` | 482.04 | 447.53 | **1.08x** | 1.49 MB | 1.97 MB | 0.76x |
| `parameter_katsura5` | 2.30 | 1.62 | **1.42x** | 94.1 KB | 88.0 KB | 1.07x |
| `parameter_katsura6` | 3.81 | 3.19 | **1.19x** | 132.4 KB | 148.3 KB | 0.89x |
| `monodromy_katsura4` | 5.15 | 4.27 | **1.21x** | 1.26 MB | 128.9 KB | 10.02x |

---

## 6. Additional Round-6 Improvements Landed After This Sweep (`936a3135..84c7d513`)

Following the `pc@gabor` sweep, five additional targeted optimizations were landed, independently reviewed, verified against all static/StrictMode/JET/allocation gates, and pushed to PR `#328` (`84c7d513`):

1. **NAG & NID trace precheck, cached `PointTraces`, and degree-1 fast path** (`2a316d4b`): `-38%` median time / `-34%` memory on `nid_sphere_plane`, `-63%` time / `-80%` memory on `nid_circle_cubic`.
2. **Type-stable multithreaded `MixedSubdivisions` startup** (`7fa64ec2`): `1.92x` to `2.26x` faster multithreaded mixed-cell / mixed-volume computation with bit-for-bit `SerialExecutor`/`ThreadedExecutor` determinism.
3. **Split real/imaginary SIMD Householder QR for rectangular systems** (`7c18ae63`): `1.11x` to `1.39x` faster QR `factorize!`, `1.14x` to `1.91x` faster `ldiv!`, `1.17x` faster direct overdetermined tracking.
4. **Newton corrector `unchanged` residual caching and endgame step-count fixes** (`36d23e2a`): `-12.6%` endgame steps on `polyhedral_cyclic7` (`-1,289` steps) and `-11.7%` total steps on `parameter_katsura6`.
5. **SLP precompile & `COMPILED_ALL` codegen memory reduction** (`79b97e35`): `-14.1%` total precompile time, `-36%` SLP pkgimage size, and `3.0x` less memory / `4.1x` faster `COMPILED_ALL` lowering on `polyhedral_cyclic7` (`1.92x` less memory on `parameter_katsura6`).
