# AGENTS.md: HomotopyContinuation.jl

HomotopyContinuation.jl is a numerical homotopy-continuation package with a focus on robust solver semantics, high performance and low first-use latency, and a small readable codebase with a clean public API.

## Engineering principles

Assume the package starts today with every real requirement known, decide what the code should ideally look like, and converge on it by small verified steps.

- One implementation per meaning and responsibility. No parallel implementations, duplicated logic, temporary patches or compatibility layers. Serial, threaded and distributed execution drive the same core.
- Hide complexity behind a small stable interface. No forwarding layers, no wrappers that only rename, no abstraction that leaks what it wraps.
- Each layer has one responsibility and dependencies point one way: DoubleDoubles, StraightLinePrograms, primitives, core, tracking, solving. No cycles, no cross-layer access, no shared mutable state. The companion packages (`HomotopyContinuationCertification`, `NumericalAlgebraicGeometry`, `SagbiHomotopy`) and the extensions use the public interface.
- Changing one concept touches one logical place. A change that forces synchronised edits across unrelated files is a design defect to fix first.
- Do not over-abstract, move code without value, trade readability for line count, or merge concepts with different meanings for the sake of uniformity.

## Design rules

- Predictor, corrector, evaluation, linear algebra and endgame are concrete, unboxed, directly dispatched and allocation-free.
- Keyword processing and input normalization happen at the API boundary, never inside the loop.
- Runtime dispatch is accepted only at the call sites in `test/quality/exemptions.jl`, each with its reason. Fix a new dispatch rather than adding an entry, and remove entries as their causes are fixed.

## API rules

- **Breaking changes are free for now.** Version 3 has no release. Any change to the public API that improves it is allowed: rename, remove or reshape without deprecation, alias or compatibility layer, and migrate every caller in the same change.
- **Export only what a user types.** A name is exported when a user needs it to set up, run or read a computation.
- **`public` marks the extension interface.** A non-exported name that users, companion packages (`HomotopyContinuationCertification`, `NumericalAlgebraicGeometry`, `SagbiHomotopy`), or extensions may rely on is declared `public`. Everything else is internal and may change.
- **Names come from the mathematics.** Use the vocabulary of the literature (path, start system, endgame, winding number, witness set, monodromy, certificate). One verb has one meaning across all types, and one concept has one spelling.
- **Uniform construction.** Types of one kind are built the same way and read the same way. Numbers that tune a call are keywords, not positions. A keyword is declared once.
- **No parallel arguments.** A value that belongs to an object is a field of that object, not an entry in a second collection that must stay aligned.
- Public defaults make the common path obvious.
- Every exported or public name has a docstring that states its contract, attached directly to its definition. Internal names have none.
- Progress display, `show` methods and warnings at the API boundary are user-facing features. Numerical kernels do not print or log.

## Coding rules

- **No `nothing` or `missing` as data.** Model absence with explicit state: an empty collection, a count, an enum, or a separate type selected by dispatch.
- **No `Union` in fields, element types or return types.** A `Union` in a method signature is allowed only as shorthand for a small closed set of package types that share the method body.
- **Enums and types, not symbols.** Use scoped `EnumX` enums for finite semantic state and types for behaviour. Never use `Symbol` or `String` values for options or control flow. Keep `Val` internal and bounded (except the bounded `Val(K)` predictor order `K ∈ 1:3` in `public taylor!`).
- **Struct fields are concrete.** Parameterise instead of using abstract, `Any` or `Function` fields; no abstract-element containers.
- A return annotation states a contract. Do not use annotations or assertions to hide an upstream inference defect; fix the source.
- Use `@inbounds` only with a clear bounds argument; prefer `eachindex`. Use `@views` for non-copying slices and follow column-major access.
- Preallocate and mutate in hot numerical loops.
- Optimise measured end-to-end behaviour, not isolated compiler aesthetics. Runtime, allocations, first-use latency, compiled code size and numerical work all matter. Measure allocations and type stability; never guess.
- Use explicit imports or qualified module access.
- Do not add wrapper layers or macros merely to reduce line count.
- **Comments only where the code cannot say it.** A comment states a numerical or architectural reason that the code cannot show, never what the code does and never development history. Code that needs a comment to be followed is renamed or restructured instead.
- Format with Runic.

## Tests and gates

- Tests do not depend on the Julia version: no hard-coded step counts, and thresholds come from a reference run or a property.
- A new public feature is added to the shared workloads in `workloads/` (and `lib/HomotopyContinuationCertification/workloads.jl`, `lib/NumericalAlgebraicGeometry/workloads.jl`, `lib/SagbiHomotopy/workloads.jl` for companion packages), so that first-use latency, inference, allocation and JET checks cover it without further work.
- The static contracts live in `test/quality/` (and `<pkg>/test/quality/` for `lib/` packages), one file per kind of check, outside the ordinary suite: `aqua`, `jet`, `explicit_imports`, `concrete_types`, `inference`, `allocations`, `budgets`, `invalidations`, and StraightLinePrograms' `instruction_count`, plus the StrictMode proofs in `test/quality/strict_mode/`. Do not weaken one analyzer because another covers a nearby property.
- **Continuous integration is the final gate, not the feedback loop.** Locally, run only the affected test files and a quick benchmark of the code that changed, never the complete suites or the gates.
- **A test or a benchmark exists because an issue or a feature requires it.** Do not add one for its own sake. A fix carries the test that fails before it, a feature the test of its contract, and a benchmark is added only when a performance claim or a budget needs it.
- Ordinary tests use public API only; white-box unit tests of internal mathematical primitives live in `test/internal/`.

## Development workflow

```sh
make test           # core + subpackages
make test-dd        # DoubleDoubles only
make test-slp       # StraightLinePrograms only
make test-cert      # certification only
make test-nag       # numerical algebraic geometry only
make test-sagbi     # SAGBI homotopy only
make jet            # JET package and workload analysis
make invalidations  # load-time method invalidation ceiling
make budgets        # retargeting and iterator allocation budgets
make test-extensive # long reference solves
make benchmark      # runtime benchmarks
make ttfx           # fresh-process first-use workloads
make format         # Runic
make deps           # instantiate development environments
make update         # update development environments
```

A file under `test/quality/` runs as `julia --project=test test/quality/<file>.jl`; the StrictMode proof uses `--project=test/quality/strict_mode`.

## Git policy

Agents may create commits, push branches, open pull requests, and close pull requests when useful for completing requested work. **Never merge a pull request unless the user explicitly authorizes that specific merge.** Keep commits scoped and reviewable and report exact branch, commit and PR state after mutations. No agent attribution in commits, PRs, issues or changelogs.

Green CI is necessary, not sufficient. Before proposing a PR for merge:

- restate the goal it serves;
- account for every scope item and acceptance criterion as done, already satisfied, deliberately retained or explicitly deferred, and give every deferred item an owning issue;
- search for residual instances of the problem instead of stopping after the first local fix;
- record why any retained wrapper, boundary or duplicate-looking path is intentional;
- check that the diff serves the goal without unrelated churn;
- have a change that alters numerical behavior reviewed independently before it is pushed.
