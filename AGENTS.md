# AGENTS.md: HomotopyContinuation.jl

HomotopyContinuation.jl is a numerical homotopy-continuation package. Priorities, in order: numerical correctness and robust solver semantics, high steady-state performance, bounded compilation and low first-use latency, and a small readable codebase with a clean public API.

This file states rules, not a map. Where things live is read from the repository; the roadmap and the reasons behind decisions are in the issues.

## Engineering principles

Assume the package starts today with every real requirement known, decide what the code should ideally look like, and converge on it by small verified steps.

- **Single source of truth.** Every definition, parameter, piece of state and standard has one authoritative place. State has one owner and is written only through that owner's functions.
- **One canonical implementation.** One implementation per meaning and responsibility. No parallel implementations, duplicated logic, temporary patches or compatibility layers. Serial, threaded and distributed execution drive the same core.
- **Deep modules.** Hide complexity behind a small stable interface. No forwarding layers, no wrappers that only rename, no abstraction that leaks what it wraps.
- **High cohesion, low coupling.** Each layer has one responsibility and dependencies point one way: DoubleDoubles, StraightLinePrograms, primitives, core, tracking, solving. No cycles, no cross-layer access, no shared mutable state. The companion packages (`HomotopyContinuationCertification`, `NumericalAlgebraicGeometry`, `SagbiHomotopy`) and the extensions use the public interface.
- **Locality of change.** Changing one concept touches one logical place. A change that forces synchronised edits across unrelated files is a design defect to fix first.
- **Deletion over accumulation.** When a new standard lands, migrate every caller and delete the old one in the same change. Old and new never coexist, and breaking changes need no deprecation.
- **Enforced by machine.** A standard worth keeping is checked by the type system or a gate, so that removed disorder cannot return.
- **Deletion test.** For every abstraction: if it were deleted, would complexity disappear or spread to its callers? Keep it only in the second case.

Do not over-abstract, move code without value, trade readability for line count, or merge concepts with different meanings for the sake of uniformity.

## Numerical rules

- Numerical correctness outranks speed and tidiness.
- A non-finite quantity is never a success. Every comparison with NaN is false, so a test that accepts on `<` must reject NaN and Inf explicitly, and a reduction must propagate NaN.
- Use `@fastmath` only where NaN, Inf and signed zeros are handled deliberately, and never in interval or certification code.
- Interval code is rigorous on every platform: each endpoint comes from one correctly rounded operation followed by outward widening. A multiply-add is `fma`, never a product and a sum.
- Serial, threaded and distributed runs of one seeded problem admit the same solutions and stop for the same reason.
- Every random draw takes the seeded generator of its algorithm. The global generator is never used in package code.
- A numerical change carries its own argument and a test that fails before it. Version 2 is evidence of intent, not proof of correctness.
- A fix on the tracking path states its measured cost.

## Design rules

- **Problem data stays data.** User-system identity, dimensions, path counts, coefficients, tolerances and seeds are runtime values, never unbounded type parameters. Bounded package-owned algorithmic choices may be specialized when measurement justifies it.
- **The tracking path is static.** Predictor, corrector, evaluation, linear algebra and endgame are concrete, unboxed, directly dispatched and allocation-free where their contract requires it. Keyword processing and input normalization happen at the API boundary, never inside the loop.
- **Erased boundaries are narrow and listed.** Runtime dispatch is accepted only at the call sites in `test/quality/exemptions.jl`, each with its reason. Fix a new dispatch rather than adding an entry, and remove entries as their causes are fixed.
- **Runtime-sized buffers are `FSVec{T}` and `FSMat{T}`.** System dimensions are never encoded in a type.
- **Buffers have one owner.** Mutable buffers belong to one worker, task or process. Share only immutable setup products.
- **Errors at the boundary.** Invalid input throws an `ArgumentError` where it enters. Code inside the loop does not throw for conditions the boundary can rule out.
- Do not specialize tracking or solver infrastructure on user symbolic types or generated function identity.

## API rules

- **Breaking changes are free for now.** Version 3 has no release. Any change to the public API that improves it is allowed: rename, remove or reshape without deprecation, alias or compatibility layer, and migrate every caller in the same change.
- **Export only what a user types.** A name is exported when a user needs it to set up, run or read a computation. Abstract types, helpers, planning and compiler types are not exported.
- **`public` marks the extension interface.** A non-exported name that users, companion packages (`HomotopyContinuationCertification`, `NumericalAlgebraicGeometry`, `SagbiHomotopy`), or extensions may rely on is declared `public`. Everything else is internal and may change.
- No leading underscore as a substitute for API design.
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
- Prefer concrete internal signatures. Use abstract collection types at public and extension boundaries.
- A return annotation states a contract. Do not use annotations or assertions to hide an upstream inference defect; fix the source.
- Use `@inbounds` only with a clear bounds argument; prefer `eachindex`. Use `@views` for non-copying slices and follow column-major access.
- Preallocate and mutate in hot numerical loops.
- Optimise measured end-to-end behaviour, not isolated compiler aesthetics. Runtime, allocations, first-use latency, compiled code size and numerical work all matter. Measure allocations and type stability; never guess.
- Use explicit imports or qualified module access.
- Do not add wrapper layers or macros merely to reduce line count.
- **Comments only where the code cannot say it.** A comment states a numerical or architectural reason that the code cannot show, never what the code does and never development history. Code that needs a comment to be followed is renamed or restructured instead.
- Format with Runic.

## Tests and gates

- The ordinary suite is the one test suite: every numerical and behavioural test lives there and uses the public API alone, exported names plus names declared `public`, and no field of a package struct. A primitive worth testing directly gets a `public` declaration rather than a private test.
- Tests run through ParallelTestRunner. Each test file is self-contained, carries no `_test` suffix, and sits in a folder that mirrors `src/`, or in `scenarios/` or `extensions/`. Shared systems live in `test/helpers/`; long reference solves live in `test/extensive/`. A slow file is split along its testsets.
- Tests do not depend on the Julia version: no hard-coded step counts, and thresholds come from a reference run or a property.
- A new public feature is added to the shared workloads in `workloads/` (and `lib/HomotopyContinuationCertification/workloads.jl`, `lib/NumericalAlgebraicGeometry/workloads.jl`, `lib/SagbiHomotopy/workloads.jl` for companion packages), so that first-use latency, inference, allocation and JET checks cover it without further work.
- The static contracts live in `test/quality/` (and `<pkg>/test/quality/` for `lib/` packages), one file per kind of check, outside the ordinary suite: `aqua`, `jet`, `explicit_imports`, `concrete_types`, `inference`, `allocations`, `budgets`, `invalidations`, and StraightLinePrograms' `instruction_count`, plus the StrictMode proofs in `test/quality/strict_mode/`. Do not weaken one analyzer because another covers a nearby property.
- **A gate exists only where a maintained package performs the check**, and only when no other gate proves the same property. A rule that no package checks is a review rule, not a hand-written source walk.
- **Continuous integration is the final gate, not the feedback loop.** Locally, run only the affected test files and a quick benchmark of the code that changed, never the complete suites or the gates. After a push, do not wait for the remote run to report back: carry on with the next piece of work, and diagnose a failure from its log when one appears.
- **A test or a benchmark exists because an issue or a feature requires it.** Do not add one for its own sake. A fix carries the test that fails before it, a feature the test of its contract, and a benchmark is added only when a performance claim or a budget needs it.
- Live comparisons between versions 2 and 3 run in isolated environments and processes, because both have the same package name and UUID.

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

An umbrella issue implemented by several PRs is complete only when its acceptance criteria have explicit completion accounting.
