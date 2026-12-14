JULIA ?= julia

# `| tee` returns tee's status, which would hide a failing suite; the test
# recipes below need bash's pipefail for the suite to remain a real gate.
SHELL := /bin/bash

CORE := lib/HomotopyContinuationCore
POLY := lib/PolyhedralHomotopy
MONO := lib/MonodromyHomotopy
CERT := lib/HomotopyContinuationCertification
NAG := lib/NumericalAlgebraicGeometry
SAGBI := lib/SagbiHomotopy
SLP := lib/StraightLinePrograms
DNK := lib/DenseNumericKernels
DD := lib/DoubleDoubles

TEST_LOG ?= test-run.log
CORE_LOG ?= test-core.log
POLY_LOG ?= test-poly.log
MONO_LOG ?= test-mono.log
CERT_LOG ?= test-cert.log
NAG_LOG ?= test-nag.log
SAGBI_LOG ?= test-sagbi.log
SLP_LOG ?= test-slp.log
DNK_LOG ?= test-dnk.log
DD_LOG ?= test-dd.log
EXTENSIVE_LOG ?= test-extensive.log

.PHONY: test test-serial test-dd test-dnk test-slp test-core test-poly test-mono test-cert test-nag test-sagbi test-extensive jet invalidations budgets benchmark ttfx format deps update help

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-24s\033[0m %s\n", $$1, $$2}'

JOBS ?= 10

test: ## Run all tests in parallel + the subpackages (full log: test-run.log)
	set -o pipefail; $(JULIA) --project=test test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(TEST_LOG)
	$(MAKE) test-dd
	$(MAKE) test-dnk
	$(MAKE) test-slp
	$(MAKE) test-core
	$(MAKE) test-poly
	$(MAKE) test-mono
	$(MAKE) test-cert
	$(MAKE) test-nag
	$(MAKE) test-sagbi

test-dd: ## Run the DoubleDoubles subpackage test suite (log: test-dd.log)
	set -o pipefail; $(JULIA) --project=$(DD)/test $(DD)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(DD_LOG)

test-dnk: ## Run the DenseNumericKernels subpackage test suite (log: test-dnk.log)
	set -o pipefail; $(JULIA) --project=$(DNK)/test $(DNK)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(DNK_LOG)

test-slp: ## Run the StraightLinePrograms subpackage test suite (log: test-slp.log)
	set -o pipefail; $(JULIA) --project=$(SLP)/test $(SLP)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(SLP_LOG)

test-core: ## Run the HomotopyContinuationCore subpackage test suite (log: test-core.log)
	set -o pipefail; $(JULIA) --project=$(CORE)/test $(CORE)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(CORE_LOG)

test-poly: ## Run the PolyhedralHomotopy subpackage test suite (log: test-poly.log)
	set -o pipefail; $(JULIA) --project=$(POLY)/test $(POLY)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(POLY_LOG)

test-mono: ## Run the MonodromyHomotopy subpackage test suite (log: test-mono.log)
	set -o pipefail; $(JULIA) --project=$(MONO)/test $(MONO)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(MONO_LOG)

test-cert: ## Run the certification subpackage test suite (log: test-cert.log)
	set -o pipefail; $(JULIA) --project=$(CERT)/test $(CERT)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(CERT_LOG)

test-nag: ## Run the NumericalAlgebraicGeometry subpackage test suite (log: test-nag.log)
	set -o pipefail; $(JULIA) --project=$(NAG)/test $(NAG)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(NAG_LOG)

test-sagbi: ## Run the SagbiHomotopy subpackage test suite (log: test-sagbi.log)
	set -o pipefail; $(JULIA) --project=$(SAGBI)/test $(SAGBI)/test/runtests.jl --jobs=$(JOBS) 2>&1 | tee $(SAGBI_LOG)

test-extensive: ## Run long reference solves outside the default suite (log: test-extensive.log)
	set -o pipefail; $(JULIA) --project=test/extensive -t auto test/extensive/runtests.jl 2>&1 | tee $(EXTENSIVE_LOG)

test-serial: ## Run core + subpackage suites serially for debugging
	set -o pipefail; $(JULIA) --project=test test/runtests.jl --jobs=1 2>&1 | tee $(TEST_LOG)
	set -o pipefail; $(JULIA) --project=$(DD)/test $(DD)/test/runtests.jl --jobs=1 2>&1 | tee $(DD_LOG)
	set -o pipefail; $(JULIA) --project=$(DNK)/test $(DNK)/test/runtests.jl --jobs=1 2>&1 | tee $(DNK_LOG)
	set -o pipefail; $(JULIA) --project=$(SLP)/test $(SLP)/test/runtests.jl --jobs=1 2>&1 | tee $(SLP_LOG)
	set -o pipefail; $(JULIA) --project=$(CORE)/test $(CORE)/test/runtests.jl --jobs=1 2>&1 | tee $(CORE_LOG)
	set -o pipefail; $(JULIA) --project=$(POLY)/test $(POLY)/test/runtests.jl --jobs=1 2>&1 | tee $(POLY_LOG)
	set -o pipefail; $(JULIA) --project=$(MONO)/test $(MONO)/test/runtests.jl --jobs=1 2>&1 | tee $(MONO_LOG)
	set -o pipefail; $(JULIA) --project=$(CERT)/test $(CERT)/test/runtests.jl --jobs=1 2>&1 | tee $(CERT_LOG)
	set -o pipefail; $(JULIA) --project=$(NAG)/test $(NAG)/test/runtests.jl --jobs=1 2>&1 | tee $(NAG_LOG)
	set -o pipefail; $(JULIA) --project=$(SAGBI)/test $(SAGBI)/test/runtests.jl --jobs=1 2>&1 | tee $(SAGBI_LOG)

jet: ## Run JET package and workload analysis in the test environment
	$(JULIA) --project=test -e 'using Pkg; Pkg.develop(PackageSpec(path=".")); Pkg.instantiate()'
	$(JULIA) --project=test test/quality/jet.jl

invalidations: ## Run load-time method invalidation ceiling check
	$(JULIA) --project=test test/quality/invalidations.jl

budgets: ## Run retargeting, sweep-step, and ResultIterator allocation budgets
	$(JULIA) --project=test test/quality/budgets.jl

benchmark: ## Run runtime benchmarks
	$(JULIA) --project=benchmark benchmark/runtime/runbenchmarks.jl

ttfx: ## Measure first-call latency per workload in fresh Julia sessions
	$(JULIA) --project=benchmark benchmark/ttfx/runttfx.jl $(WORKLOADS)

format: ## Format Julia sources, tests, benchmarks, and quality scripts with Runic
	runic --inplace src/ ext/ test/ benchmark/ workloads/ $(DD)/src/ $(DD)/test/ $(DNK)/src/ $(DNK)/test/ $(SLP)/src/ $(SLP)/test/ $(CORE)/src/ $(CORE)/ext/ $(CORE)/test/ $(POLY)/src/ $(POLY)/test/ $(MONO)/src/ $(MONO)/test/ $(CERT)/src/ $(CERT)/ext/ $(CERT)/test/ $(CERT)/workloads.jl $(NAG)/src/ $(NAG)/test/ $(NAG)/workloads.jl $(SAGBI)/src/ $(SAGBI)/test/ $(SAGBI)/workloads.jl

deps: ## Instantiate all development environments
	$(JULIA) --project -e 'using Pkg; Pkg.instantiate()'
	$(JULIA) --project=$(DD)/test -e 'using Pkg; Pkg.develop(path="$(DD)"); Pkg.instantiate()'
	$(JULIA) --project=$(DNK)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)")]); Pkg.instantiate()'
	$(JULIA) --project=$(SLP)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(SLP)")]); Pkg.instantiate()'
	$(JULIA) --project=$(CORE)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)")]); Pkg.instantiate()'
	$(JULIA) --project=$(POLY)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)")]); Pkg.instantiate()'
	$(JULIA) --project=$(MONO)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(MONO)")]); Pkg.instantiate()'
	$(JULIA) --project=test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path=".")]); Pkg.instantiate()'
	$(JULIA) --project=test/quality/strict_mode -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path=".")]); Pkg.instantiate()'
	$(JULIA) --project=$(CERT) -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(MONO)")]); Pkg.instantiate()'
	$(JULIA) --project=$(CERT)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path="$(NAG)"), Pkg.PackageSpec(path="$(CERT)")]); Pkg.instantiate()'
	$(JULIA) --project=$(CERT)/test/quality/strict_mode -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path="$(NAG)"), Pkg.PackageSpec(path="$(CERT)")]); Pkg.instantiate()'
	$(JULIA) --project=$(NAG)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path="$(NAG)")]); Pkg.instantiate()'
	$(JULIA) --project=$(NAG)/test/quality/strict_mode -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path="$(NAG)")]); Pkg.instantiate()'
	$(JULIA) --project=$(SAGBI)/test -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(SAGBI)")]); Pkg.instantiate()'
	$(JULIA) --project=$(SAGBI)/test/quality/strict_mode -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(SAGBI)")]); Pkg.instantiate()'
	$(JULIA) --project=test/extensive -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path="."), Pkg.PackageSpec(path="$(CERT)")]); Pkg.instantiate()'
	$(JULIA) --project=benchmark -e 'using Pkg; Pkg.develop([Pkg.PackageSpec(path="$(DD)"), Pkg.PackageSpec(path="$(DNK)"), Pkg.PackageSpec(path="$(SLP)"), Pkg.PackageSpec(path="$(CORE)"), Pkg.PackageSpec(path="$(POLY)"), Pkg.PackageSpec(path="$(MONO)"), Pkg.PackageSpec(path=".")]); Pkg.instantiate()'

update: ## Update all development environments
	$(JULIA) --project -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(DD)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(DNK)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(SLP)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(CORE)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(POLY)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(MONO)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=test/quality/strict_mode -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(CERT) -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(CERT)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(CERT)/test/quality/strict_mode -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(NAG)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(NAG)/test/quality/strict_mode -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(SAGBI)/test -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=$(SAGBI)/test/quality/strict_mode -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=test/extensive -e 'using Pkg; Pkg.update()'
	$(JULIA) --project=benchmark -e 'using Pkg; Pkg.update()'
