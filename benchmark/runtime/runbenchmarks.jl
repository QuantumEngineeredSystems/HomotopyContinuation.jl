# Run all benchmarks
# Usage: julia --project=benchmark benchmark/runtime/runbenchmarks.jl

using BenchmarkTools

const SUITE = BenchmarkGroup()

include("primitives.jl")
benchmark_primitives!(SUITE)

include("interpreter.jl")
benchmark_interpreter!(SUITE)

include("core.jl")
benchmark_core!(SUITE)

include("tracking.jl")
benchmark_tracking!(SUITE)

include("compile_modes.jl")
benchmark_compile_modes!(SUITE)

BenchmarkTools.tune!(SUITE)
results = BenchmarkTools.run(SUITE; verbose = true)
display(median(results))

BenchmarkTools.save(joinpath(dirname(@__DIR__), "benchmarks_output.json"), median(results))
