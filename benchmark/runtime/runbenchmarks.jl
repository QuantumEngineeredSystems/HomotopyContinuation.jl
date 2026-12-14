# Run all benchmarks
# Usage: julia --project=benchmark benchmark/runtime/runbenchmarks.jl

using BenchmarkTools: BenchmarkTools, median

include(joinpath(dirname(@__DIR__), "benchmarks.jl"))

BenchmarkTools.tune!(SUITE)
results = BenchmarkTools.run(SUITE; verbose = true)
display(median(results))

BenchmarkTools.save(joinpath(dirname(@__DIR__), "benchmarks_output.json"), median(results))
