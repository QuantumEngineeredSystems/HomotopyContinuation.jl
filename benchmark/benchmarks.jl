# Benchmark suite entry point for AirspeedVelocity.jl and local runs.

using BenchmarkTools: BenchmarkGroup
using Random: Random

const SUITE = BenchmarkGroup()

include("runtime/primitives.jl")
Random.seed!(0x4843_4245_4e43_4831)
benchmark_primitives!(SUITE)

include("runtime/interpreter.jl")
Random.seed!(0x4843_4245_4e43_4832)
benchmark_interpreter!(SUITE)

include("runtime/core.jl")
Random.seed!(0x4843_4245_4e43_4833)
benchmark_core!(SUITE)

include("runtime/tracking.jl")
Random.seed!(0x4843_4245_4e43_4834)
benchmark_tracking!(SUITE)

include("runtime/compile_modes.jl")
Random.seed!(0x4843_4245_4e43_4835)
benchmark_compile_modes!(SUITE)

include("runtime/solving.jl")
Random.seed!(0x4843_4245_4e43_4836)
benchmark_solving!(SUITE)

include("runtime/large_systems.jl")
Random.seed!(0x4843_4245_4e43_4837)
benchmark_large_systems!(SUITE)
