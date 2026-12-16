# The run keywords enter here, once: every `solve` and `init` method takes
# `RunSettings` as its last argument.
solve(problem; run...) = solve(problem, RunSettings(; run...))
solve(problem, alg::AbstractAlgorithm; run...) = solve(problem, alg, RunSettings(; run...))

const SolveProblem = Union{CloneableSystem, HomotopyLike}

CommonSolve.init(problem::CloneableSystem; run...) =
    CommonSolve.init(problem, RunSettings(; run...))
CommonSolve.init(problem::SolveProblem, alg::AbstractAlgorithm; run...) =
    CommonSolve.init(problem, alg, RunSettings(; run...))
