# The run keywords enter here, once per problem kind: every `solve` and `init`
# method takes the `RunSettings` as its last argument.
const SolveProblem = Union{CloneableSystem, HomotopyLike}

for f in (:solve, :(CommonSolve.init))
    @eval function $f(problem::SolveProblem, args...; run...)
        # Without this, a call no method takes would append settings forever.
        any(a -> a isa RunSettings, args) && throw(MethodError($f, (problem, args...)))
        return $f(problem, args..., RunSettings(; run...))
    end
end
