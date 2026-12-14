# The ordinary SagbiHomotopy suite. The static contracts in `quality/` run in
# the Quality workflow instead, like the main package's.
using SagbiHomotopy
using ParallelTestRunner: ParallelTestRunner, find_tests

testsuite = find_tests(@__DIR__)
filter!(entry -> !startswith(first(entry), "quality/"), testsuite)
ParallelTestRunner.runtests(SagbiHomotopy, ARGS; testsuite)
