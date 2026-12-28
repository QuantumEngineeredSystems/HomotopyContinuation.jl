# The ordinary suite. The static contracts in `quality/` run in the Quality workflow.
using CertifiedIntervals
using ParallelTestRunner: ParallelTestRunner, find_tests

testsuite = find_tests(@__DIR__)
filter!(entry -> !startswith(first(entry), "quality/"), testsuite)
ParallelTestRunner.runtests(CertifiedIntervals, ARGS; testsuite)
