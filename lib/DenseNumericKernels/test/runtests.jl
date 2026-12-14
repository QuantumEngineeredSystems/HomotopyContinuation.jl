using ParallelTestRunner: find_tests, parse_args, runtests
using DenseNumericKernels: DenseNumericKernels

args = parse_args(Base.ARGS)
testsuite = find_tests(@__DIR__)
filter!(p -> !startswith(first(p), "quality"), testsuite)

runtests(DenseNumericKernels, args; testsuite)
