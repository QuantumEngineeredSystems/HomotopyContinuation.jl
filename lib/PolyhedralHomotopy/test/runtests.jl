using ParallelTestRunner: find_tests, parse_args, runtests
using PolyhedralHomotopy: PolyhedralHomotopy

args = parse_args(Base.ARGS)
testsuite = find_tests(@__DIR__)
filter!(p -> !startswith(first(p), "quality"), testsuite)

runtests(PolyhedralHomotopy, args; testsuite)
