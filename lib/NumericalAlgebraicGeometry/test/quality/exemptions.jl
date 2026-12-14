# Call sites of NumericalAlgebraicGeometry allowed to dispatch at runtime, as in
# `test/quality/exemptions.jl`, whose entries cover calls into HomotopyContinuation.
const GEOMETRY_EXEMPTIONS = Dict{Tuple{Symbol, String, String}, String}()
