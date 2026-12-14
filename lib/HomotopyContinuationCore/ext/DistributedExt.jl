module DistributedExt

import Distributed

using HomotopyContinuationCore: HomotopyContinuationCore
const HCN = HomotopyContinuationCore

include("DistributedExt/distributed_map.jl")
include("DistributedExt/monodromy.jl")

end
