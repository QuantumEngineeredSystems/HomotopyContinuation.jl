# Certification call sites allowed to dispatch at runtime, as in
# `test/quality/exemptions.jl`, whose package entries cover the calls into
# HomotopyContinuationCore.
const INTERVAL_TREES = "IntervalTrees' B-tree nodes hold abstractly typed fields"

const CERTIFICATION_EXEMPTIONS = Dict(
    (:draw_progress!, "lib/HomotopyContinuationCertification/src/iterator_certification.jl", "ProgressMeter.update!") => PROGRESS,
    (:finish_progress!, "lib/HomotopyContinuationCertification/src/iterator_certification.jl", "ProgressMeter.finish!") => PROGRESS,
    (:add_certificate!, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.iterate") => INTERVAL_TREES,
    (:add_certificate!, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.setindex!") => INTERVAL_TREES,
    (:guaranteed_duplicate_certificate, "lib/HomotopyContinuationCertification/src/certification.jl", "IntervalTrees.iterate") => INTERVAL_TREES,
    (:show, "lib/HomotopyContinuationCertification/src/certification.jl", "Arblib.string") => "Arblib formats a ball through a keyword `string`",
    (
        :launch_cert_kernel!, "lib/HomotopyContinuationCertification/ext/KernelAbstractionsExt.jl",
        "KernelAbstractions.Kernel",
    ) => KERNEL_LAUNCH,
)
