library(fastEmbedR)
args <- commandArgs(TRUE)
for (package in c("gpuinfo", "faissR", "fastEmbedR")) {
    path <- normalizePath(find.package(package))
    stopifnot(dirname(path) == normalizePath(args[1L]))
    cat(package, as.character(packageVersion(package)), path, "\n")
}
stopifnot(identical(Sys.getenv("CUDA_VISIBLE_DEVICES"), ""))
options(n.cores = 2L)
fixture <- new.env(parent = globalenv())
sys.source("code.R", envir = fixture)
with(fixture, {
    knn <- fastEmbedR::precompute_knn(x, k = 15L, backend = "cpu",
        storage = "resident", n.cores = 2L, target_recall = 0.99)
    louvain <- fastEmbedR::graph_cluster(graph, method = "louvain",
        backend = "cpu", n.cores = 1L, seed = 4L)
    actual <- c(PCA = pc$backend, tSNE = ts$parameters$backend,
        UMAP = um$parameters$backend, Leiden = communities$backend,
        Louvain = louvain$backend)
    stopifnot(identical(unname(actual), c("cpu_rsvd", rep("cpu", 4L))),
        identical(dim(knn$indices), c(150L, 15L)),
        knn$knn_provider == "faissR",
        length(louvain$membership) == nrow(x),
        all(is.finite(louvain$membership)))
    print(actual)
    cat("CPU_RESIDENT_REPRODUCTION_PASSED\n")
})
