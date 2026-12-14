library(fastEmbedR)

for (package in c("gpuinfo", "faissR", "fastEmbedR")) {
    path <- normalizePath(find.package(package))
    stopifnot(dirname(path) == "/opt/cagra-library")
    cat(package, as.character(packageVersion(package)), path, "\n")
}

config <- fastEmbedR:::fastembedr_build_config_cpp()
stopifnot(isTRUE(faissR::faiss_available()), isTRUE(config$cuda_compiled),
    isTRUE(fastEmbedR:::massive_nccl_available_cpp()))

set.seed(42L)
x <- float::fl(matrix(rnorm(256L * 24L), 256L, 24L))
g <- precompute_knn(x, k = 30L, backend = "cpu", n.cores = 2L,
    storage = "resident")
stopifnot(identical(dim(g$indices), c(256L, 30L)), g$knn_provider == "faissR")
print(config)
print(sessionInfo())
