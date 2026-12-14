root <- "/opt/fer-ada-latest/library"
for (pkg in c("gpuinfo", "faissR", "fastEmbedR")) {
    loadNamespace(pkg)
    stopifnot(identical(find.package(pkg), file.path(root, pkg)))
}
ns <- asNamespace("fastEmbedR")
stopifnot(!ns$embedding_cuda_available_cpp(),
    !ns$embedding_metal_available_cpp())
set.seed(42)
x <- float::fl(matrix(rnorm(97L * 8L), ncol = 8L))
p <- fastEmbedR::pca(x, ncomp = 2L, backend = "cpu", n.cores = 2L)
g <- fastEmbedR::precompute_knn(x, k = 30L, n.cores = 2L,
    backend = "cpu", storage = "resident", target_recall = 0.99)
stopifnot(identical(dim(p$scores), c(97L, 2L)),
    identical(dim(g$indices), c(97L, 30L)), all(is.finite(g$distances)))
cat("PASS clean CPU packages and resident PCA/KNN\n")
print(sessionInfo())
for (name in c("float", "irlba", "Rtsne", "uwot", "umap")) {
    library_path <- find.package(name)
    stopifnot(!startsWith(library_path, root))
    cat(name, as.character(packageVersion(name)), library_path, "\n")
}
stopifnot(file.exists("/opt/fit-sne/bin/fast_tsne"))
