# Small, standalone CPU replication of the four public analysis calls.
# This script runs resident data only; the separate Mac script covers storage.
# Execute with a source-locked fastEmbedR installation and save stdout.
stopifnot(requireNamespace("fastEmbedR", quietly = TRUE))
set.seed(4L)
x <- as.matrix(iris[, 1:4])
storage.mode(x) <- "double"

pc <- fastEmbedR::pca(x, ncomp = 2L, backend = "cpu", seed = 4L)
ts <- fastEmbedR::tsne(x, perplexity = 10L, affinity_k = 30L,
                      n_components = 2L, n_iter = 300L,
                      backend = "cpu", seed = 4L)
um <- fastEmbedR::umap(x, n_neighbors = 15L, n_components = 2L,
                      backend = "cpu", seed = 4L)
graph <- fastEmbedR::knn_graph(x, k = 15L, backend = "cpu")
communities <- fastEmbedR::graph_cluster(graph, method = "leiden",
                                         backend = "cpu", n.cores = 1L,
                                         seed = 4L)
landmark <- fastEmbedR::umap(x, n_neighbors = 15L, landmarks = 0.5,
                            backend = "cpu", seed = 4L)

stopifnot(nrow(pc$scores) == nrow(x),
          identical(dim(ts$layout), c(nrow(x), 2L)),
          identical(dim(um$layout), c(nrow(x), 2L)),
          length(communities$membership) == nrow(x),
          nrow(landmark$layout) == nrow(x),
          all(is.finite(ts$layout)), all(is.finite(um$layout)),
          !is.null(ts$parameters$backend),
          !is.null(um$parameters$backend))

print(list(package_version = as.character(utils::packageVersion("fastEmbedR")),
           pca_backend = pc$backend,
           tsne_backend = ts$parameters$backend,
           umap_backend = um$parameters$backend,
           cluster_backend = communities$backend,
           graph_reused = inherits(graph, "fastEmbedR_graph"),
           landmark_rows = nrow(landmark$layout),
           cluster_sizes = table(communities$membership)))
print(utils::sessionInfo())
