source("benchmarks/worked-example-flow18/download-data.R")
source("benchmarks/worked-example-flow18/read-flow18.R")
flow <- read_flow18_example(cache_dir)
x <- float::fl(flow$features)
stopifnot(identical(dim(x), c(8000L, 11L)))

set.seed(42L)
nn <- fastEmbedR::precompute_knn(x, k = 30L, metric = "euclidean",
    storage = "resident", backend = "cpu", n.cores = 1L,
    target_recall = 0.99)
t_nn <- fastEmbedR::repair_embedding_neighbors(x, nn, slots = 2L,
    n.cores = 1L)
u_nn <- fastEmbedR::repair_embedding_neighbors(x, nn, slots = 1L,
    n.cores = 1L)
y_t <- fastEmbedR::tsne_knn(t_nn, n_neighbors = 30L, perplexity = 30,
    init_data = x, early_exaggeration_iter = 250L, n_iter = 500L,
    backend = "cpu", n.cores = 1L, seed = 42L)
y_u <- fastEmbedR::umap_knn(u_nn, graph_mode = "fuzzy",
    backend = "cpu", n.cores = 1L, seed = 42L)
