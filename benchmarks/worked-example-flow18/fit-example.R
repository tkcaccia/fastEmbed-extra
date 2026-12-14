source("benchmarks/worked-example-flow18/download-data.R")
csv <- download_optsne_data("flow18", cache_dir)
flow <- read.csv(csv, check.names = FALSE)
stopifnot(identical(dim(flow), c(1000021L, 11L)))
rows <- as.integer(seq.int(1L, nrow(flow), length.out = 8000L))
x <- float::fl(as.matrix(flow[rows, ]))
marker <- flow[rows, "Parameter_9__Alexa-700-CD4"]
rm(flow)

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
