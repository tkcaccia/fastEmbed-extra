#!/usr/bin/env Rscript
# Paired source-locked COIL-20 PCA and graph-clustering development case.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Need input RData and output directory.")
stopifnot(requireNamespace("fastEmbedR", quietly = TRUE))
stopifnot(requireNamespace("float", quietly = TRUE))
stopifnot(requireNamespace("irlba", quietly = TRUE))
stopifnot(requireNamespace("igraph", quietly = TRUE))
stopifnot(requireNamespace("jsonlite", quietly = TRUE))
if (!dir.exists(args[[2L]])) stop("Output directory missing.")
env <- new.env(parent = emptyenv())
load(args[[1L]], envir = env)
x <- env$dataset$data
labels <- as.integer(env$dataset$labels)
stopifnot(inherits(x, "float32"), identical(dim(x), c(1440L, 16384L)))
seconds <- function(expr) {
    t <- proc.time()[[3L]]
    value <- force(expr)
    list(value = value, elapsed = unname(proc.time()[[3L]] - t))
}
conversion <- seconds(float::dbl(x))
xd <- conversion$value
stopifnot(identical(dim(xd), dim(x)))
seeds <- c(4L, 17L, 42L)
result <- list()
for (seed in seeds) {
    set.seed(seed)
    a <- seconds(fastEmbedR::pca(x, ncomp = 30L,
                                 backend = "cpu", n.cores = 4L,
                                 seed = seed))
    set.seed(seed)
    b <- seconds(irlba::prcomp_irlba(xd, n = 30L,
                                     center = TRUE, scale. = FALSE))
    sa <- float::dbl(a$value$scores)
    sb <- b$value$x
    agreement <- cor(as.vector(stats::dist(sa[1:200, ])),
                     as.vector(stats::dist(sb[1:200, ])))
    result[[length(result) + 1L]] <- list(
        family = "PCA", seed = seed, fast_seconds = a$elapsed,
        comparator_seconds = b$elapsed,
        comparator_conversion_seconds = conversion$elapsed,
        score_distance_correlation = unname(agreement),
        fast_backend = a$value$backend)
}
base <- fastEmbedR::pca(x, ncomp = 30L, backend = "cpu",
                        n.cores = 4L, seed = 4L)
score <- base$scores
if (!inherits(score, "float32")) score <- float::fl(score)
built <- seconds(fastEmbedR::knn_graph(score, k = 30L,
                                       backend = "cpu", n.cores = 4L))
graph <- built$value
edges <- data.frame(from = as.character(graph$from),
                    to = as.character(graph$to), weight = graph$weight)
ig <- igraph::graph_from_data_frame(
    edges, directed = FALSE,
    vertices = data.frame(name = as.character(seq_len(graph$n_vertices))))
stopifnot(igraph::vcount(ig) == 1440L,
          igraph::ecount(ig) == length(graph$weight))
for (method in c("louvain", "leiden")) {
    for (seed in seeds) {
        set.seed(seed)
        a <- seconds(fastEmbedR::graph_cluster(graph, method = method,
            backend = "cpu", n.cores = 4L, seed = seed,
            parallel.mode = "fit"))
        set.seed(seed)
        b <- seconds(if (method == "leiden") {
            igraph::cluster_leiden(ig, weights = igraph::E(ig)$weight,
                objective_function = "modularity", n_iterations = 10L)
        } else {
            igraph::cluster_louvain(ig, weights = igraph::E(ig)$weight)
        })
        mfast <- igraph::modularity(ig, a$value$membership,
                                    weights = igraph::E(ig)$weight)
        mig <- igraph::modularity(ig, igraph::membership(b$value),
                                  weights = igraph::E(ig)$weight)
        result[[length(result) + 1L]] <- list(
            family = method, seed = seed,
            fast_seconds = a$elapsed,
            comparator_seconds = b$elapsed,
            fast_modularity_common_graph = unname(mfast),
            comparator_modularity_common_graph = unname(mig),
            fast_communities = length(unique(a$value$membership)),
            comparator_communities = length(unique(
                igraph::membership(b$value))),
            fast_backend = a$value$backend)
    }
}
record <- list(source = "COIL20 processed", rows = nrow(x),
    columns = ncol(x), input_precision = "float32",
    comparator_precision = "float64",
    cores = 4L, pca_rank = 30L, graph_k = 30L,
    graph_seconds = built$elapsed,
    graph_vertices = igraph::vcount(ig),
    graph_edges = igraph::ecount(ig),
    cases = result,
    package_version = as.character(utils::packageVersion("fastEmbedR")))
jsonlite::write_json(record, file.path(args[[2L]], "metrics.json"),
                     auto_unbox = TRUE, pretty = TRUE)
print(record)
print(utils::sessionInfo())
