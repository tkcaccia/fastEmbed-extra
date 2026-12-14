#!/usr/bin/env Rscript
# Usage:
# Rscript --vanilla tabula-workflow.R TabulaMuris.RData new-output-dir
# Rscript --vanilla tabula-workflow.R TabulaMuris.RData new-output-dir \
#   file_backed tsne-pca-start.f32 umap-spectral-start.f32
# A file-backed start is an already prepared row-major little-endian float32
# layout with 100,102 rows and two columns, in the exact input order.
# Use independent, method-appropriate starts. The UMAP start must be tied to
# the corrected fuzzy graph if reproducing spectral initialization.
# Set TABULA_INPUT_SHA256 to the expected checksum when replaying an archive.
# Set TABULA_LEIDEN=1 to include clustering in the resident example.

library(fastEmbedR)
if (!requireNamespace("digest", quietly = TRUE)) stop("Install digest first.")
args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 3L) args[[3L]] else "resident"
if (!(length(args) %in% c(2L, 3L, 5L)) ||
    !mode %in% c("resident", "file_backed") ||
    (mode == "resident" && length(args) == 5L) ||
    (mode == "file_backed" && length(args) != 5L)) {
    stop("Supply the input and a new output directory. For file_backed, also give both starts.")
}

input <- normalizePath(args[[1L]], mustWork = TRUE)
out <- args[[2L]]
if (!dir.create(out, mode = "0700")) stop("Use a new output directory.")
out <- normalizePath(out)
sha256 <- function(path) digest::digest(path, algo = "sha256", file = TRUE)
input_sha <- sha256(input)
expected_sha <- Sys.getenv("TABULA_INPUT_SHA256")
if (nzchar(expected_sha) && !identical(input_sha, tolower(expected_sha))) {
    stop("Tabula Muris input checksum differs from the requested archive.")
}

env <- new.env(parent = emptyenv())
load(input, envir = env)
x <- env$dataset$data
label <- droplevels(factor(env$dataset$labels))
stopifnot(is.matrix(x), identical(dim(x), c(100102L, 50L)),
          all(is.finite(x)), length(label) == nrow(x), !anyNA(label),
          nlevels(label) == 32L, !is.null(rownames(x)),
          !anyNA(rownames(x)), anyDuplicated(rownames(x)) == 0L)
rows <- nrow(x)
seed <- 42L
workers <- 4L
k <- 30L
set.seed(seed)

# Respect the raw graph and keep both corrections separate.
repair <- function(features, knn, slots) {
    result <- repair_embedding_neighbors(features, knn, slots = slots,
                                         n.cores = workers)
    stopifnot(identical(result$neighbor_repair$slots, slots),
              is.null(result$neighbor_repair$skip_reason))
    result
}

as_coordinates <- function(layout) {
    if (inherits(layout, "float32")) layout <- float::dbl(layout)
    stopifnot(is.matrix(layout), identical(dim(layout), c(rows, 2L)),
              all(is.finite(layout)))
    layout
}

write_features <- function(path, features, block = 8192L) {
    con <- file(path, "wb")
    on.exit(close(con))
    for (first in seq.int(1L, nrow(features), by = block)) {
        last <- min(first + block - 1L, nrow(features))
        writeBin(as.numeric(t(features[first:last, , drop = FALSE])),
                 con, size = 4L, endian = "little")
    }
}

if (mode == "resident") {
    knn <- precompute_knn(x, k = k, metric = "euclidean", backend = "cpu",
                          storage = "resident", n.cores = workers,
                          target_recall = 0.99)
    saveRDS(knn, file.path(out, "neighbors.rds"))
    t_nn <- repair(x, knn, 2L)
    u_nn <- repair(x, knn, 1L)
    ts <- tsne_knn(t_nn, n_neighbors = k, perplexity = 30, init_data = x,
                   early_exaggeration_iter = 250L, n_iter = 500L,
                   backend = "cpu", n.cores = workers, seed = seed)
    um <- umap_knn(u_nn, graph_mode = "fuzzy", backend = "cpu",
                   n.cores = workers, seed = seed)
    controls <- lapply(list(tsne = ts, umap = um), attr, "fastEmbedR_config")
    if (identical(Sys.getenv("TABULA_LEIDEN"), "1")) {
        clusters <- graph_cluster(knn_graph(knn, k = k, weight = "snn",
                                           n.cores = workers),
                                  method = "leiden", backend = "cpu",
                                  seed = seed, n.cores = workers)
        saveRDS(clusters, file.path(out, "leiden.rds"))
    }
} else {
    feature_path <- file.path(out, "features.f32")
    write_features(feature_path, x)
    xf <- massive_matrix(feature_path, rows, ncol(x))
    budget <- "8GB"
    knn <- precompute_knn(xf, k = k, metric = "euclidean", backend = "cpu",
                          storage = "file_backed", n.cores = workers,
                          output = file.path(out, "neighbors"),
                          memory_limit = budget, target_recall = 0.99)
    t_nn <- repair(xf, knn, 2L)
    u_nn <- repair(xf, knn, 1L)
    affinity <- massive_tsne_affinities(t_nn, 30, file.path(out, "affinity"),
                                       memory_limit = budget, n.cores = workers,
                                       sort_method = "bucketed", consume_knn = FALSE)
    fuzzy <- massive_umap_fuzzy_graph(u_nn, file.path(out, "fuzzy"),
                                     memory_limit = budget, n.cores = workers,
                                     sort_method = "bucketed", consume_knn = FALSE)
    starts <- lapply(args[4:5], massive_matrix, nrow = rows, ncol = 2L)
    out_files <- file.path(out, c("tsne.f32", "umap.f32"))
    fit_t <- tsne(affinity, perplexity = 30, Y_init = starts[[1L]],
                  backend = "cpu", n.cores = workers, seed = seed,
                  storage = "file_backed", output = out_files[[1L]],
                  memory_limit = budget, early_exaggeration_iter = 250L,
                  n_iter = 500L)
    fit_u <- umap(fuzzy, init = starts[[2L]], graph_mode = "fuzzy",
                  backend = "cpu", n.cores = workers, seed = seed,
                  storage = "file_backed", output = out_files[[2L]],
                  memory_limit = budget, layout_storage = "mmap")
    controls <- list(tsne = fit_t, umap = fit_u,
                     input_start_sha256 = vapply(args[4:5], sha256, ""))
    ts <- massive_read_rows(massive_matrix(out_files[[1L]], rows, 2L), 1L, rows)
    um <- massive_read_rows(massive_matrix(out_files[[2L]], rows, 2L), 1L, rows)
}

layouts <- lapply(list(tsne = ts, umap = um), as_coordinates)
for (name in names(layouts)) rownames(layouts[[name]]) <- rownames(x)
saveRDS(layouts, file.path(out, "layouts.rds"))
write.csv(data.frame(cell = rownames(x), tissue_assay = label),
          file.path(out, "row-map.csv"), row.names = FALSE)

# Exact within-panel scores, with deterministic ties set by original row order.
set.seed(42030)
panel <- sort(sample.int(rows, 2000L))
neighbor_ranks <- function(input_matrix) {
    distance <- as.matrix(dist(input_matrix[panel, , drop = FALSE]))
    diag(distance) <- Inf
    vapply(seq_along(panel), function(i) order(order(distance[i, ])),
           integer(length(panel)))
}
source_rank <- neighbor_ranks(x)
score <- function(layout) {
    target_rank <- neighbor_ranks(layout)
    false_neighbors <- target_rank <= k & source_rank > k
    trust_scale <- 2 / (k * (2 * length(panel) - 3 * k - 1))
    data.frame(trustworthiness = 1 - trust_scale *
                   colSums((source_rank - k) * false_neighbors),
               preservation = colSums(source_rank <= k & target_rank <= k) / k)
}
query_scores <- lapply(layouts, score)
scores <- t(vapply(query_scores, colMeans,
                   c(trustworthiness = 0, preservation = 0)))
write.csv(scores, file.path(out, "within-panel-quality.csv"))
group_scores <- do.call(rbind, lapply(names(query_scores), function(method) {
    group <- label[panel]
    means <- aggregate(query_scores[[method]], list(tissue_assay = group), mean)
    counts <- table(group)
    data.frame(method = method, queries = unname(counts[as.character(means$tissue_assay)]),
               original_neighbor_slots = k * unname(counts[as.character(means$tissue_assay)]),
               means)
}))
write.csv(group_scores, file.path(out, "within-panel-quality-by-label.csv"),
          row.names = FALSE)
write.csv(data.frame(row = panel, cell = rownames(x)[panel],
                     tissue_assay = label[panel]),
          file.path(out, "quality-panel.csv"), row.names = FALSE)

colors <- setNames(hcl.colors(nlevels(label), "Dynamic"), levels(label))
pdf(file.path(out, "tissue-layouts.pdf"), width = 10, height = 7)
par(mfrow = c(2, 2), mar = c(3, 3, 2, 1), oma = c(0, 0, 0, 0))
for (name in names(layouts)) {
    plot(layouts[[name]], col = colors[as.character(label)], pch = 16,
         cex = 0.27, asp = 1, main = c(tsne = "t-SNE", umap = "Fuzzy UMAP")[[name]],
         xlab = "", ylab = "")
}
plot.new()
legend("center", legend = names(colors)[1:16], col = colors[1:16],
       pch = 16, bty = "n", cex = 0.72)
plot.new()
legend("center", legend = names(colors)[17:32], col = colors[17:32],
       pch = 16, bty = "n", cex = 0.72)
invisible(dev.off())

saveRDS(list(input_sha256 = input_sha,
             row_map_sha256 = sha256(file.path(out, "row-map.csv")),
             rows = rows, variables = ncol(x), k = k, mode = mode, seed = seed,
             repairs = list(tsne = t_nn$neighbor_repair, umap = u_nn$neighbor_repair),
             controls = controls, quality_rows = length(panel)),
        file.path(out, "workflow-record.rds"))
writeLines(capture.output(sessionInfo()), file.path(out, "session-info.txt"))
