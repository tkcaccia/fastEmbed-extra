# Extract a single short-term scheduling comparison on a fixed KNN graph.
# Usage: Rscript builder-parity.R FOLDER_WITH_RAW_KNN INIT OUTPUT_JSON
suppressPackageStartupMessages(library(fastEmbedR))
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L, !file.exists(args[3L]))
n <- 1000000L
read_mat <- function(f, cols, type = "numeric") {
    stopifnot(file.size(f) == 4 * n * cols)
    matrix(readBin(f, type, n * cols, size = 4L, endian = "little"),
        ncol = cols, byrow = TRUE)
}
ids <- read_mat(file.path(args[1L], "input.ids"), 30L, "integer") + 1L
dst <- float::fl(read_mat(file.path(args[1L], "input.dist"), 30L))
y <- read_mat(args[2L], 2L)
stopifnot(all(ids >= 1L & ids <= n), all(is.finite(y)))
p <- fastEmbedR::prepare_umap_knn(ids, dst, backend = "cuda", n.cores = 2L)
p$initialization <- y
p$initialization_parameters <- list(init_backend = "external")
w <- p$graph$weights
if (inherits(w, "float32")) w <- float::dbl(w)
h <- p$graph$neighbors + 1L == rep(ids[, 1L], diff(p$graph$offsets))
stopifnot(sum(h) == n)
tag <- basename(args[3L])
cat("BEGIN", tag, sprintf("%.4f", as.numeric(Sys.time())), "\n")
host <- fastEmbedR:::run_resident_umap_multigpu(p, NULL, 2L, 42L,
    "cuda", 2L, 5L, "fuzzy", 0L)
device <- fastEmbedR:::fit_cuda_umap_from_neighbors(ids, dst, 42L, 2L,
    5L, 0L, initial = y)
cat("END", tag, sprintf("%.4f", as.numeric(Sys.time())), "\n")
cfg <- function(obj) attr(obj, "fastEmbedR_config")
dbl <- function(obj) if (inherits(obj, "float32")) float::dbl(obj) else obj
a <- dbl(host)
b <- dbl(device)
stopifnot(all(is.finite(a)), all(is.finite(b)), nrow(a) == n, nrow(b) == n,
    cfg(host)$graph_nnz == cfg(device)$graph_nnz,
    cfg(host)$min_dist == cfg(device)$min_dist)
result <- list(rows = n, epochs = 5L, edges = cfg(host)$graph_nnz,
    subunit_closest = sum(w[h] != 1), init = "external",
    relative_motion_error = sqrt(sum((a - b)^2) / sum((a - y)^2)),
    max_abs_difference = max(abs(a - b)), changed_rows = sum(rowSums(a != b) > 0))
jsonlite::write_json(result, args[3L], auto_unbox = TRUE, digits = 15)
print(result)
if (nzchar(Sys.getenv("FLOAT_EPOCH_DIR"))) {
    dir <- Sys.getenv("FLOAT_EPOCH_DIR")
    for (seed in 42:44) {
        ans <- fastEmbedR:::umap_cuda_optimize_csr_cpp(
            p$graph$offsets, p$graph$neighbors, p$graph$weights,
            p$graph$epochs_per_sample, y, 200L, 5L, 1, 0.1, 1, seed, 1L)
        path <- file.path(dir, paste0("float-", seed, ".f32"))
        stopifnot(!file.exists(path), all(is.finite(dbl(ans))))
        writeBin(as.vector(t(dbl(ans))), path, size = 4L, endian = "little")
    }
}
