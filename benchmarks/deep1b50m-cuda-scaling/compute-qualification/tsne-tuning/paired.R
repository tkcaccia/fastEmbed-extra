# Run this only in an allocated GPU worker.
args <- commandArgs(TRUE)
stopifnot(length(args) == 5L)
prefix <- args[2L]
mode <- match.arg(args[3L], c("candidate", "weighted", "serial"))
g <- as.integer(args[4L])
steps <- as.integer(args[5L])
files <- paste0(prefix, c(".f32", ".json"))
stopifnot(g %in% c(2L, 4L), steps %in% c(3L, 750L), !any(file.exists(files)))
suppressPackageStartupMessages(library(fastEmbedR))
n <- 1000000L
k <- 30L
read_matrix <- function(name, type) {
    path <- file.path(args[1L], name)
    stopifnot(file.size(path) == 4 * n * k)
    matrix(readBin(path, type, n * k, size = 4L, endian = "little"),
        ncol = k, byrow = TRUE)
}
ids <- read_matrix("input.ids", "integer") + 1L
dst <- float::fl(read_matrix("input.dist", "numeric"))
set.seed(42L)
initial <- matrix(rnorm(2L * n), n) * 1e-4
Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = "256")
common <- list(indices = ids, distances = dst, Y_init = initial,
    n_neighbors = k, perplexity = k, devices = seq_len(g) - 1L,
    n.cores = 4L, backend = "cuda", seed = 42L)
schedule <- if (steps == 3L) {
    list(early_exaggeration_iter = 0L, n_iter = 3L, learning_rate = 40,
        final_momentum = 0.8, auto_config = FALSE)
} else {
    list(early_exaggeration_iter = 250L, n_iter = 500L)
}
elapsed <- system.time(layout <- do.call(fastEmbedR::tsne_knn,
    c(common, schedule)))[["elapsed"]]
cfg <- attr(layout, "fastEmbedR_config")
expected <- "coordinator_global_fft"
cache <- if (mode == "weighted") "resident_knn_shards" else
    "resident_uniform_ids"
upload <- if (mode == "serial") "serial_cuda_shards" else
    "concurrent_cuda_shards"
stopifnot(identical(cfg$fft_ownership, expected),
    identical(cfg$affinity_upload_mode, upload),
    identical(cfg$graph_cache$graph_cache_mode, cache),
    isTRUE(cfg$fft_grid_size == 256L), isTRUE(cfg$max_iter_actual == steps),
    identical(as.numeric(cfg$per_device_repulsion_rows), c(n, rep(0, g - 1L))),
    identical(cfg$probabilities, if (mode == "weighted")
        "symmetric_sparse_knn_cuda_shards" else "implicit_uniform_cuda_shards"),
    isTRUE(cfg$graph_cache$graph_cache_bytes ==
        as.double(n) * k * (if (mode == "weighted") 12 else 4)),
    isTRUE(sum(cfg$per_device_attraction_edges) == n * k),
    identical(cfg$optimizer, "cuda_resident_coordinated_nccl"))
y <- if (inherits(layout, "float32")) float::dbl(layout) else as.matrix(layout)
stopifnot(identical(dim(y), c(n, 2L)), all(is.finite(y)), all(apply(y, 2, sd) > 0))
writeBin(as.vector(t(y)), files[1L], size = 4L, endian = "little")
stopifnot(file.size(files[1L]) == 8 * n)
jsonlite::write_json(list(mode = mode, gpus = g, seconds = elapsed,
    iterations = steps, native_seconds = cfg$native_total_elapsed_sec,
    optimizer_seconds = cfg$optimization_elapsed_sec,
    cache = cfg$graph_cache, stages = cfg$cuda_stage_seconds,
    upload = cfg$affinity_upload_mode,
    fft = cfg$fft_ownership, grid = cfg$fft_grid_size,
    attraction = cfg$per_device_attraction_edges,
    interpolation = cfg$per_device_repulsion_rows,
    input_md5 = unname(tools::md5sum(file.path(args[1L],
        c("input.ids", "input.dist")))),
    output_md5 = unname(tools::md5sum(files[1L])),
    identity = cfg$gpu_identity), files[2L], auto_unbox = TRUE, digits = NA)
