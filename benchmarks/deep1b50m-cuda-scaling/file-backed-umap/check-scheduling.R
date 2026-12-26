# Compare a scheduling-disabled test build and fastEmbedR 63b49e2 in
# separate R processes. See chiamaka-50m.md for the build instruction.
# No clock includes neighbor search. Use the same input in each process.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[1L] %in% c("control", "scheduled"))
suppressPackageStartupMessages({
    library(faissR)
    library(fastEmbedR)
    library(jsonlite)
})
stopifnot(as.character(packageVersion("fastEmbedR")) == "0.2",
          fastEmbedR:::massive_cuda_device_count_cpp() == 1L,
          fastEmbedR:::massive_nccl_available_cpp())
scheduled <- args[1L] == "scheduled"
n <- 50000000
out <- args[3L]
stopifnot(!file.exists(out), dir.create(out, mode = "0700"))
out <- normalizePath(out)
budget <- list(ram = floor(12.8 * 2^30), vram = 4.625 * 2^30)
# Reserve equal space for graph pairs after scheduler overhead.
optimizer <- list(ram = if (scheduled) 3844159486 else 3628525339,
                  vram = 3040483728)
elapsed <- function() proc.time()[[3L]]
start <- elapsed()
knn <- massive_knn_graph(args[2L], n, 30L, access = "stream")
stopifnot(knn$validated, knn$n_edges == n * 30, knn$metric == "euclidean",
          is.null(knn$neighbor_repair), is.null(knn$neighbor_corrections))
after_input <- elapsed()
prefix <- file.path(out, "fuzzy")
g <- fastEmbedR:::umap_pair_stage(knn, prefix,
    list(memory_limit = budget, workers = 8L), NULL)$object
stopifnot(g$validated, g$n_vertices == n, g$storage == "reciprocal")
after_graph <- elapsed()
s <- fastEmbedR:::full_backed_init_stage(
    list(nrow = n), NULL, list(spectral = paste0(prefix, ".spectral.f32")),
    2L, "cuda", 8L, 42L, budget, 0L, FALSE, NULL, g)$object
after_start <- elapsed()
stopifnot(s$resources$iterations == 50L, s$resources$resumed_iterations == 0L,
          s$resources$basis_residency == "cuda", file.size(s$layout$path) == 8*n)
invisible(gc())
xy <- file.path(out, "xy.f32")
clock <- elapsed()
fit <- umap(data = g, init = s$layout, output = xy, storage = "file_backed",
    graph_mode = "fuzzy", devices = 0L, memory_limit = optimizer,
    backend = "cuda", seed = 42L, n.cores = 8L, checkpoint = FALSE, resume = FALSE)
seconds <- elapsed() - clock
stopifnot(file.size(xy) == 8*n)
r <- fit$resources
stopifnot(fit$native_backend_used == "native_cuda_umap_coordinated_nccl",
          fit$nrow == n, fit$ncol == 2, fit$parameters$n_epochs == 200L,
          fit$parameters$negative_sample_rate == 5L,
          fit$parameters$resumed_from_epoch == 0L,
          identical(r$scheduled_pair_updates, scheduled),
          r$reciprocal_graph, r$estimated_peak_ram_bytes <= optimizer$ram,
          r$device_buffer_bytes + r$device_graph_cache_bytes <= optimizer$vram)
check_layout <- function(path) {
    con <- file(path, "rb")
    on.exit(close(con))
    for (i in seq_len(50L)) {
        v <- readBin(con, numeric(), 2000000L, size = 4, endian = "little")
        stopifnot(length(v) == 2000000L, all(is.finite(v)))
    }
    stopifnot(!length(readBin(con, raw(), 1L)))
}
check_layout(xy)
check_layout(s$layout$path)
report <- list(scheduled = scheduled, neighbors_s = after_input - start,
    graph_s = after_graph - after_input, spectral_s = after_start - after_graph,
    optimizer_s = seconds, total_s = after_start - start + seconds,
    optimizer_uploads_bytes = r$graph_upload_payload_bytes,
    optimizer_cache_fraction = (r$device_cached_pairs + r$host_cached_pairs) /
                               (g$n_edges / 2),
    configure = list(preparation = budget, optimizer = optimizer))
write_json(report, file.path(out, "timings.json"), auto_unbox = TRUE,
           pretty = TRUE, digits = NA)
