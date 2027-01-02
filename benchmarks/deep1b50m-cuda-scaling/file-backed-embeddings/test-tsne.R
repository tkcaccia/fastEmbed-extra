# Small CPU-only checks. No fastEmbedR, faissR, CUDA or benchmark data used.
source("export-fixed.R")
source("tsne.R")

test_replay <- function() {
    root <- tempfile("tsne-replay-")
    stopifnot(dir.create(root))
    on.exit(unlink(root, recursive = TRUE))
    fails <- function(expr) inherits(try(force(expr), silent = TRUE), "try-error")
    n <- 37L
    ids <- outer(seq_len(n) - 1L, seq_len(30L), "+") %% n + 1L
    d <- outer(seq_len(n) / 128, seq_len(30L), "+")
    g <- structure(list(indices = ids, distances = float::fl(d), index_base = 1L,
        exclude_self = TRUE, metric = "euclidean"), class = "fastEmbedR_knn")
    rds <- file.path(root, "frozen.rds")
    out <- file.path(root, "export")
    saveRDS(g, rds, compress = FALSE)
    stopifnot(fails(export_fixed(rds, strrep("0", 64), out, n)), !file.exists(out))
    result <- export_fixed(rds, fixed_hash(rds), out, n)
    i <- file.path(out, "knn.indices.u32")
    v <- file.path(out, "knn.distances.f32")
    # A second export crosses block boundaries and leaves a one-row tail.
    fixed_write(g, file.path(root, "i"), file.path(root, "d"), block = 12L)
    stopifnot(!result$historical, fixed_hash(i) == fixed_hash(file.path(root, "i")),
        fixed_hash(v) == fixed_hash(file.path(root, "d")),
        identical(readBin(i, integer(), n * 30L, size = 4, endian = "little"), as.integer(t(ids))),
        identical(readBin(v, numeric(), n * 30L, size = 4, endian = "little"), as.double(t(d))))
    bad <- g
    bad$indices[3, 2] <- bad$indices[3, 1]
    stopifnot(fails(fixed_write(bad, file.path(root, "bi"), file.path(root, "bd"))))
    raw <- file.path(root, "x.f32")
    fbin <- file.path(root, "x.fbin")
    payload <- writeBin(as.double(seq_len(n * 96L)), raw(), size = 4, endian = "little")
    writeBin(payload, raw)
    writeBin(c(writeBin(c(n, 96L), raw(), size = 4, endian = "little"), payload), fbin)
    a <- fixed_inputs(raw, i, v, n)
    b <- fixed_inputs(fbin, i, v, n)
    stopifnot(a$format == "f32", b$format == "fbin", a$feature_sha256 == b$feature_sha256,
        !a$historical, identical(a$graph, b$graph))
    path <- file.path(root, "layout.f32")
    writeBin(as.double(rbind(seq_len(n), -seq_len(n))), path, size = 4, endian = "little")
    layout <- fixed_layout(path, n)
    stopifnot(identical(layout$minimum, c(1, -n)), identical(layout$maximum, c(n, -1)))
    writeBin(rep(1, n * 2L), path, size = 4, endian = "little")
    stopifnot(fails(fixed_layout(path, n)))
    writeBin(rep(1L, 30L * n), i, size = 4, endian = "little")
    stopifnot(fails(fixed_inputs(raw, i, v, n)))

    for (width in c(1L, 2L, 4L, 8L)) {
        devices <- seq_len(width) - 1L
        now <- 0
        api <- list(
            repair = function(x, k, slots, memory_limit, n.cores) {
                stopifnot(now == 0, slots == 2L, n.cores == 8L, identical(memory_limit, fixed_limit))
                now <<- now + 3
                list(neighbor_corrections = list(rows = 9L))
            },
            pca = function(...) {
                p <- list(...)
                stopifnot(now == 3, p$ncomp == 2L, isTRUE(p$tsne_init), p$seed == 42L,
                    identical(p$devices, devices), p$backend == "cuda", p$n.cores == 8L,
                    p$storage == "file_backed", !p$checkpoint, identical(p$memory_limit, fixed_limit))
                now <<- now + 4
                list(tsne_init = list(path = "fresh-start"))
            },
            tsne = function(...) {
                p <- list(...)
                stopifnot(now == 7, p$data$neighbor_corrections$rows == 9L,
                    p$Y_init$path == "fresh-start", p$perplexity == 30, p$learning_rate == n / 12,
                    p$n_iter == 500L, p$early_exaggeration_iter == 250L, p$seed == 42L,
                    p$checkpoint, !p$resume, p$n.cores == 8L, identical(p$devices, devices),
                    p$storage == "file_backed", p$backend == "cuda", identical(p$memory_limit, fixed_limit))
                now <<- now + 6
                list()
            })
        z <- timed_tsne(list(nrow = n), g, devices, root, api, function() now)
        stopifnot(z$wall_s == 13, z$repair_s == 3, z$pca_s == 4,
            z$optimizer_s == 6, z$repaired_rows == 1L)
        # Reject a run that used a subset of the requested devices or iterations.
        each <- rep(5e7 / width, width)
        z$pca <- list(backend = "cuda", method = "streamed_covariance", gpu_devices = devices,
            fit_device_rows = each, resources = list(projection_device_rows = each))
        z$fit <- list(backend = if (width == 1L) "native_cuda_fft_compact_knn_ids" else
                "native_cuda_fft_graph_coordinated_nccl",
            mode = "out_of_core_graph", optimizer = "fft_grid_cuda_cufft",
            path = file.path(root, "xy.f32"), nrow = 5e7, ncol = 2L, gpu_devices = devices,
            parameters = list(n.cores = 8L, early_exaggeration = 12, exaggeration = 1,
                early_exaggeration_iter = 250L, n_iter = 500L, resumed_from_iteration = 0L,
                checkpoint_every = 100L, graph_edge_positions = 30 * 5e7, learning_rate = 5e7 / 12),
            resources = list(per_device_attraction_edges = each * 30 * 750,
                estimated_peak_ram_bytes = 1e9, estimated_peak_vram_bytes = 1e9))
        stopifnot(check_tsne(z, 5e7, devices, root, FALSE))
        z$fit$resources$per_device_attraction_edges[width] <- 0
        stopifnot(fails(check_tsne(z, 5e7, devices, root, FALSE)))
    }
}
test_replay()
cat("PASS graph order, binary hashes, layout checks, staged t-SNE calls and clock\n")
