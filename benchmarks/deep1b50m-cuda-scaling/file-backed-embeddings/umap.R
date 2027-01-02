# Figure 6, one independent process per CUDA width. See export-fixed.R.
umap_rows <- 50000000L

umap_call <- function(knn, dest, cards, run = fastEmbedR::umap) {
    # Explicit 0L selects the same coordinated optimizer as wider runs.
    run(knn, output = dest, storage = "file_backed", backend = "cuda",
        devices = fixed_devices(cards), memory_limit = fixed_limit,
        graph_mode = "fuzzy", seed = 42L, n.cores = 8L,
        checkpoint = FALSE, resume = FALSE)
}

umap_check <- function(fit, dest, cards, historical) {
    devices <- fixed_devices(cards)
    g <- fit$graph
    s <- fit$initialization
    q <- s$resources
    p <- fit$parameters
    r <- fit$resources
    stopifnot(identical(fit$path, dest), isTRUE(fit$nrow == umap_rows),
        isTRUE(fit$ncol == 2L), identical(fit$method, "umap"),
        identical(fit$backend, "cuda"), identical(fit$layout_storage, "device"),
        identical(fit$mode, "out_of_core_graph"),
        identical(fit$optimizer, "synchronized_cuda_nccl"),
        identical(fit$native_backend_used, "native_cuda_umap_coordinated_nccl"),
        identical(as.integer(fit$gpu_devices), devices),
        identical(as.integer(p$devices), devices),
        length(p$gpu_identity) == length(devices),
        !anyNA(p$gpu_identity), all(nzchar(p$gpu_identity)),
        !anyDuplicated(tolower(p$gpu_identity)),
        isTRUE(g$validated), isTRUE(g$symmetrized), is.null(g$neighbor_repair),
        identical(g$storage, "reciprocal"), isTRUE(g$source_k == 30),
        isTRUE(g$n_vertices == umap_rows), isTRUE(g$n_edges > 0),
        identical(g$weight_method, "umap_fuzzy_union"),
        identical(p$graph_storage, "reciprocal"), identical(p$graph_mode, "fuzzy"),
        isTRUE(p$spectral_compression), identical(s$backend, "cuda"),
        identical(s$layout$path, file.path(dirname(dest), "xy.fuzzy.spectral.f32")),
        identical(q$basis_residency, "cuda"), isTRUE(q$reciprocal_graph),
        identical(q$backend_used, "native_cuda_partially_cached_spectral"),
        isTRUE(q$iterations == 50), isTRUE(q$resumed_iterations == 0),
        isTRUE(q$cuda_workspace_estimate_bytes <= fixed_limit$vram),
        isTRUE(q$memory_bytes_estimate <= fixed_limit$ram),
        isTRUE(r$estimated_peak_ram_bytes <= fixed_limit$ram))
    expected <- c(n_epochs = 200, negative_sample_rate = 5, seed = 42,
        n.cores = 8, learning_rate = 1, min_dist = 0.1, repulsion_strength = 1,
        resumed_from_epoch = 0, checkpoint_every = 0)
    stopifnot(all(vapply(names(expected), function(k)
        isTRUE(p[[k]] == expected[[k]]), TRUE)))
    active <- r$owner_active_edges
    visits <- r$per_device_edge_visits
    cache <- as.double(r$per_device_graph_cache_bytes)
    stopifnot(isTRUE(r$reciprocal_graph), length(active) == length(devices),
        length(visits) == length(devices), length(cache) == length(devices),
        all(is.finite(active) & active > 0), all(visits == 200 * active),
        isTRUE(r$active_directed_edges == sum(active)),
        isTRUE(fit$updates$edge_visits == sum(visits)),
        isTRUE(r$device_buffer_bytes > 0), all(is.finite(cache) & cache >= 0),
        all(cache + r$device_buffer_bytes <= fixed_limit$vram))
    if (historical) {
        stopifnot(g$n_edges == 2599713606, sum(active) == 2591816408)
    }
    TRUE
}

run_umap <- function(data, ids, distances, cards, out) {
    devices <- fixed_devices(cards)
    stopifnot(.Platform$endian == "little", !file.exists(out),
        requireNamespace("jsonlite", quietly = TRUE),
        requireNamespace("fastEmbedR", quietly = TRUE),
        requireNamespace("faissR", quietly = TRUE))
    packages <- fixed_builds()
    check_cuda_width(devices)
    inputs <- fixed_inputs(data, ids, distances, umap_rows)
    stopifnot(dir.create(out, mode = "0700"))
    out <- normalizePath(out, mustWork = TRUE)
    dest <- file.path(out, "xy.f32")
    t0 <- proc.time()[["elapsed"]]
    knn <- fastEmbedR::massive_knn_graph(inputs$prefix, umap_rows, 30L,
                                        access = "stream")
    imported <- proc.time()[["elapsed"]] - t0
    stopifnot(isTRUE(knn$validated), identical(knn$storage, "fixed_knn"),
        identical(knn$metric, "euclidean"), isTRUE(knn$n_edges == 30 * umap_rows),
        identical(knn$index_dtype, "uint32"), identical(knn$value_dtype, "float32"),
        is.null(knn$neighbor_repair), is.null(knn$neighbor_corrections))
    stamp <- function(tag) {
        cat(tag, "umap", sprintf("%.6f", as.numeric(Sys.time())), "\n")
        flush(stdout())
    }
    invisible(gc())
    before <- fixed_process()
    stamp("BEGIN")
    t0 <- proc.time()
    fit <- umap_call(knn, dest, cards)
    elapsed <- proc.time() - t0
    stamp("END")
    after <- fixed_process()
    stopifnot(identical(packages, fixed_builds()))
    stopifnot(elapsed[["elapsed"]] > 0, umap_check(fit, dest, cards, inputs$historical),
        identical(inputs$stamp, file.info(rownames(inputs$stamp))[names(inputs$stamp)]),
        is.na(after[3L]) || after[3L] <= fixed_limit$ram)
    spectral <- fit$initialization$resources
    spectral$output <- NULL
    spectral$stage_seconds <- as.list(spectral$stage_seconds)
    params <- fit$parameters
    params$gpu_identity <- NULL
    start <- fixed_layout(fit$initialization$layout$path, umap_rows)
    xy <- fixed_layout(dest, umap_rows)
    io <- (after - before)[c("read_bytes", "write_bytes")]
    result <- list(method = "umap", width = length(devices), n = umap_rows,
        k = 30L, seed = 42L, workers = 8L, devices = devices, epochs = 200L,
        packages = packages,
        feature_sha256 = inputs$feature_sha256, graph = inputs$graph,
        limit = fixed_limit, import_excluded_s = imported,
        wall_s = elapsed[["elapsed"]], cpu_s = sum(elapsed[1:2]),
        peak_rss_bytes = after[["peak_rss_bytes"]], io = as.list(io),
        route = fit$native_backend_used, params = params,
        graph_entries = fit$graph$n_edges, graph_s = fit$graph_seconds,
        spectral_s = fit$initialization$seconds, spectral = spectral,
        native_stage_s = as.list(fit$stage_seconds), optimizer = fit$resources,
        initial = start, layout = xy,
        matches_figure6_layout = inputs$historical && identical(xy$sha256,
            "8aead041459aa717895b0555b58c9ff757c0a4b376b5ed021bc8bad59ace221a"))
    tmp <- file.path(out, "fit.json.part")
    jsonlite::write_json(result, tmp, auto_unbox = TRUE, digits = NA,
        na = "null", null = "null", pretty = TRUE)
    stopifnot(file.rename(tmp, file.path(out, "fit.json")))
    cat("OK file-backed CUDA UMAP on", length(devices), "device(s)\n")
    invisible(result)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    if (length(args) != 5L)
        stop("Usage: Rscript umap.R DATA_FBIN IDS_U32 DISTANCES_F32 GPUS OUTPUT_DIR")
    script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
    source(file.path(dirname(normalizePath(script)), "export-fixed.R"), local = TRUE, chdir = TRUE)
    do.call(run_umap, as.list(args))
}
