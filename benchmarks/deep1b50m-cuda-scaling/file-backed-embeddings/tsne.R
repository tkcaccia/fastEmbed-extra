# Figure 6, one fresh R process per width. Source export-fixed.R first when
# calling run_tsne() interactively. No embeddings are reused between methods.

timed_tsne <- function(x, k, devices, dest, api = list(
        repair = fastEmbedR::repair_embedding_neighbors,
        pca = fastEmbedR::pca, tsne = fastEmbedR::tsne),
        clock = function() proc.time()[["elapsed"]]) {
    # Resolve delayed arguments before counting the three stages.
    force(x)
    force(k)
    force(api)
    force(devices)
    force(dest)
    start <- clock()
    repaired <- api$repair(x, k, slots = 2L, memory_limit = fixed_limit, n.cores = 8L)
    after_repair <- clock()
    pc <- api$pca(x = x, ncomp = 2L, tsne_init = TRUE,
        output = file.path(dest, "pca.f32"), backend = "cuda", seed = 42L,
        devices = devices, storage = "file_backed", memory_limit = fixed_limit,
        n.cores = 8L, checkpoint = FALSE)
    after_pca <- clock()
    fit <- api$tsne(data = repaired, perplexity = 30, devices = devices,
        Y_init = pc$tsne_init, seed = 42L, storage = "file_backed", backend = "cuda",
        n.cores = 8L, early_exaggeration_iter = 250L, n_iter = 500L,
        learning_rate = x$nrow / 12, memory_limit = fixed_limit,
        output = file.path(dest, "xy.f32"), checkpoint = TRUE, resume = FALSE)
    end <- clock()
    list(fit = fit, pca = pc, repaired_rows = length(repaired$neighbor_corrections$rows),
        wall_s = end - start, repair_s = after_repair - start,
        pca_s = after_pca - after_repair, optimizer_s = end - after_pca)
}

check_tsne <- function(z, n, devices, dest, historical) {
    pc <- z$pca
    fit <- z$fit
    p <- fit$parameters
    r <- fit$resources
    width <- length(devices)
    route <- if (width == 1L) "native_cuda_fft_compact_knn_ids" else
        "native_cuda_fft_graph_coordinated_nccl"
    stopifnot(identical(pc$backend, "cuda"), identical(pc$method, "streamed_covariance"),
        identical(as.integer(pc$gpu_devices), devices),
        identical(fit$backend, route), identical(fit$mode, "out_of_core_graph"),
        identical(fit$optimizer, "fft_grid_cuda_cufft"), isTRUE(p$n.cores == 8L),
        isTRUE(p$early_exaggeration == 12), isTRUE(p$exaggeration == 1),
        identical(fit$path, file.path(dest, "xy.f32")),
        identical(as.integer(fit$gpu_devices), devices),
        isTRUE(fit$nrow == n), isTRUE(fit$ncol == 2L),
        isTRUE(p$early_exaggeration_iter == 250L), isTRUE(p$n_iter == 500L),
        isTRUE(p$resumed_from_iteration == 0L), isTRUE(p$checkpoint_every == 100L),
        isTRUE(p$graph_edge_positions == 30 * n),
        isTRUE(all.equal(p$learning_rate, n / 12)),
        identical(as.double(r$per_device_attraction_edges), rep(30 * n * 750 / width, width)),
        isTRUE(r$estimated_peak_ram_bytes > 0), isTRUE(r$estimated_peak_vram_bytes > 0),
        isTRUE(r$estimated_peak_ram_bytes <= fixed_limit$ram),
        isTRUE(r$estimated_peak_vram_bytes <= fixed_limit$vram))
    if (width > 1L) stopifnot(identical(as.double(pc$fit_device_rows), rep(n / width, width)),
        identical(as.double(pc$resources$projection_device_rows), rep(n / width, width)))
    if (historical) stopifnot(z$repaired_rows == 17309L, isTRUE(r$neighbor_corrections_applied))
    invisible(TRUE)
}

run_tsne <- function(data, ids, distances, cards, dest) {
    n <- 50000000L
    stopifnot(.Platform$endian == "little",
        requireNamespace("fastEmbedR", quietly = TRUE),
        requireNamespace("faissR", quietly = TRUE), !file.exists(dest))
    devices <- fixed_devices(cards)
    packages <- fixed_builds()
    check_cuda_width(devices)
    inp <- fixed_inputs(data, ids, distances, n)
    x <- if (inp$format == "fbin") fastEmbedR::massive_matrix(inp$data, format = "fbin") else
        fastEmbedR::massive_matrix(inp$data, n, 96L, format = "f32")
    k <- fastEmbedR::massive_knn_graph(inp$prefix, n, 30L, access = "stream")
    stopifnot(x$nrow == n, x$ncol == 96L, isTRUE(k$validated),
        identical(k$storage, "fixed_knn"), isTRUE(k$n_edges == 30 * n),
        is.null(k$neighbor_repair), is.null(k$neighbor_corrections),
        dir.create(dest, mode = "0700"))
    dest <- normalizePath(dest)
    invisible(gc())
    before <- fixed_process()
    cat("BEGIN tsne", sprintf("%.6f", as.numeric(Sys.time())), "\n")
    flush(stdout())
    z <- timed_tsne(x, k, devices, dest)
    cat("END tsne", sprintf("%.6f", as.numeric(Sys.time())), "\n")
    flush(stdout())
    after <- fixed_process()
    stopifnot(identical(packages, fixed_builds()))
    stopifnot(identical(inp$stamp, file.info(rownames(inp$stamp))[names(inp$stamp)]),
        z$wall_s > 0, is.na(after[3L]) || after[3L] <= fixed_limit$ram)
    check_tsne(z, n, devices, dest, inp$historical)
    receipt <- c(z[c("wall_s", "repair_s", "pca_s", "optimizer_s", "repaired_rows")],
        list(method = "tsne", n = n, k = 30L, perplexity = 30L, seed = 42L,
            workers = 8L, devices = devices, packages = packages, limit = fixed_limit,
            graph = inp$graph, feature_sha256 = inp$feature_sha256,
            route = z$fit$backend, iterations = 750L,
            peak_rss_bytes = unname(after[3L]), io = as.list((after - before)[1:2]),
            estimated_vram_bytes = z$fit$resources$estimated_peak_vram_bytes,
            initial = fixed_layout(z$pca$tsne_init$path, n),
            layout = fixed_layout(z$fit$path, n)))
    path <- file.path(dest, "fit.json")
    jsonlite::write_json(receipt, paste0(path, ".part"), auto_unbox = TRUE,
        digits = NA, pretty = TRUE, na = "null")
    stopifnot(file.rename(paste0(path, ".part"), path))
    invisible(receipt)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    if (length(args) != 5L)
        stop("Usage: Rscript tsne.R DATA_FBIN IDS_U32 DISTANCES_F32 GPUS OUTPUT_DIR")
    script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
    source(file.path(dirname(script), "export-fixed.R"), local = TRUE, chdir = TRUE)
    do.call(run_tsne, as.list(args))
}
