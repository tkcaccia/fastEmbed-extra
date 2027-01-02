# Figure 6 measures both public calls on the resident graph. Nothing outside
# the package constructs an initial layout, repairs edges or picks the optimizer.
call_tsne <- function(x, graph, devices, workers, seed) {
    fastEmbedR::tsne(x, nn = graph, perplexity = 30, backend = "cuda",
        devices = if (length(devices) > 1L) devices else NULL,
        n.cores = workers, seed = seed)
}

call_umap <- function(x, graph, devices, workers, seed) {
    fastEmbedR::umap(x, nn = graph, n_neighbors = 30L, backend = "cuda",
        devices = devices, n.cores = workers, seed = seed)
}

verify_tsne <- function(cfg, n, devices) {
    stopifnot(isTRUE(cfg$perplexity == 30), isTRUE(cfg$n_neighbors == 30),
        isTRUE(cfg$early_exaggeration_iter_actual == 250),
        isTRUE(cfg$n_iter_actual == 500), isTRUE(cfg$max_iter_actual == 750),
        isTRUE(startsWith(cfg$init, "pca")), cfg$init_backend %in% c("cuda_native_rsvd", "cuda_raft_tsvd"))
    if (length(devices) == 1L) {
        stopifnot(identical(cfg$optimizer, "opentsne_fitsne_fft_grid_native_cuda"),
            identical(cfg$probabilities, "implicit_uniform_cuda"))
    } else {
        edges <- cfg$per_device_attraction_edges
        stopifnot(identical(cfg$optimizer, "cuda_resident_coordinated_nccl"),
            identical(as.integer(cfg$gpu_devices), devices),
            identical(cfg$probabilities, "implicit_uniform_cuda_shards"),
            length(edges) == length(devices), all(edges > 0),
            sum(as.double(edges)) == 30 * n,
            identical(cfg$fft_ownership, "coordinator_global_fft"))
    }
}

verify_umap <- function(cfg, n, devices) {
    optimizer <- if (length(devices) == 1L) "cuda_resident_umap_coordinated" else
        "cuda_resident_umap_coordinated_nccl"
    visits <- cfg$per_device_edge_visits
    stopifnot(identical(cfg$optimizer, optimizer),
        identical(as.integer(cfg$gpu_devices), devices),
        length(visits) == length(devices), all(is.finite(visits)), all(visits > 0),
        isTRUE(cfg$n_epochs == 200L), identical(cfg$graph_mode, "fuzzy"),
        isTRUE(cfg$knn_n_neighbors == 30L), isTRUE(cfg$graph_nnz > 0),
        identical(cfg$init_backend, "cuda_wide_csr_diffusion"),
        !isTRUE(cfg$initialization_reuse_hit),
        isTRUE(cfg$initialization_elapsed_sec > 0),
        isTRUE(cfg$optimization_elapsed_sec > 0))
    build <- cfg$graph_build
    stopifnot(isTRUE(build$membership_rows_solved == n),
        isTRUE(build$membership_parameters_reused),
        length(build$device_edges) == length(devices), all(build$device_edges > 0),
        sum(build$device_edges) == cfg$graph_nnz,
        build$routing %in% c("cuda_local", "cuda_exchange", "host_tiles"),
        identical(cfg$graph_cache$graph_cache_mode, "retained_device_csr"))
}

benchmark_embedding <- function(method, x, graph, devices,
                                workers = 8L, seed = 42L) {
    devices <- .resident_inputs(x, graph, devices, workers, seed)
    run <- switch(method, tsne = call_tsne, umap = call_umap,
        stop("Unknown embedding"))
    time_embedding(method, x, graph, devices, workers, seed, run)
}

time_embedding <- function(method, x, graph, devices, workers, seed, run) {
    set.seed(seed)
    start <- proc.time()[["elapsed"]]
    fit <- run(x, graph, devices, workers, seed)
    seconds <- proc.time()[["elapsed"]] - start
    cfg <- fit$parameters
    cfg <- cfg[!duplicated(names(cfg))]
    n <- nrow(x)
    stopifnot(identical(dim(fit$layout), c(n, 2L)),
        identical(cfg$nn_engine, "supplied"), identical(cfg$backend, "cuda"),
        !isTRUE(cfg$cpu_fallback), !isTRUE(cfg$landmarks),
        is.matrix(fit$timings), "elapsed" %in% colnames(fit$timings))
    if (method == "tsne") verify_tsne(cfg, n, devices)
    else verify_umap(cfg, n, devices)
    stages <- fit$timings[, "elapsed"]
    if (method == "tsne") stopifnot(isTRUE(stages[["initialization"]] > 0))
    # The public call labels a supplied-neighbor check "knn". The actual
    # search ran once before this timer. Keep the checking time in the fit.
    names(stages)[names(stages) == "knn"] <- "supplied_graph_handling"
    stopifnot(all(is.finite(stages)), all(stages >= 0))
    cfg$timing_scope <- paste("Resident", method,
        "from supplied KNN including native initialization and optimization")
    list(layout = fit$layout, config = cfg, stages = as.list(stages),
        seconds = seconds, repair = cfg$neighbor_repair)
}
