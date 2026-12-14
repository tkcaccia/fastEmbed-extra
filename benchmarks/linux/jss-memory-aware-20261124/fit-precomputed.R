# Compose the pinned package's embedding stages with a supplied KNN graph.
# Build, audit, and persist the KNN in a separate process before calling this.
write_matched_knn_formats <- function(neighbors, directory) {
    ids <- neighbors$indices
    distances <- neighbors$distances
    float32 <- inherits(distances, "float32")
    if (float32) loadNamespace("float")
    stopifnot(is.matrix(ids), is.integer(ids),
        identical(dim(ids), dim(distances)), isTRUE(neighbors$exclude_self))
    stopifnot(dir.create(directory))
    prefix <- file.path(directory, "knn")
    indices_path <- paste0(prefix, ".indices.u32")
    distances_path <- paste0(prefix, ".distances.f32")
    indices_file <- file(indices_path, "wb")
    on.exit(close(indices_file), add = TRUE)
    distances_file <- file(distances_path, "wb")
    on.exit(close(distances_file), add = TRUE)
    for (first in seq.int(1L, nrow(ids), by = 8192L)) {
        rows <- first:min(nrow(ids), first + 8191L)
        block <- distances[rows, , drop = FALSE]
        if (inherits(block, "float32")) block <- float::dbl(block)
        writeBin(as.integer(t(ids[rows, , drop = FALSE])), indices_file,
            size = 4L, endian = "little")
        writeBin(as.vector(t(block)), distances_file, size = 4L,
            endian = "little")
    }
    flush(indices_file)
    flush(distances_file)
    backed <- fastEmbedR::massive_knn_graph(prefix, nrow(ids), ncol(ids))
    neighbors$distances <- if (float32) distances else
        float::fl(distances)
    resident_path <- file.path(directory, "knn.rds")
    saveRDS(neighbors, resident_path, compress = FALSE)
    list(resident_path = resident_path, file_backed = backed)
}

fit_precomputed_embedding <- function(method, data, neighbors, backend,
        workers, seed, output = NULL, memory_limit = "available",
        devices = NULL, perplexity = 10, early = 250L, iterations = 500L) {
    stopifnot(length(method) == 1L, method %in% c("tsne", "umap"))
    clock <- function() proc.time()[["elapsed"]]
    started <- clock()
    if (inherits(neighbors, "fastEmbedR_massive_graph")) {
        fit <- fit_file_backed_embedding(method, data, neighbors, backend,
            workers, seed, output, memory_limit, devices, perplexity, early,
            iterations)
        fit$elapsed <- clock() - started
        return(fit)
    }
    stopifnot(is.null(output))
    fit <- switch(method,
        umap = fastEmbedR::umap(neighbors, backend = backend,
            n.cores = workers, seed = seed, graph_mode = "fuzzy",
            devices = devices, storage = "resident"),
        tsne = fastEmbedR::tsne(neighbors, init_data = data,
            backend = backend, n.cores = workers, seed = seed,
            perplexity = perplexity, affinity_k = ncol(neighbors$indices),
            early_exaggeration_iter = early,
            n_iter = iterations, auto_config = FALSE, devices = devices,
            storage = "resident"))
    elapsed <- clock() - started
    stopifnot(is.matrix(fit$timings), fit$timings["knn", "elapsed"] == 0,
        !is.null(fit$parameters$knn_input_provenance))
    list(fit = fit, elapsed = elapsed, timing = fit$timings,
        knn_source = fit$parameters$knn_input_provenance)
}


configure_metal_umap_initializer <- function(plan) {
    trial <- plan$metal_umap_initializer
    if (is.null(trial)) return(NULL)
    expected <- switch(trial, stock = c("cpu", "cpu_wide_csr_diffusion"),
        cpu_csr = c("cpu_fuzzy_csr", "cpu_wide_csr_diffusion"),
        metal_csr = "metal_csr_diffusion", cpu_mapped = "cpu",
        metal_mapped = "metal")
    mapped <- trial %in% c("cpu_mapped", "metal_mapped")
    storage <- if (mapped) "file_backed" else "resident"
    stopifnot(!is.null(expected), plan$method == "umap",
        plan$backend == "metal", plan$storage == storage,
        is.character(plan$neighbor_manifest_sha256),
        length(plan$neighbor_manifest_sha256) == 1L,
        grepl("^[a-f0-9]{64}$", plan$neighbor_manifest_sha256))
    options(fastEmbedR.metal_umap_init_from_csr = trial == "cpu_csr",
        fastEmbedR.metal_umap_csr_spectral = trial == "metal_csr",
        fastEmbedR.metal_file_spectral = trial == "metal_mapped")
    expected
}

fit_resident_umap_init_trial <- function(neighbors, backend, workers,
        seed, variant) {
    stopifnot(variant %in% c("implicit", "cuda_spectral"))
    started <- proc.time()[["elapsed"]]
    explicit <- identical(variant, "cuda_spectral")
    initialization <- if (explicit) fastEmbedR::umap_init(neighbors,
        n_components = 2L, backend = backend, seed = seed,
        n.cores = workers, graph_mode = "fuzzy") else NULL
    before_fit <- proc.time()[["elapsed"]]
    request <- if (explicit) initialization else neighbors
    layout <- fastEmbedR::umap_knn(request, n_components = 2L,
        backend = backend, seed = seed, n.cores = workers, graph_mode = "fuzzy")
    finished <- proc.time()[["elapsed"]]
    cfg <- attr(layout, "fastEmbedR_config")
    if (explicit) {
        stopifnot(identical(initialization$parameters$init_backend, backend),
            isTRUE(cfg$initialization_reuse_hit),
            identical(cfg$init_backend, backend))
        measured <- initialization$timings
        stages <- setNames(measured$elapsed_sec, measured$stage)
        stopifnot(stages[["knn"]] == 0)
        stages <- c(stages, prepared_fit_and_output = finished - before_fit)
    } else {
        stopifnot(!isTRUE(cfg$initialization_reuse_hit))
        stages <- c(knn = 0, graph = cfg$graph_elapsed_sec,
            initialization = cfg$initialization_elapsed_sec,
            total_fit = finished - started)
    }
    fields <- c("n_epochs", "min_dist", "spread", "learning_rate",
        "repulsion_strength", "negative_sample_rate", "spectral_n_iter",
        "init_scale", "graph_mode", "graph_nnz", "init_backend")
    list(fit = list(layout = layout, parameters = cfg), timing = as.list(stages),
        resident_umap_trial = list(variant = variant,
            initializer_backend = cfg$init_backend,
            reused_initialization = isTRUE(cfg$initialization_reuse_hit),
            actual_optimizer = if (is.null(cfg$optimizer_backend)) cfg$backend
                else cfg$optimizer_backend,
            controls = cfg[intersect(fields, names(cfg))]))
}


fit_file_backed_embedding <- function(method, data, neighbors, backend,
        workers, seed, output, memory_limit, devices, perplexity, early,
        iterations) {
    stopifnot(inherits(data, "fastEmbedR_massive_matrix"),
        neighbors$n_vertices == data$nrow, !is.null(output))
    clock <- function() proc.time()[["elapsed"]]
    paths <- fastEmbedR:::full_backed_pipeline_paths(data, output,
        dimensions = 2L, memory_limit = memory_limit)
    identity <- fastEmbedR:::massive_checkpoint_validated_graph_identity(
        neighbors, c(neighbors$indices_path, neighbors$values_path))
    graph <- switch(method,
        umap = fastEmbedR:::full_backed_umap_graph_stage(neighbors, paths,
            memory_limit, keep_knn = TRUE, workers = workers, state = NULL),
        tsne = fastEmbedR:::full_backed_tsne_graph_stage(neighbors,
            perplexity, paths, memory_limit, workers, keep_knn = TRUE,
            state = NULL))
    started <- clock()
    prepared <- fastEmbedR:::full_backed_pipeline_init(data, init = NULL,
        paths = paths, dimensions = 2L, backend = backend, n.cores = workers,
        seed = seed, memory_limit = memory_limit, devices = devices,
        graph = graph$object, tsne = method == "tsne")
    init_seconds <- clock() - started
    started <- clock()
    fit_workers <- if (backend == "metal") 1L else workers
    fit <- switch(method,
        umap = fastEmbedR::umap(graph$object, init = prepared$layout,
            output = paths$output, backend = backend, n.cores = fit_workers,
            seed = seed, storage = "file_backed", devices = devices,
            memory_limit = memory_limit, cpu_update = if (backend == "cpu" &&
                workers > 1L) "synchronized" else "sgd"),
        tsne = fastEmbedR::tsne(graph$object, Y_init = prepared$layout,
            output = paths$output, backend = backend, n.cores = fit_workers,
            perplexity = perplexity, seed = seed, storage = "file_backed",
            memory_limit = memory_limit, devices = devices,
            early_exaggeration_iter = early, n_iter = iterations))
    optimize_seconds <- clock() - started
    list(fit = fit, knn_source = identity,
        timing = c(knn = 0, graph = graph$seconds, init = init_seconds,
            optimize = optimize_seconds), init_backend = prepared$backend,
        init_method = prepared$method,
        init_iterations = prepared$resources$iterations,
        init_resources = if (method == "umap") prepared$resources,
        affinity = graph$object[c("perplexity", "source_k")],
        optimizer_host_workers_requested = fit_workers)
}
