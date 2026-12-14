# Two-GPU resident fastEmbedR comparator for a source-locked runtime.
# CUDA_VISIBLE_DEVICES and the CPU affinity are set by the controller.

clock_seconds <- function() unname(proc.time()[["elapsed"]])

exact_count <- function(value, label, minimum = 1, maximum = .Machine$integer.max) {
    if (!is.numeric(value) || length(value) != 1L || !is.finite(value) ||
        value < minimum || value > maximum || value != floor(value)) {
        stop("Invalid ", label, ".", call. = FALSE)
    }
    as.integer(value)
}

checked_file <- function(path, bytes) {
    if (!is.character(path) || length(path) != 1L || is.na(path) ||
        !isTRUE(file.info(path)$size == bytes)) {
        stop("Missing file or incorrect byte extent: ", path, call. = FALSE)
    }
    path
}

write_result <- function(result, path) {
    item <- paste0(path, ".part")
    on.exit(unlink(item))
    jsonlite::write_json(result, item, auto_unbox = TRUE, pretty = TRUE,
        digits = NA, na = "null", null = "null")
    if (file.exists(path) || !file.rename(item, path)) stop("Cannot publish ", path)
}

phase_clock <- function(case) {
    times <- new.env(parent = emptyenv())
    times$values <- numeric()
    mark <- function(name) {
        path <- file.path(case, "phase")
        temporary <- paste0(path, ".part")
        writeLines(name, temporary)
        stopifnot(file.rename(temporary, path))
        cat(sprintf("%.6f\t%s\n", as.numeric(Sys.time()), name),
            file = file.path(case, "phases.tsv"), append = TRUE)
    }
    stage <- function(name, expr, timed_fit = FALSE) {
        mark(name)
        if (timed_fit) {
            active <- file.path(case, "call.active")
            stopifnot(file.create(active))
            on.exit(unlink(active))
        }
        start <- clock_seconds()
        value <- force(expr)
        times$values[name] <- clock_seconds() - start
        value
    }
    list(stage = stage, mark = mark, values = function() as.list(times$values))
}

checksum <- function(path) {
    output <- system2("sha256sum", c("--", shQuote(path)), stdout = TRUE)
    hash <- sub(" .*", "", output)
    stopifnot(length(hash) == 1L, grepl("^[0-9a-f]{64}$", hash))
    hash
}

read_audit_rows <- function(path, n) {
    rows <- utils::read.csv(path)$row
    if (!is.numeric(rows) || !length(rows) || anyNA(rows) ||
        any(rows < 1 | rows > n | rows != floor(rows)) || anyDuplicated(rows)) {
        stop("Invalid fixed KNN audit rows.", call. = FALSE)
    }
    as.integer(rows)
}

write_neighbors <- function(ids, rows, path) {
    k <- ncol(ids)
    selected <- ids[rows, , drop = FALSE]
    utils::write.csv(data.frame(row = rep(rows, each = k),
        rank = rep(seq_len(k), length(rows)), neighbor = c(t(selected))),
        path, row.names = FALSE)
}

export_knn <- function(graph, prefix, n, k, chunk = 16384L) {
    expected <- c(n, k)
    stopifnot(is.integer(graph$indices),
        identical(dim(graph$indices), expected),
        inherits(graph$distances, "float32"),
        identical(dim(graph$distances), expected))
    paths <- paste0(prefix, c(".indices.u32", ".distances.f32"))
    temporary <- paste0(paths, ".part")
    if (any(file.exists(c(paths, temporary)))) stop("KNN output already exists.")
    on.exit(unlink(temporary), add = TRUE)
    index_output <- file(temporary[[1L]], "wb")
    on.exit(if (isOpen(index_output)) close(index_output), add = TRUE)
    distance_output <- file(temporary[[2L]], "wb")
    on.exit(if (isOpen(distance_output)) close(distance_output), add = TRUE)
    for (first in seq.int(1L, n, by = chunk)) {
        rows <- seq.int(first, length.out = min(chunk, n - first + 1L))
        ids <- graph$indices[rows, , drop = FALSE]
        distances <- float::dbl(graph$distances[rows, , drop = FALSE])
        row_offset <- as.double(n) * (seq_along(rows) - 1L)
        stopifnot(!anyNA(ids), all(ids >= 1L & ids <= n), all(ids != rows),
            anyDuplicated(as.double(ids) + row_offset) == 0L,
            all(is.finite(distances) & distances >= 0),
            all(distances[, -1L] >= distances[, -k]))
        writeBin(c(t(ids)), index_output, size = 4L, endian = "little")
        writeBin(c(t(distances)), distance_output, size = 4L, endian = "little")
    }
    flush(index_output)
    flush(distance_output)
    stopifnot(all(file.info(temporary)$size == 4 * as.double(n) * k))
    if (!file.rename(temporary[[1L]], paths[[1L]])) stop("Cannot publish KNN IDs.")
    if (!file.rename(temporary[[2L]], paths[[2L]])) {
        unlink(paths[[1L]])
        stop("Cannot publish KNN distances.")
    }
    list(indices_path = paths[[1L]], distances_path = paths[[2L]],
        dtype = "uint32", distance_dtype = "float32", index_base = 1L,
        rows = n, k = k, finite = TRUE, nonself = TRUE, distinct = TRUE,
        sorted = TRUE, rows_audited = n, bytes_per_file = 4 * as.double(n) * k)
}

materialize_knn <- function(graph, n, k, read_rows, chunk = 65536L) {
    indices <- matrix(0L, n, k)
    bits <- matrix(0L, n, k)
    for (first in seq.int(1L, n, by = chunk)) {
        count <- min(chunk, n - first + 1L)
        rows <- seq.int(first, length.out = count)
        block <- read_rows(graph$indices_path, graph$distances_path, n, k,
            n, first, count, 128 * 2^20)
        indices[rows, ] <- block$indices
        bits[rows, ] <- methods::slot(float::fl(block$distances), "Data")
    }
    resident <- list(indices = indices, distances = methods::new("float32", Data = bits),
        index_base = 1L, exclude_self = TRUE, metric = "euclidean")
    if (!is.null(graph$neighbor_corrections)) {
        patch <- graph$neighbor_corrections
        slots <- graph$neighbor_repair$slots
        resident <- fastEmbedR:::embedding_neighbor_repair_matrix(resident,
            list(rows = patch$rows, idx = patch$ids, dist = patch$distances),
            seq.int(k - slots + 1L, k),
            fastEmbedR:::massive_memory_bytes("available"))
    }
    resident$neighbor_repair <- graph$neighbor_repair
    resident
}

read_initialization <- function(path, n, chunk = 250000L) {
    checked_file(path, 8 * as.double(n))
    stream <- file(path, "rb")
    on.exit(close(stream))
    layout <- matrix(0, n, 2L)
    for (first in seq.int(1L, n, by = chunk)) {
        count <- min(chunk, n - first + 1L)
        part <- readBin(stream, "double", 2L * count, size = 4L, endian = "little")
        stopifnot(length(part) == 2L * count, all(is.finite(part)))
        layout[seq.int(first, length.out = count), ] <- matrix(part, ncol = 2L, byrow = TRUE)
    }
    layout
}

export_layout <- function(layout, path, n, chunk = 250000L) {
    stopifnot(identical(dim(layout), c(n, 2L)))
    temporary <- paste0(path, ".part")
    if (file.exists(path) || file.exists(temporary)) stop("Layout already exists.")
    on.exit(unlink(temporary), add = TRUE)
    stream <- file(temporary, "wb")
    on.exit(if (isOpen(stream)) close(stream), add = TRUE)
    ranges <- rbind(c(Inf, Inf), c(-Inf, -Inf))
    for (first in seq.int(1L, n, by = chunk)) {
        rows <- seq.int(first, length.out = min(chunk, n - first + 1L))
        block <- layout[rows, , drop = FALSE]
        if (inherits(block, "float32")) block <- float::dbl(block)
        stopifnot(all(is.finite(block)), all(abs(block) <= 3.4028234663852886e38))
        ranges[1L, ] <- pmin(ranges[1L, ], apply(block, 2L, min))
        ranges[2L, ] <- pmax(ranges[2L, ], apply(block, 2L, max))
        writeBin(c(t(block)), stream, size = 4L, endian = "little")
    }
    flush(stream)
    checked_file(temporary, 8 * as.double(n))
    if (!file.rename(temporary, path)) stop("Cannot publish resident layout.")
    list(rows = n, dimensions = 2L, bytes = 8 * as.double(n),
        dtype = "float32", finite = TRUE, minimum = unname(ranges[1L, ]),
        maximum = unname(ranges[2L, ]))
}

benchmark_knn <- function(p, n, k, workers, devices, input, clock) {
    audit_rows <- read_audit_rows(p$audit_rows, n)
    input_data <- clock$stage("input_load", fastEmbedR:::massive_read_rows_cpp(
        input, 1L, n, 4 * as.double(n) * input$ncol, float32 = TRUE))
    stopifnot(inherits(input_data, "float32"))
    requested <- if (length(devices) == 1L) NULL else devices
    graph <- clock$stage("knn", fastEmbedR::precompute_knn(input_data, k,
        metric = "euclidean", backend = "cuda", n.cores = workers,
        storage = "resident", target_recall = .99, devices = requested), timed_fit = TRUE)
    engine <- graph$backend_used %||% attr(graph, "resolved_backend") %||% graph$engine
    expected <- if (length(devices) == 1L) "cuda_cuvs_cagra" else
        "cuda_cuvs_multi_cagra"
    if (length(engine) != 1L || !grepl("cuda|gpu", engine) ||
        !identical(graph$knn_provider, "faissR") || isTRUE(graph$cpu_fallback)) {
        stop("No verified resident CUDA KNN route: ", paste(engine, collapse = ", "))
    }
    if (n == 50000000L && !identical(engine, expected)) {
        stop("Deep1B 50M selected ", engine, " instead of ", expected, ".")
    }
    stopifnot(identical(as.integer(graph$devices %||% 0L), devices))
    by_device <- if (length(devices) == 1L) n else graph$search_timing$device_query_rows
    shard_rows <- if (length(devices) == 1L) n else graph$shard_rows
    if (identical(engine, "cuda_cuvs_multi_cagra")) {
        stopifnot(length(by_device) == length(devices), all(by_device > 0),
            length(shard_rows) == length(devices), sum(shard_rows) == n,
            all(shard_rows > 0))
    }
    metadata <- graph[c("build_seconds", "knn_search_seconds", "search_seconds",
                       "search_timing", "cagra_settings", "knn_selection", "build_timing")]
    if (fastEmbedR:::fastembedr_is_gpu_knn(graph)) {
        graph <- clock$stage("knn_host_output",
            fastEmbedR:::fastembedr_gpu_knn_to_host(graph), timed_fit = TRUE)
    }
    if (!inherits(graph$distances, "float32")) {
        graph$distances <- float::fl(graph$distances)
    }
    elapsed <- clock$values()
    rm(input_data)
    receipts <- clock$stage("graph_export", export_knn(graph, p$knn_prefix, n, k))
    clock$stage("audit_rows", write_neighbors(graph$indices, audit_rows,
        file.path(p$case, "neighbors.csv")))
    code <- clock$stage("graph_digest",
        vapply(c(receipts$indices_path, receipts$distances_path), checksum,
            character(1L), USE.NAMES = FALSE))
    receipts$indices_sha256 <- code[[1L]]
    receipts$distances_sha256 <- code[[2L]]
    list(actual_backend = engine,
        fit_seconds = elapsed$knn + (elapsed$knn_host_output %||% 0),
        timing_scope = "Public precompute_knn after resident float32 input loading",
        metric = "euclidean", requested_recall = .99, knn_provider = "faissR",
        devices = as.list(devices), per_device_work = as.list(by_device),
        device_reference_rows = as.list(shard_rows),
        graph_export = receipts, build_seconds = metadata$build_seconds,
        search_seconds = metadata$knn_search_seconds %||% metadata$search_seconds,
        query_merge_seconds = metadata$search_timing$host_merge_seconds,
        settings = metadata$cagra_settings, selection = metadata$knn_selection,
        search_timing = metadata$search_timing, build_timing = metadata$build_timing)
}

benchmark_umap <- function(p, n, k, workers, devices, input, clock, helper) {
    raw <- clock$stage("graph_validation", fastEmbedR::massive_knn_graph(
        p$knn_prefix, n, k))
    repaired <- clock$stage("neighbor_repair", helper$prepare_embedding_neighbors(
        input, raw, "umap", "available", workers))
    patch <- tempfile("repair-patch-", tmpdir = p$case)
    on.exit(unlink(patch), add = TRUE)
    repair_sha <- clock$stage("repair_digest", {
        saveRDS(repaired$graph$neighbor_corrections, patch, compress = FALSE, version = 3L)
        checksum(patch)
    })
    resident <- clock$stage("graph_materialization", materialize_knn(
        repaired$graph, n, k, fastEmbedR:::massive_read_knn_rows_cpp))
    helper$check_embedding_neighbors(repaired$audit, resident$neighbor_repair)
    init <- clock$stage("initialization_load", read_initialization(p$init, n))
    admission <- new.env(parent = asNamespace("fastEmbedR"))
    sys.source(file.path(dirname(helper$entry_script), "coordinated-umap-admission.R"),
        envir = admission)
    preparation <- admission$umap_cuda_initialized_csr_bytes(n, k, workers,
        list(input_bytes = 8 * as.double(n) * k, dimensions = 2L,
            devices = length(devices)))
    resource_check <- list(rule = "wide-float32-coordinated-cuda-with-external-init",
        available_ram_bytes = fastEmbedR:::massive_available_ram_bytes(),
        peak_ram_estimate_bytes = preparation$peak_ram_estimate_bytes,
        standard_peak_ram_estimate_bytes = fastEmbedR:::umap_resident_csr_stage_bytes(
            n, k, workers)$peak_ram_estimate_bytes)
    prepared <- clock$stage("fuzzy_graph", admission$prepare_cuda_umap_knn_with_init(
        resident, init, n.cores = workers, devices = devices, graph_mode = "fuzzy"))
    rm(init)
    prepared$config$neighbor_repair <- resident$neighbor_repair
    prepared$config$min_dist <- .1
    prepared$config$learning_rate <- 1
    prepared$config$negative_sample_rate <- 5L
    prepared$config$repulsion_strength <- 1
    rm(resident)
    epochs <- if (is.null(p$epochs)) 200L else exact_count(p$epochs, "UMAP epochs", 2)
    fit <- clock$stage("optimizer", fastEmbedR:::run_resident_umap_multigpu(prepared,
        NULL, 2L, 42L, "cuda", workers, epochs, "fuzzy", devices), timed_fit = TRUE)
    config <- attr(fit, "fastEmbedR_config", exact = TRUE)
    values <- config$per_device_edge_visits
    stopifnot(is.list(config), length(values) == length(devices), all(values > 0),
        identical(as.integer(config$gpu_devices), devices),
        identical(config$optimizer, if (length(devices) == 1L)
            "cuda_resident_umap_coordinated" else "cuda_resident_umap_coordinated_nccl"),
        identical(config$init_backend, "external"),
        isTRUE(config$initialization_reuse_hit),
        identical(config$n_epochs, epochs), identical(config$graph_mode, "fuzzy"),
        isTRUE(all.equal(config$min_dist, .1)),
        isTRUE(all.equal(config$learning_rate, 1)),
        isTRUE(all.equal(config$negative_sample_rate, 5L)))
    helper$check_embedding_neighbors(repaired$audit, config$neighbor_repair)
    output <- file.path(p$case, "layout.f32")
    audit <- clock$stage("coordinate_export", export_layout(fit, output, n))
    fit_seconds <- sum(unlist(clock$values())[c("graph_validation",
        "neighbor_repair", "graph_materialization", "fuzzy_graph",
        "initialization_load", "optimizer")])
    audit$sha256 <- clock$stage("coordinate_digest", checksum(output))
    elapsed <- clock$values()
    list(actual_backend = config$optimizer,
        fit_seconds = fit_seconds,
        timing_scope = paste("KNN import, neighbor repair, fuzzy graph,",
            "initializer load and coordinated optimizer"),
        optimizer_seconds = elapsed$optimizer,
        native_optimizer_seconds = config$optimization_elapsed_sec,
        graph_nnz = config$graph_nnz, graph_offset_dtype = config$graph_offset_dtype,
        memory_admission = resource_check, graph_cache = config$graph_cache,
        synchronization_seconds = config$synchronization_seconds,
        per_device_work = as.list(values), devices = as.list(devices),
        neighbor_repair = repaired$audit, repair_sha256 = repair_sha,
        layout_sha256 = audit$sha256, output_audit = audit,
        settings = list(epochs = epochs, seed = 42L, n_neighbors = k, n_components = 2L,
            graph_mode = "fuzzy", init = "external", min_dist = config$min_dist,
            spread = 1, learning_rate = config$learning_rate,
            negative_sample_rate = config$negative_sample_rate, repulsion_strength = 1))
}

benchmark_pca <- function(p, n, devices, input, clock) {
    x <- clock$stage("input_load", fastEmbedR:::massive_read_rows_cpp(input,
        1L, n, 4 * as.double(n) * input$ncol, float32 = TRUE))
    stopifnot(inherits(x, "float32"))
    fit <- clock$stage("pca", fastEmbedR::pca(x, ncomp = 2L,
        center = TRUE, scale = FALSE, storage = "resident",
        backend = "cuda", devices = devices), timed_fit = TRUE)
    stopifnot(identical(fit$backend, "cuda"),
        identical(as.integer(fit$gpu_devices), devices),
        all(is.finite(fit$loadings)), identical(dim(fit$loadings), c(96L, 2L)),
        max(abs(crossprod(fit$loadings) - diag(2L))) <= 1e-6)
    rows <- as.integer(p$evaluation_rows)
    ref <- sweep(float::dbl(x[rows, , drop = FALSE]), 2L, fit$center) %*%
        fit$loadings
    residual <- max(abs(fit$scores[rows, , drop = FALSE] - ref)) /
        max(1, max(abs(ref)))
    stopifnot(is.finite(residual), residual <= 1e-4)
    layout <- file.path(p$case, "layout.f32")
    audit <- export_layout(fit$scores, layout, n)
    list(actual_backend = fit$engine, fit_seconds = clock$values()$pca,
        timing_scope = "Resident float32 PCA fit and rank-two projection",
        per_device_work = as.list(fit$device_rows$projection),
        device_rows = fit$device_rows, score_relative_error = residual,
        singular_values = fit$singular_values, output_audit = audit,
        layout_sha256 = checksum(layout))
}

benchmark_tsne <- function(p, n, k, workers, devices, input, clock, helper) {
    raw <- clock$stage("graph_validation", fastEmbedR::massive_knn_graph(
        p$knn_prefix, n, k))
    repaired <- clock$stage("neighbor_repair", helper$prepare_embedding_neighbors(
        input, raw, "tsne", "available", workers))
    graph <- clock$stage("graph_materialization", materialize_knn(
        repaired$graph, n, k, fastEmbedR:::massive_read_knn_rows_cpp))
    helper$check_embedding_neighbors(repaired$audit, graph$neighbor_repair)
    init <- clock$stage("initialization_load", read_initialization(p$tsne_init, n))
    early <- if (n == 50000000L) 250L else 5L
    normal <- if (n == 50000000L) 500L else 5L
    fit <- clock$stage("optimizer", fastEmbedR::tsne_knn(graph,
        n_neighbors = k, perplexity = k, n_components = 2L, Y_init = init,
        seed = 42L, backend = "cuda", n.cores = workers,
        early_exaggeration_iter = early, n_iter = normal, max_step_norm = 5,
        negative_gradient_method = "fft",
        devices = if (length(devices) > 1L) devices else NULL), timed_fit = TRUE)
    cfg <- attr(fit, "fastEmbedR_config") %||% attr(fit, "fastEmbedR_opentsne_config")
    engine <- cfg$optimizer %||% cfg$backend
    stopifnot(length(engine) == 1L, grepl("cuda|nccl", engine),
        identical(as.integer(cfg$gpu_devices %||% devices), devices))
    times <- clock$values()
    layout <- file.path(p$case, "layout.f32")
    audit <- export_layout(fit, layout, n)
    list(actual_backend = engine, fit_seconds = sum(unlist(times)),
        timing_scope = "Resident t-SNE from supplied KNN with initialization",
        output_audit = audit, layout_sha256 = checksum(layout),
        per_device_work = as.list(cfg$per_device_attraction_edges),
        native_stage_seconds = cfg$cuda_stage_seconds %||% cfg$stage_seconds,
        early_exaggeration_iter = early, normal_iterations = normal,
        neighbor_repair = repaired$audit)
}

`%||%` <- function(x, y) if (is.null(x)) y else x

main <- function(args) {
    if (length(args) != 1L) stop("Usage: Rscript --vanilla fit.R PLAN.json")
    suppressPackageStartupMessages(library(fastEmbedR))
    p <- jsonlite::fromJSON(args[[1L]])
    stopifnot(is.character(p$method), length(p$method) == 1L,
        p$method %in% c("knn", "pca", "tsne", "umap"),
        is.character(p$case), length(p$case) == 1L)
    case <- normalizePath(p$case, mustWork = TRUE)
    result <- file.path(case, "result.json")
    stopifnot(dir.exists(case), !file.exists(result),
        !file.exists(file.path(case, "phases.tsv")))
    p$case <- case
    n <- exact_count(p$n, "rows", minimum = 31)
    k <- 30L
    dimensions <- exact_count(p$dimensions, "feature dimensions")
    workers <- exact_count(p$cpu_threads, "CPU workers")
    gpu_count <- exact_count(p$gpu_count, "GPU count", maximum = 8)
    devices <- seq_len(gpu_count) - 1L
    actual_devices <- fastEmbedR:::massive_cuda_device_uuids(devices)
    stopifnot(isTRUE(faissR::cuda_available()), isTRUE(faissR::cuvs_available()),
        isTRUE(fastEmbedR:::embedding_cuda_available_cpp()),
        isTRUE(fastEmbedR:::massive_nccl_available_cpp()),
        fastEmbedR:::massive_cuda_device_count_cpp() == gpu_count,
        length(unique(actual_devices)) == gpu_count)
    if (!is.null(p$gpu_uuids))
        stopifnot(identical(toupper(actual_devices), toupper(unlist(p$gpu_uuids))))
    if (!is.character(p$knn_prefix) || length(p$knn_prefix) != 1L ||
        is.na(p$knn_prefix) || !nzchar(p$knn_prefix)) stop("Missing KNN prefix.")
    options(n.cores = workers, memory_limit = NULL, faissR.knn.report_recall_miss = TRUE)
    input <- fastEmbedR::massive_matrix(
        checked_file(p$input, 4 * as.double(n) * dimensions), n, dimensions,
        format = "f32")
    clock <- phase_clock(case)
    script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
    helper <- new.env(parent = globalenv())
    sys.source(file.path(dirname(script), "embedding-neighbors.R"), envir = helper)
    helper$entry_script <- script
    output <- switch(p$method,
        knn = benchmark_knn(p, n, k, workers, devices, input, clock),
        pca = benchmark_pca(p, n, devices, input, clock),
        tsne = benchmark_tsne(p, n, k, workers, devices, input, clock, helper),
        umap = benchmark_umap(p, n, k, workers, devices, input, clock, helper))
    clock$mark("complete")
    write_result(c(list(status = "pass", method = p$method, storage = "resident",
        rows = n, dimensions = dimensions, gpu_count = gpu_count,
        gpu_uuids = as.list(actual_devices), phases = clock$values()), output), result)
}

if (sys.nframe() == 0L) main(commandArgs(TRUE))
