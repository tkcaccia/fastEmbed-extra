args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
p <- jsonlite::fromJSON(args[[1L]])
here <- normalizePath(args[[2L]])
sys.source(file.path(here, "embedding-neighbors.R"), envir = environment())
ns <- asNamespace("fastEmbedR")
clock <- function() proc.time()[["elapsed"]]
`%||%` <- function(value, default) if (is.null(value)) default else value
memory_argument <- function() {
    if (p$backend == "cuda") p$memory_policy else p$memory_policy$ram
}

put <- function(x, output) {
    file <- file.path(p$case, output)
    stopifnot(!file.exists(file))
    jsonlite::write_json(x, paste0(file, ".part"), auto_unbox = TRUE,
        pretty = TRUE, digits = NA, na = "null", null = "null")
    stopifnot(file.rename(paste0(file, ".part"), file))
}

input_view <- function() {
    data <- fastEmbedR::massive_matrix(p$reference$path, format = "fbin")
    stopifnot(data$nrow == p$reference$source_rows, data$ncol == 96L)
    ns$massive_matrix_rows(data, 1L, p$rows)
}

expect_libraries <- function() {
    names <- c("gpuinfo", "faissR", "fastEmbedR")
    for (name in names) {
        stopifnot(dirname(normalizePath(find.package(name))) == p$library)
    }
}

backend <- function(actual, requested) {
    stopifnot(is.character(actual), length(actual) > 0L,
        any(grepl(requested, actual, fixed = TRUE)))
}

knn_time <- function(data) {
    if (p$backend == "metal") options(faissR.metal_cagra_nn_descent = TRUE)
    set.seed(42L)
    started <- clock()
    graph <- fastEmbedR::precompute_knn(data, k = 30L, backend = p$backend,
        storage = "file_backed", output = p$graph_prefix,
        memory_limit = memory_argument(), n.cores = p$workers,
        target_recall = p$target_recall, devices = p$devices)
    elapsed <- clock() - started
    engine <- graph$backend_used %||% graph$execution_backend %||% graph$backend
    backend(engine, p$backend)
    stopifnot(graph$n_vertices == p$rows, graph$k == 30L,
        identical(graph$knn_provider, "faissR"))
    put(list(actual_backend = engine, method = graph$method,
        builder = graph$cagra_settings$builder %||% graph$cagra_settings$build_algo,
        selection = graph$knn_selection, cagra_settings = graph$cagra_settings,
        seconds = elapsed, resources = graph$resources,
        indices_path = graph$indices_path,
        distances_path = graph$values_path %||% graph$distances_path), "knn.json")
    if (p$require_cagra) stopifnot(grepl("cagra", graph$method, fixed = TRUE))
}

exact_recall <- function(data) {
    rows <- as.double(p$exact_knn_rows)
    started <- clock()
    truth <- ns$faissr_matrix_knn_batch_cpp(data, data, rows, 30L, "cpu",
        "stream_exact", 250000L, 5 * 1024^3, 8L, TRUE)
    stopifnot(isTRUE(truth$exact),
        identical(dim(truth$indices), c(length(rows), 30L)))
    ids <- file(paste0(p$graph_prefix, ".indices.u32"), "rb")
    on.exit(close(ids))
    hits <- vapply(seq_along(rows), function(i) {
        seek(ids, (rows[i] - 1) * 120, "start")
        found <- readBin(ids, "integer", 30L, size = 4L, endian = "little")
        stopifnot(length(found) == 30L, !anyDuplicated(found),
            all(found >= 1L & found <= p$rows & found != rows[i]))
        sum(found %in% truth$indices[i, ])
    }, integer(1L))
    put(list(mean_recall = mean(hits / 30), target = .99,
        rows = as.list(rows), hits = as.list(hits), query_count = length(rows),
        full_reference_rows = p$rows, seconds = clock() - started), "recall.json")
}

load_resident <- function(saved) {
    n <- as.integer(saved$n_vertices)
    k <- as.integer(saved$k)
    ids <- matrix(0L, n, k)
    values <- matrix(0L, n, k)
    for (first in seq.int(1L, n, by = 32768L)) {
        count <- min(n - first + 1L, 32768L)
        rows <- seq.int(first, length.out = count)
        tile <- ns$massive_read_knn_rows_cpp(saved$indices_path,
            saved$values_path, n, k, n, first, count, 128e6)
        ids[rows, ] <- tile$indices
        values[rows, ] <- float::fl(tile$distances)@Data
    }
    list(indices = ids, distances = float::float32(values),
        exclude_self = TRUE, knn_provider = "faissR")
}

resident_fit <- function(input, neighbor) {
    options(memory_limit = "available")
    args <- list(data = neighbor, seed = p$seed, backend = p$backend,
        storage = "resident", n.cores = p$workers, devices = p$devices)
    if (p$method == "tsne") {
        return(do.call(fastEmbedR::tsne, c(args,
            list(init_data = input, perplexity = p$controls$perplexity,
                affinity_k = 30L, early_exaggeration_iter = p$controls$early,
                n_iter = p$controls$ordinary, auto_config = FALSE))))
    }
    do.call(fastEmbedR::umap, c(args, list(graph_mode = "fuzzy")))
}

file_fit <- function(data, neighbors, path) {
    memory <- memory_argument()
    paths <- ns$full_backed_pipeline_paths(data, path,
        dimensions = 2L, memory_limit = memory)
    graph <- if (p$method == "umap") {
        ns$full_backed_umap_graph_stage(neighbors, paths, memory,
            keep_knn = TRUE, workers = p$workers, state = NULL)
    } else {
        ns$full_backed_tsne_graph_stage(neighbors, p$controls$perplexity,
            paths, memory, p$workers, keep_knn = TRUE, state = NULL)
    }
    tick <- clock()
    prep <- ns$full_backed_pipeline_init(data, init = NULL, paths = paths,
        dimensions = 2L, backend = p$backend, n.cores = p$workers,
        seed = p$seed, memory_limit = memory, devices = p$devices,
        graph = graph$object, tsne = p$method == "tsne")
    init_time <- clock() - tick
    args <- list(data = graph$object, output = path, backend = p$backend,
        n.cores = p$workers, seed = p$seed, storage = "file_backed",
        devices = p$devices, memory_limit = memory)
    tick <- clock()
    fit <- if (p$method == "umap") {
        do.call(fastEmbedR::umap, c(args, list(init = prep$layout,
            cpu_update = if (p$backend == "cpu") "synchronized" else "sgd")))
    } else {
        do.call(fastEmbedR::tsne, c(args,
            list(Y_init = prep$layout, perplexity = p$controls$perplexity,
                early_exaggeration_iter = p$controls$early,
                n_iter = p$controls$ordinary)))
    }
    list(fit = fit, durations = list(graph = graph$seconds, initialization = init_time,
        optimization_with_output = clock() - tick),
        init_backend = prep$backend, init_method = prep$method)
}

write_layout <- function(layout, path) {
    stopifnot(identical(dim(layout), c(as.integer(p$rows), 2L)))
    out <- file(path, "wb")
    on.exit(close(out))
    for (first in seq.int(1L, p$rows, by = 65536L)) {
        rows <- first:min(p$rows, first + 65535L)
        tile <- layout[rows, , drop = FALSE]
        if (inherits(tile, "float32")) tile <- float::dbl(tile)
        stopifnot(all(is.finite(tile)))
        writeBin(as.double(t(tile)), out, size = 4L, endian = "little")
    }
}

audit_layout <- function(coordinates) {
    n <- as.double(p$rows)
    stopifnot(file.size(coordinates) == 8 * n)
    data <- file(p$reference$path, "rb")
    layout <- file(coordinates, "rb")
    on.exit({ close(data); close(layout) })
    lo <- c(Inf, Inf)
    hi <- c(-Inf, -Inf)
    for (first in seq.int(1, n, by = 65536)) {
        count <- min(65536, n - first + 1)
        tile <- matrix(readBin(layout, "numeric", as.integer(2 * count),
            size = 4L, endian = "little"), ncol = 2L, byrow = TRUE)
        stopifnot(nrow(tile) == count, all(is.finite(tile)))
        lo <- pmin(lo, apply(tile, 2L, min))
        hi <- pmax(hi, apply(tile, 2L, max))
    }
    stopifnot(any(hi > lo))
    select <- function(stream, row, width, offset) {
        seek(stream, offset + (row - 1) * width * 4, "start")
        readBin(stream, "numeric", width, size = 4L, endian = "little")
    }
    rows <- as.double(p$quality_rows)
    x <- t(vapply(rows, function(i) select(data, i, 96L, 8), numeric(96L)))
    y <- t(vapply(rows, function(i) select(layout, i, 2L, 0), numeric(2L)))
    quality <- ns$exact_structure_metrics_cpp(x, y, 30L, 2L)
    stopifnot(all(is.finite(quality)))
    list(rows = n, dimensions = 2L, min = lo, max = hi,
        reference = "within_sample_exact_euclidean", evaluation_rows = length(rows),
        trustworthiness = quality[1L, "trustworthiness"],
        preserve_at_30 = quality[1L, "knn_preservation"])
}

compact <- function(x) {
    x[vapply(x, function(v) is.atomic(v) && length(v) <= 32L, logical(1L))]
}

measure_embedding <- function(data) {
    backed <- identical(p$route, "file_backed")
    result <- file.path(if (backed) p$scratch else p$case, "layout.f32")
    marker <- file.path(p$case, "timed.active")
    stopifnot(file.create(marker))
    on.exit(if (file.exists(marker)) unlink(marker))
    started <- clock()
    graph <- fastEmbedR::massive_knn_graph(p$graph_prefix, p$rows, 30L)
    if (!backed) graph <- load_resident(graph)
    access <- clock() - started
    preparation <- prepare_embedding_neighbors(data, graph, p$method,
        memory_argument() %||% "available", p$workers)
    rm(graph)
    tick <- clock()
    init_data <- if (!backed && p$method == "tsne") {
        ns$massive_read_rows_cpp(data, 1L, as.integer(p$rows), 4 * p$rows * 96,
            float32 = TRUE)
    } else NULL
    init_access <- clock() - tick
    if (backed) {
        fit <- file_fit(data, preparation$graph, result)
        details <- fit
        fit <- fit$fit
    } else {
        fit <- resident_fit(init_data, preparation$graph)
        details <- list()
        stopifnot(is.matrix(fit$timings), fit$timings["knn", "elapsed"] == 0)
    }
    config <- attr(fit$layout, "fastEmbedR_config") %||% fit$parameters
    actual <- if (backed) fit$optimizer_backend_stages %||%
        fit$native_backend_used %||% fit$backend else config$optimizer_backend %||% config$backend
    backend(actual, p$backend)
    provenance <- fit$parameters$neighbor_repair %||%
        fit$parameters$knn_input_provenance$neighbor_repair %||% config$neighbor_repair
    check_embedding_neighbors(preparation$audit, provenance)
    if (p$method == "umap") stopifnot(config$n_epochs == p$controls$epochs)
    tick <- clock()
    if (!backed) write_layout(fit$layout, result)
    finish <- clock()
    stopifnot(unlink(marker) == 0L)
    put(list(method = p$method, actual_backend = actual, requested_backend = p$backend,
        storage = p$route, seed = p$seed, requested_workers = p$workers,
        graph_access_seconds = access, repair_seconds = preparation$seconds,
        init_input_access_seconds = init_access, output_export_seconds = finish - tick,
        fit_seconds = finish - started, knn_seconds = 0,
        stage_times = details$durations %||% as.list(config[grepl("_elapsed_sec$", names(config))]),
        native_stage_times = fit$optimizer_stage_seconds %||% fit$stage_seconds,
        native_resources = compact(fit$resources %||% config),
        initializer = details$init_backend %||% config$init_backend,
        settings = compact(config), repair = compact(preparation$audit),
        layout = result), "fit.json")
}

expect_libraries()
phase <- p$phase
switch(phase, knn = knn_time(input_view()), recall = exact_recall(input_view()),
    fit = measure_embedding(input_view()),
    audit = put(audit_layout(p$layout_to_audit), "quality.json"), stop("Wrong worker phase"))
