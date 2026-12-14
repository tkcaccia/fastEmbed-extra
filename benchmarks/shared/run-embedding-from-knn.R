# Run a new embedding benchmark from an unchanged, saved KNN result.

`%||%` <- function(x, y) if (is.null(x)) y else x
seconds <- function() proc.time()[["elapsed"]]

read_benchmark_features <- function(input) {
    if (identical(input$format, "resident_rds")) return(readRDS(input$path))
    if (identical(input$format, "fbin"))
        return(fastEmbedR::massive_matrix(input$path, format = "fbin"))
    if (!identical(input$format, "f32"))
        stop("Feature format must be fbin, f32, or resident_rds.")
    fastEmbedR::massive_matrix(input$path, input$rows, input$columns)
}

read_benchmark_knn <- function(p) {
    if (!is.null(p$knn_rds)) return(readRDS(p$knn_rds))
    fastEmbedR::massive_knn_graph(p$knn_prefix, p$rows, p$k %||% 30L)
}

benchmark_embedding_graph <- function(graph, p) {
    saved <- inherits(graph, "fastEmbedR_massive_graph")
    if (!saved) return(graph)
    if (p$method == "umap")
        return(fastEmbedR::massive_umap_fuzzy_graph(graph,
            file.path(p$output, "umap-graph"),
            graph_mode = p$graph_mode, sort_method = "bucketed",
            memory_limit = p$memory_limit, n.cores = p$workers))
    resident_cpu <- p$backend == "cpu" && p$storage == "resident"
    direct_gpu <- p$backend %in% c("metal", "cuda") &&
        p$storage == "file_backed" && p$dimensions == 2L &&
        length(p$devices) <= 1L
    direct <- graph$k == 30L && p$perplexity == 30 &&
        (resident_cpu || direct_gpu)
    if (!is.null(p$packed_tile_rows)) {
        if (!direct || p$backend != "cuda" || p$storage != "file_backed")
            stop("Packed t-SNE needs compact IDs and file-backed CUDA.")
        compact <- fastEmbedR:::massive_tsne_saved_direct_ids(graph, 30)
        if (is.null(compact$neighbor_corrections)) stop(
            "A packed correction needs at least one changed neighbor row.")
        return(fastEmbedR:::massive_tsne_pack_corrected(compact,
            file.path(p$output, "tsne-graph.packed"), p$packed_tile_rows,
            p$memory_limit))
    }
    if (direct) return(graph)
    if (p$storage == "resident")
        stop("Saved-graph resident t-SNE requires k = perplexity = 30.")
    fastEmbedR::massive_tsne_affinities(graph, p$perplexity,
        file.path(p$output, "tsne-graph"), memory_limit = p$memory_limit,
        sort_method = "bucketed", n.cores = p$workers)
}

benchmark_initialization <- function(p, data, graph, n) {
    if (!is.null(p$init)) {
        init <- fastEmbedR::massive_matrix(p$init, n, p$dimensions)
        if (!inherits(graph, "fastEmbedR_massive_graph"))
            return(fastEmbedR::massive_read_rows(init, 1L, n))
        return(init)
    }
    if (p$method == "tsne") stop("Supply the matched t-SNE initialization.")
    if (p$storage == "file_backed")
        return(fastEmbedR:::full_backed_pipeline_init(data, NULL,
            list(spectral = file.path(p$output, "spectral.f32")),
            p$dimensions, p$backend, p$workers, p$seed, p$memory_limit,
            NULL, graph = graph)$layout)
    NULL
}

benchmark_embedding_fit <- function(graph, initial, p) {
    args <- list(data = graph, backend = p$backend, n.cores = p$workers,
        seed = p$seed, n_components = p$dimensions, storage = p$storage,
        devices = p$devices)
    if (inherits(graph, "fastEmbedR_massive_graph")) {
        args$output <- file.path(p$output, "embedding.f32")
        args$memory_limit <- p$memory_limit
    }
    if (p$method == "umap") {
        args$graph_mode <- p$graph_mode
        args$init <- initial
        if (!is.null(p$layout_storage)) args$layout_storage <- p$layout_storage
        if (p$backend == "cpu" && inherits(graph, "fastEmbedR_massive_graph"))
            args$cpu_update <- "synchronized"
        return(do.call(fastEmbedR::umap, args))
    }
    args$perplexity <- p$perplexity
    args$Y_init <- initial
    args$early_exaggeration_iter <- p$early_exaggeration_iter
    args$n_iter <- p$n_iter
    do.call(fastEmbedR::tsne, args)
}

benchmark_backend <- function(fit, requested) {
    actual <- fit$native_backend_used %||% fit$parameters$optimizer_backend %||%
        fit$backend %||% fit$parameters$backend
    if (!is.character(actual) || length(actual) != 1L ||
        !grepl(requested, actual, fixed = TRUE))
        stop("The fitted embedding does not attest the requested backend.")
    actual
}

benchmark_audit_layout <- function(fit, n, dimensions) {
    file <- inherits(fit, "fastEmbedR_massive_matrix")
    if (file) {
        if (fit$nrow != n || fit$ncol != dimensions ||
            file.size(fit$path) != as.double(n) * dimensions * 4)
            stop("Embedding file extent does not match the benchmark.")
    } else if (!identical(as.double(dim(fit$layout)),
        as.double(c(n, dimensions)))) {
        stop("Resident embedding dimensions do not match the benchmark.")
    }
    for (first in seq.int(1, n, by = 262144)) {
        count <- min(262144, n - first + 1)
        block <- if (file) fastEmbedR::massive_read_rows(fit, first, count) else
            fit$layout[seq.int(first, length.out = count), , drop = FALSE]
        if (inherits(block, "float32")) block <- float::dbl(block)
        if (any(!is.finite(block))) stop("Embedding contains invalid coordinates.")
    }
}

benchmark_settings <- function(p) {
    p$method <- match.arg(p$method, c("tsne", "umap"))
    p$backend <- match.arg(p$backend, c("cpu", "metal", "cuda"))
    p$storage <- match.arg(p$storage, c("resident", "file_backed"))
    p$graph_mode <- match.arg(p$graph_mode %||% "fuzzy", c("fuzzy", "binary"))
    p$memory_limit <- p$memory_limit %||% "available"
    p$perplexity <- p$perplexity %||% 30
    p$workers <- p$workers %||% 1L
    p$seed <- p$seed %||% 42L
    p$dimensions <- p$dimensions %||% 2L
    p$site <- match.arg(p$site %||% "workstation", c("workstation", "hpc"))
    if (p$site == "hpc" && !nzchar(Sys.getenv("SLURM_JOB_ID")))
        stop("HPC benchmarks require a Slurm compute allocation.")
    if (p$site == "hpc" && (p$storage != "resident" ||
        !identical(p$input$format, "resident_rds") || is.null(p$knn_rds)))
        stop("HPC cases need resident feature and KNN inputs.")
    if (!is.character(p$output) || length(p$output) != 1L ||
        !dir.create(p$output, mode = "0700", showWarnings = FALSE))
        stop("Supply a new directory for this benchmark.")
    p
}

run_embedding_from_knn <- function(p) {
    p <- benchmark_settings(p)
    previous <- options(memory_limit = p$memory_limit)
    on.exit(options(previous), add = TRUE)
    start <- seconds()
    data <- read_benchmark_features(p$input)
    knn <- read_benchmark_knn(p)
    load_seconds <- seconds() - start
    saved <- inherits(knn, "fastEmbedR_massive_graph")
    n <- if (saved) knn$n_vertices else nrow(knn$indices)
    if (saved && p$site == "hpc") stop("Load resident KNN matrices on HPC.")
    if (!saved && p$storage != "resident")
        stop("File-backed embedding requires an on-disk KNN graph.")
    paths <- c(p$input$path, p$knn_rds, p$init)
    if (saved) paths <- c(paths, knn$indices_path, knn$values_path)
    input_files <- fastEmbedR:::massive_checkpoint_input_files_identity(paths)
    prep <- prepare_embedding_neighbors(data, knn, p$method,
        p$memory_limit, p$workers)
    rm(knn)
    graph_start <- seconds()
    graph <- benchmark_embedding_graph(prep$graph, p)
    graph_seconds <- seconds() - graph_start
    init_start <- seconds()
    initial <- benchmark_initialization(p, data, graph, n)
    init_seconds <- seconds() - init_start
    fit_start <- seconds()
    fit <- benchmark_embedding_fit(graph, initial, p)
    fit_seconds <- seconds() - fit_start
    stages <- list(load = load_seconds, repair = prep$seconds,
        graph_build = graph_seconds, initialization = init_seconds,
        embedding_call = fit_seconds)
    benchmark_finish(fit, p, n, prep$audit, stages, input_files)
}

benchmark_finish <- function(fit, p, n, repair, stages, input_files) {
    actual <- benchmark_backend(fit, p$backend)
    parameters <- fit$parameters
    metadata <- parameters$neighbor_repair %||%
        parameters$knn_input_provenance$neighbor_repair
    check_embedding_neighbors(repair, metadata)
    if (p$method == "umap" && !identical(parameters$graph_mode, p$graph_mode))
        stop("The fitted UMAP did not use the benchmark graph mode.")
    audit_start <- seconds()
    benchmark_audit_layout(fit, n, p$dimensions)
    if (!identical(input_files,
        fastEmbedR:::massive_checkpoint_input_files_identity(input_files$paths)))
        stop("Benchmark inputs changed during the fit.")
    total <- sum(unlist(stages))
    stages$output_audit <- seconds() - audit_start
    saveRDS(fit, file.path(p$output, "fit.rds"))
    receipt <- list(method = p$method, backend = actual, storage = p$storage,
        rows = n, workers = p$workers, seed = p$seed, audited_output_rows = n,
        graph_mode = if (p$method == "umap") p$graph_mode,
        neighbor_repair = repair, fit_parameters = parameters,
        stage_seconds = stages, seconds_from_saved_knn = total,
        inputs = input_files,
        implementation = fastEmbedR:::massive_checkpoint_implementation_identity())
    path <- file.path(p$output, "receipt.json")
    jsonlite::write_json(receipt, paste0(path, ".part"),
        auto_unbox = TRUE, pretty = TRUE, digits = NA)
    stopifnot(file.rename(paste0(path, ".part"), path))
    invisible(receipt)
}

if (sys.nframe() == 0L) {
    script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
    source(file.path(dirname(normalizePath(script)), "embedding-neighbors.R"))
    args <- commandArgs(TRUE)
    if (length(args) != 1L) stop("Supply one benchmark configuration file.")
    run_embedding_from_knn(jsonlite::fromJSON(args[[1L]]))
}
