args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L)
source(args[[2L]])
source(args[[3L]])
library(fastEmbedR)
library(float)
plan <- jsonlite::fromJSON(args[[1L]])
stopifnot(plan$method %in% c("tsne", "umap"),
    identical(plan$storage, "resident"), identical(plan$backend, "cpu"),
    dir.exists(plan$output), plan$workers >= 1, plan$seed %in% 42:44)
for (package in c("gpuinfo", "faissR", "fastEmbedR")) {
    stopifnot(dirname(normalizePath(find.package(package))) == plan$library)
}
if (isTRUE(plan$metal_umap_cache)) {
    stopifnot(plan$method == "umap", plan$backend == "metal",
        plan$storage == "file_backed")
    options(fastEmbedR.metal_umap_cache_graph = TRUE)
}

expected_initializer <- configure_metal_umap_initializer(plan)

`%||%` <- function(value, alternative) if (is.null(value)) alternative else value
clock <- function() proc.time()[["elapsed"]]
write_result <- function(x, name) {
    destination <- file.path(plan$output, name)
    part <- paste0(destination, ".part")
    stopifnot(!file.exists(destination), !file.exists(part))
    jsonlite::write_json(x, part, auto_unbox = TRUE, pretty = TRUE,
        na = "null", null = "null", digits = NA)
    stopifnot(file.rename(part, destination))
}
peak_kib <- function() {
    if (!file.exists("/proc/self/status")) return(NA_real_)
    line <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    as.numeric(sub("^VmHWM:[[:space:]]*([[:digit:]]+).*", "\\1", line))
}

n <- as.integer(plan$rows)
d <- as.integer(plan$features)
k <- 30L
workers <- as.integer(plan$workers)
seed <- as.integer(plan$seed)
file_backed <- plan$storage == "file_backed"
take_csr <- if (!is.null(expected_initializer)) {
    source(file.path(dirname(args[[2L]]), "compare-umap-cpu-optimizers.R"))
    source(file.path(dirname(args[[2L]]), "audit-umap-fuzzy-csr.R"))
    capture_umap_fuzzy_csr(file_backed)
} else NULL
graph_audit <- jsonlite::fromJSON(file.path(plan$neighbors, "knn-audit.json"))
stopifnot(graph_audit$status == "pass", is.finite(graph_audit$mean_recall),
    graph_audit$mean_recall >= 0, graph_audit$mean_recall <= 1,
    graph_audit$input_sha256 == plan$input_sha256,
    graph_audit$n == n, graph_audit$p == d)
descriptor <- if (identical(plan$input_format, "fbin")) {
    source <- massive_matrix(plan$input, format = "fbin")
    stopifnot(source$nrow == plan$input_file_rows, source$ncol == d)
    fastEmbedR:::massive_matrix_rows(source, 1L, n)
} else massive_matrix(plan$input, n, d, format = "f32")
load_start <- clock()
data <- fastEmbedR:::massive_read_rows_cpp(descriptor, 1L, n,
    4 * as.double(n) * d, float32 = TRUE)
stopifnot(inherits(data, "float32"), identical(dim(data), c(n, d)))
input_access <- clock() - load_start

marker <- file.path(plan$output, "call.active")
output_path <- if (file_backed) file.path(plan$output, "layout.f32") else NULL
fit_timed <- function() {
    stopifnot(file.create(marker))
    on.exit(unlink(marker))
    started <- clock()
    neighbors <- if (file_backed) {
        massive_knn_graph(file.path(plan$neighbors, "knn"), n, k)
    } else {
        readRDS(file.path(plan$neighbors, "knn.rds"))
    }
    neighbors_seconds <- clock() - started
    prepared <- prepare_embedding_neighbors(data, neighbors, plan$method,
        "available", workers)
    neighbors <- prepared$graph
    fit <- if (is.null(plan$resident_umap_init)) {
        fit_precomputed_embedding(plan$method, data, neighbors,
            plan$backend, workers, seed, output_path,
            memory_limit = plan$memory_limit %||% "available",
            devices = plan$devices, perplexity = 10, early = 250L,
            iterations = 500L)
    } else {
        stopifnot(plan$method == "umap", plan$backend == "cuda", !file_backed)
        fit_resident_umap_init_trial(neighbors, plan$backend, workers, seed,
            plan$resident_umap_init)
    }
    list(fit = fit, seconds = clock() - started,
        neighbors_seconds = neighbors_seconds, neighbor_preparation = prepared)
}
before <- peak_kib()
timed <- fit_timed()
after <- peak_kib()
measurement <- list(method = plan$method, storage = plan$storage, seed = seed,
    requested_host_workers = workers, input_seconds_before_call = input_access,
    full_embedding_seconds = timed$seconds,
    neighbor_access_seconds = timed$neighbors_seconds, knn_seconds = 0,
    neighbor_repair_seconds = timed$neighbor_preparation$seconds,
    rss_before_call_kib = before, rss_through_call_kib = after,
    stage_times = timed$fit$timing, k = k, input_sha256 = plan$input_sha256,
    neighbor_manifest_sha256 = plan$neighbor_manifest_sha256,
    measured_input_graph_recall = graph_audit$mean_recall)
write_result(measurement, "fit-returned.json")

fit <- timed$fit$fit
config <- if (file_backed) fit$parameters else {
    chip <- attr(fit$layout, "fastEmbedR_config")
    chip %||% fit$parameters
}
backend <- if (file_backed) {
    fit$optimizer_backend_stages %||% fit$native_backend_used %||% fit$backend
} else config$optimizer_backend %||% config$backend
stopifnot(length(backend) >= 1L, any(grepl(plan$backend, backend)))
measurement$actual_optimizer <- backend
measurement$resident_umap_trial <- timed$fit$resident_umap_trial
measurement$optimizer_implementation <- fit$native_backend_used %||%
    config$optimizer_backend
measurement$native_host_workers <- if (plan$method == "umap") {
    config$native_optimizer_workers
} else config$n.cores_effective
team <- measurement$native_host_workers
stopifnot(length(team) == 1L, is.finite(team), team == as.integer(team),
    team >= 1L, team <= workers, n <= 50000L || team == workers)
measurement$native_worker_scope <- "native_resident_optimizer_team"
check_embedding_neighbors(timed$neighbor_preparation$audit,
    fit$parameters$neighbor_repair %||%
        fit$parameters$knn_input_provenance$neighbor_repair %||%
        config$neighbor_repair)
measurement$neighbor_repair <- timed$neighbor_preparation$audit[c(
    "method", "slots", "changed_rows", "status")]
measurement$native_stage_times <- fit$optimizer_stage_seconds %||%
    fit$stage_seconds %||% config[intersect(names(config), c("graph_elapsed_sec",
        "initialization_elapsed_sec", "affinity_elapsed_sec", "optimization_elapsed_sec"))]
if (is.atomic(measurement$native_stage_times) &&
        !is.null(names(measurement$native_stage_times))) {
    measurement$native_stage_times <- as.list(measurement$native_stage_times)
}
measurement$resources <- fit$resources %||% list()
if (plan$method == "umap") {
    spectral <- timed$fit$init_resources
    if (!is.null(spectral$stage_seconds)) {
        fields <- c("backend_used", "graph_access", "graph_passes",
            "cpu_graph_passes", "cpu_graph_workers", "multiply_precision",
            "memory_bytes_estimate",
            "cuda_workspace_estimate_bytes", "metal_owned_workspace_bytes")
        seconds <- spectral$stage_seconds
        stopifnot(length(seconds) > 0L, !is.null(names(seconds)),
            all(is.finite(seconds) & seconds >= 0))
        spectral <- c(spectral[intersect(fields, names(spectral))],
            list(stage_seconds = as.list(seconds)))
    } else spectral <- NULL
    controls <- c("n_epochs", "negative_sample_rate", "learning_rate",
        "min_dist", "spread", "repulsion_strength", "metal_epochs",
        "cpu_tail_epochs", "gpu_initial_epochs", "cpu_warmup_epochs",
        "gpu_optimizer_mode", "gpu_optimizer_update_rule",
        "gpu_optimizer_schedule", "optimizer_mode", "cpu_update", "sgd_loop",
        "graph_mode", "graph_builder", "graph_nnz", "graph_edge_positions",
        "gpu_umap_path", "graph_prep_backend", "gpu_transfer_policy")
    measurement$umap_controls <- list(
        initializer = list(backend = if (file_backed) timed$fit$init_backend
            else config$init_backend,
            method = if (file_backed) timed$fit$init_method else config[["initialization_method"]],
            spectral_iterations = if (file_backed) timed$fit$init_iterations
            else config$spectral_n_iter,
            scale = config$init_scale,
            reused = isTRUE(config$initialization_reuse_hit),
            spectral = spectral),
        optimizer = fit$optimizer %||% fit$native_backend_used %||%
            config$gpu_optimizer_mode %||% config$optimizer_mode,
        parameters = config[intersect(controls, names(config))],
        effective_learning_rate = config$metal_effective_learning_rate,
        update_counts = fit$updates)
    if (!is.null(expected_initializer)) {
        actual <- measurement$umap_controls$initializer$backend
        stopifnot(length(actual) == 1L, actual %in% expected_initializer,
            !measurement$umap_controls$initializer$reused,
            plan$metal_umap_initializer != "metal_mapped" ||
                identical(spectral$backend_used, "native_metal_mapped_spectral"))
        measurement$metal_umap_initializer <- plan$metal_umap_initializer
        csr <- take_csr()
        tick <- clock()
        measurement$fuzzy_csr <- if (file_backed) umap_audit_file_csr(csr) else
            umap_audit_resident_csr(csr)
        measurement$fuzzy_csr_audit_seconds <- clock() - tick
        rm(csr)
        measurement$umap_controls$initializer$metal_allocation_bytes <-
            config$metal_initialization_allocated_bytes %||%
            spectral$metal_owned_workspace_bytes
    }
}
if (plan$backend == "metal") {
    # Metal buffers share system memory. Keep native allocation counters
    # alongside RSS and retain their original definitions.
    measurement$metal_memory <- list(
        observed_allocated_bytes = fit$metal_allocated_bytes_observed %||%
            config$metal_allocated_bytes_observed,
        observed_owned_buffer_peak_bytes =
            fit$resources$observed_metal_owned_buffer_peak_bytes %||%
            config$observed_metal_owned_buffer_peak_bytes)
    measurement$metal_umap_cache_requested <- isTRUE(plan$metal_umap_cache)
    measurement$optimizer_stage_epochs <- config[intersect(names(config),
        c("metal_epochs", "cpu_tail_epochs"))]
}
if (plan$method == "tsne") {
    affinity <- timed$fit$affinity
    measurement$perplexity <- if (file_backed) affinity$perplexity else config$perplexity
    measurement$affinity_k <- if (file_backed) affinity$source_k else config$affinity_support_k
    stopifnot(isTRUE(measurement$perplexity == 10), isTRUE(measurement$affinity_k == k))
}

rows <- as.integer(plan$quality_rows)
stopifnot(length(rows) >= 31L, !anyDuplicated(rows),
    all(rows >= 1L & rows <= n))
coordinates <- matrix(NA_real_, length(rows), 2L)
if (file_backed) {
    stopifnot(file.info(output_path)$size == 8 * as.double(n))
    layout <- massive_matrix(output_path, n, 2L, format = "f32")
} else {
    layout <- fit$layout
    stopifnot(identical(dim(layout), c(n, 2L)))
}
for (first in seq.int(1L, n, by = 65536L)) {
    count <- min(n - first + 1L, 65536L)
    block <- if (file_backed) massive_read_rows(layout, first, count) else
        layout[seq.int(first, length.out = count), , drop = FALSE]
    if (inherits(block, "float32")) block <- float::dbl(block)
    stopifnot(all(is.finite(block)))
    selected <- which(rows >= first & rows < first + count)
    coordinates[selected, ] <- block[rows[selected] - first + 1L, , drop = FALSE]
}
features <- float::dbl(data[rows, , drop = FALSE])
metrics <- fastEmbedR:::exact_structure_metrics_cpp(
    features, coordinates, k, min(workers, 2L))
stopifnot(all(is.finite(metrics)), all(is.finite(coordinates)))
measurement$quality <- list(reference = "within_sample_exact_euclidean",
    rows = length(rows), trustworthiness_at_30 = metrics[1L, "trustworthiness"],
    preservation_at_30 = metrics[1L, "knn_preservation"])
if (isTRUE(plan$retain_layout))
    saveRDS(layout, file.path(plan$output, "layout.rds"), compress = FALSE)
measurement$status <- "pass"
write_result(measurement, "result.json")
print(measurement[c("method", "storage", "actual_optimizer",
    "full_embedding_seconds", "quality", "status")])
