# From resident-current, after preparing the inputs with inputs.py.
# This worker never builds KNN and never supplies starting coordinates.
source("measure.R", local = TRUE)
source("tsne-builds.R", local = TRUE)

check_scaling_pca <- function(cfg, n, devices) {
    stopifnot(isTRUE(cfg$prepared_knn), identical(cfg$keep_knn, FALSE),
        identical(as.integer(cfg$gpu_devices), devices))
    if (length(devices) == 1L) {
        stopifnot(is.null(cfg$pca_distribution), is.null(cfg$pca_device_rows),
            is.null(cfg$pca_stage_seconds), is.null(cfg$initial_layout_upload))
    } else {
        times <- cfg$pca_stage_seconds
        stopifnot(identical(cfg$pca_distribution, "cuda_row_sharded_rsvd"),
            identical(cfg$initial_layout_upload, "root_broadcast"),
            length(cfg$pca_device_rows) == length(devices),
            all(cfg$pca_device_rows == n / length(devices)),
            is.list(times), all(c("input", "preprocess", "workspace", "solve")
                %in% names(times)), all(is.finite(unlist(times))),
            all(unlist(times) >= 0), isTRUE(times$solve > 0))
    }
}

run_scaling_tsne <- function(x, graph, devices, workers, seed) {
    fastEmbedR::tsne(x, nn = graph, perplexity = 30, backend = "cuda",
        devices = devices, keep_knn = FALSE, n.cores = workers, seed = seed)
}

timed_scaling_tsne <- function(x, graph, devices) {
    devices <- .resident_inputs(x, graph, devices, 8L, 42L)
    fit <- time_embedding("tsne", x, graph, devices, 8L, 42L, run_scaling_tsne)
    check_scaling_pca(fit$config, nrow(x), devices)
    fit
}

check_file <- function(path, expected) {
    digest <- system2("sha256sum", c("--", shQuote(path)), stdout = TRUE)
    stopifnot(is.null(attr(digest, "status")), length(digest) == 1L,
        identical(substr(digest, 1L, 64L), expected))
}

run_scaling <- function(work, dest, cards, validator) {
    packages <- check_tsne_builds()
    n <- 50000000L
    devices <- seq_len(cards) - 1L
    stopifnot(cards %in% c(1L, 2L, 4L, 8L), dir.exists(work),
        faissR::cuda_available(),
        fastEmbedR:::massive_cuda_device_count_cpp() == cards,
        cards == 1L || fastEmbedR:::massive_nccl_available_cpp(),
        !file.exists(dest), dir.create(dest))
    ids <- fastEmbedR:::massive_cuda_device_uuids(devices)
    stopifnot(length(unique(ids)) == cards)
    options(n.cores = 8L, memory_limit = NULL)
    validate <- load_validator(validator)
    shared <- "../resident-paired-20261211/runner-source/shared"
    exact <- file.path(shared, "exact-50m.csv")
    receipt <- file.path(shared, "input-receipt.json")
    check_file(receipt,
        "506b0f59e0c7bf8779ef93c42addfc00dbb70dc8687e2a3ee62f1964e9a14bc7")
    check_file(exact,
        "9e8877f168375d921d0e35dd931a4d397019c134958933c0e93f927d32fe3c83")
    meta <- jsonlite::read_json(receipt, simplifyVector = TRUE)
    check_file(file.path(work, "input.f32"), meta$prefix_sha256)
    x <- read_resident_features(work, n)
    expected <- Sys.getenv("FER_FIGURE6_GRAPH_SHA256")
    graph <- read_matched_graph(Sys.getenv("FER_FIGURE6_GRAPH_RDS"), expected, n)
    audit <- audit_knn_current(graph, exact, validate = validate)
    stopifnot(audit$passed, length(meta$evaluation_rows) == 2000L)
    rows <- c(audit$query_rows, meta$evaluation_rows)
    distances <- check_graph_distances(x, graph, rows)
    original <- expected ==
        "372c42ffaf7f28fb18dbdd9a3a0af3cc5253d965243e9403e62ee26e1869a3b7"
    publish_receipt("embedding-graph", list(sha256 = expected,
        matches_original = original, devices = ids, audit = audit,
        distance_check = distances, packages = packages), dest)
    fit <- measure_current("tsne",
        function() timed_scaling_tsne(x, graph, devices), dest)
    stopifnot(identical(packages, check_tsne_builds()))
    if (original) stopifnot(isTRUE(fit$config$repair_upload_rows == 17309))
    y <- file.path(dest, "xy.f32")
    checked <- export_layout(fit$layout, n, y)
    stopifnot(file.size(y) == 8 * n)
    publish_receipt("complete", checked, dest)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    stopifnot(length(args) == 4L, args[3L] %in% c("1", "2", "4", "8"))
    run_scaling(args[1L], args[2L], as.integer(args[3L]), args[4L])
}
