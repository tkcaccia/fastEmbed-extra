# R-only tests of the runner, its receipt checks and error paths. No package
# registration or CUDA setup. These dummy timings must never enter a report.
source("planner-check/audit.R")
worker <- parse("planner-check/run.R")
for (expr in parse("protocol.R")) {
    if (is.call(expr) && identical(expr[[1]], as.name("<-")) &&
        as.character(expr[[2]])[1] %in% c("nearest", "check_graph", "agreement", "as_dbl"))
        eval(expr)
}
reject <- function(expr) {
    stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))
}
g <- 4L
n <- 17L
batch <- 4L
k <- 2L
x <- matrix(seq_len(n), n)
params <- list(builder = "nn_descent", graph_degree = 32L,
    intermediate_degree = 64L, batch_rows = batch, memory_limit_bytes = 8 * 1024^3)
q <- seq_len(16)
ids <- nearest(x, seq_len(n), k)
ref <- ids[q, , drop = FALSE]
distances <- abs(ids - seq_len(n))
stopifnot(audit_distances(x, ids, distances, q) == 0)
reject(audit_distances(x, ids, distances + 1, q))
# Independently enumerated query rows and uploads for five batches (last row
# alone) on four devices. The second of two query groups starts at row 13.
spec <- list(
    sharded = list(ref = c(5,4,4,4), first = rep(1, 4), q = rep(17, 4),
                   uploads = c(13,17,17,16), groups = 1),
    hybrid = list(ref = c(9,8,9,8), first = c(1,1,13,13), q = c(12,12,5,5),
                  uploads = c(4,12,5,0), groups = 2),
    replicated = list(ref = rep(17,4), first = c(1,9,13,17), q = c(8,4,4,1),
                      uploads = rep(0,4), groups = 4))
fixture <- function(devices, request) {
    mode <- if (request == "auto") "sharded" else request
    a <- spec[[mode]]
    replica <- mode == "replicated"
    copies <- 4 * n * (ncol(x) + params$graph_degree) * (a$groups - 1)
    query <- list(device_query_rows = a$q, device_query_first = a$first,
        device_query_seconds = rep(0.5, g), device_assembly_seconds = rep(0.1, g),
        device_query_upload_bytes = a$uploads * 4,
        device_candidate_download_bytes = 12 * (k + 1) * a$q,
        query_and_merge_overlap_seconds = 0.01)
    p <- list(requested = request, selected = mode, query_groups = a$groups,
        reference_shards = g / a$groups, host_workspace_bytes = 1000,
        min_device_budget_bytes = 2000, max_device_bytes_estimate = 1000,
        query_and_result_bytes_upper_bound = 4000, index_copy_bytes_estimate = copies,
        min_sm_ghz = 450, relative_work = c(sharded = 60, hybrid = 72, replicated = 128))
    list(indices = ids, distances = distances, device_ids = devices, devices = devices,
        backend_used = "cuda_cuvs_multi_cagra", knn_provider = "faissR",
        exact = FALSE, exclude_self = TRUE, index_base = 1L, full_host_input_copy = FALSE,
        distance_type = "float32", distribution_plan = p, distribution = mode,
        search_timing = query, index_build_count = g / a$groups, replica_groups = a$groups,
        query_batch_rows = batch, search_batch_size = batch, replication_bytes = copies,
        input_bytes = 4 * n, output_bytes = 8 * n * k,
        device_reference_rows = a$ref, shard_rows = a$ref,
        merge = if (replica) "none" else "native_host", query_merge_overlap_enabled = !replica,
        device_bytes_estimate = rep(1000, g), device_free_bytes_at_build = rep(4000, g),
        host_workspace_required_bytes = 1000, index_build_seconds = 1,
        source_read_and_upload_seconds = 0.01, build_seconds = 0.8,
        index_replication_seconds = if (mode == "sharded") 0 else 0.1,
        search_seconds = 0.91, graph_assembly_seconds = 0.1,
        query_search_and_merge_seconds = 1, nn_descent_niter = 20L,
        cagra_settings = c(list(width = 4L, queue = 384L), params))
}
verify <- function(f) audit_plan(f, f$distribution_plan$requested, 2.1,
    n, ncol(x), k, g, batch, params$graph_degree, 8192, 2048)
for (mode in c(names(spec), "auto")) verify(fixture(0:3, mode))
bad <- fixture(0:3, "hybrid")
bad$search_timing$device_query_first[3] <- 12L
reject(verify(bad))
bad <- fixture(0:3, "sharded")
bad$search_timing$device_query_upload_bytes[2] <- 0
reject(verify(bad))
bad <- fixture(0:3, "auto")
bad$distribution_plan$relative_work["hybrid"] <- 10
reject(verify(bad))
bad <- fixture(0:3, "replicated")
bad$search_timing$device_candidate_download_bytes <- NULL
reject(verify(bad))
bad <- fixture(0:3, "replicated")
bad$distribution_plan$min_device_budget_bytes <- 999
reject(verify(bad))
bad <- fixture(0:3, "replicated")
bad$index_build_seconds <- 2
reject(verify(bad))
# Execute the same sweep and receipt logic with the tiny CPU stand-in. Skip
# only package and input setup, and the guard requiring physical CUDA devices.
run_fixture <- function(fail) {
    # Source in the worker environment as in production. Catch accidental
    # masking of a base function by any benchmark helper.
    sweep <- function(request, label) stop("Unexpected helper dispatch")
    source("planner-check/audit.R", local = TRUE)
    ledger <- new.env()
    ledger$seen <- character()
    ledger$timings <- character()
    options_old <- options()
    on.exit(options(options_old))
    timed <- function(label, expr) {
        stopifnot(!label %in% ledger$timings)
        ledger$timings <- c(ledger$timings, label)
        list(value = force(expr), seconds = 2.1)
    }
    emit <- function(key, ...) {
        stopifnot(!key %in% ledger$seen)
        ledger$seen <- c(ledger$seen, key)
        invisible(list(...))
    }
    profile <- function(devices, request) {
        if (fail && request == "hybrid") stop("synthetic failure")
        fixture(devices, request)
    }
    result <- try({
        for (expr in worker[-(1:3)]) eval(expr)
    }, silent = TRUE)
    stopifnot(length(ledger$timings) == 4 * repeats)
    if (fail) {
        stopifnot(inherits(result, "try-error"),
            "planner-failure-hybrid-r1" %in% ledger$seen,
            !"planner-complete" %in% ledger$seen)
    } else {
        if (inherits(result, "try-error")) stop(result)
        stopifnot("planner-complete" %in% ledger$seen,
            length(ledger$seen) == length(ledger$timings) + 2L)
    }
}
for (r in c(1L, 3L)) {
    Sys.setenv(FER_PLANNER_REPEATS = r)
    run_fixture(FALSE)
    run_fixture(TRUE)
}
cat("Passed CPU-only checks of four distribution modes, uneven query and reference",
    "ranges, transfer sizes, timings, budgets, rejection and repeat handling.\n")
