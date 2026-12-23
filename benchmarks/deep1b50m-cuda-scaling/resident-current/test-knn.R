# CPU-only contract tests. Neither public CUDA call is executed.
Sys.setenv(CUDA_VISIBLE_DEVICES = "")
suppressPackageStartupMessages(library(float))
source("resident-common.R", local = TRUE)
source("fixture.R", local = TRUE)
source("knn.R", local = TRUE)

reject <- function(expr) {
    stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))
}
# The native all-row validator is tested separately with the embedding
# modules. An R check of the small fixture keeps this test compiler-free.
validate_resident_knn_cpp <- function(indices, distances, n, k, workers) {
    stopifnot(identical(dim(indices), c(n, k)), identical(dim(distances), c(n, k)),
        inherits(distances, "float32"), is.integer(indices), workers == 8L,
        all(indices >= 1 & indices <= n), all(indices != seq_len(n)),
        all(apply(indices, 1, anyDuplicated) == 0))
    TRUE
}

fixture <- test_fixture()
.knn_current_call <- function(x, k, metric, backend, n.cores, storage,
                              target_recall, devices) {
    stopifnot(identical(x, fixture$x), identical(k, 30L), metric == "euclidean",
        backend == "cuda", n.cores == 8L, storage == "resident", target_recall == 0.99,
        identical(getOption("faissR.cuvs_cagra_distribution"), "auto"),
        identical(getOption("fastEmbedR.cuda_knn_method"), "auto"))
    n <- nrow(x)
    g <- if (is.null(devices)) 1L else length(devices)
    stopifnot(g > 1L || is.null(devices))
    mode <- switch(as.character(g), "1" = "single", "2" = "replicated",
                   "4" = "hybrid", "8" = "sharded")
    groups <- if (mode %in% c("replicated", "hybrid")) 2L else 1L
    shards <- g %/% groups
    sizes <- function(m) n %/% m + as.integer(seq_len(m) <= n %% m)
    ref <- rep(sizes(shards), groups)
    q <- rep(sizes(groups), each = shards)
    first <- rep(1L + cumsum(sizes(groups)) - sizes(groups), each = shards)
    c(fixture$graph, list(backend_used = if (g == 1L) "cuda_cuvs_cagra" else
            "cuda_cuvs_multi_cagra", knn_provider = "faissR", result_residency = "host",
        metric = metric, exclude_self = TRUE, index_base = 1L, devices = devices,
        full_host_input_copy = FALSE, input_bytes = 4 * n * 96, output_bytes = 8 * n * k,
        target_recall = target_recall, nn_descent_niter = 20L, distribution = mode,
        cagra_settings = list(graph_degree = 32L, intermediate_degree = 64L,
            builder = "nn_descent", width = 4L, queue = 384L,
            batch_rows = if (g == 1L) 512L else 4096L),
        distribution_plan = list(requested = "auto", selected = mode,
            reference_shards = shards, query_groups = groups, relative_work = c(sharded = 1)),
        index_build_count = shards, replication_bytes = 4 * n * 128 * (groups - 1),
        device_reference_rows = ref, shard_rows = ref,
        search_timing = list(device_query_rows = q, device_query_first = first)))
}


test_runners <- function() {
    prior <- options(n.cores = 1L, faissR.cuvs_cagra_distribution = "replicated")
    on.exit(options(prior))
    dir <- tempfile("resident-knn-")
    stopifnot(dir.create(dir))
    on.exit(unlink(dir, recursive = TRUE), add = TRUE)
    rows <- seq_len(128L)
    exact <- data.frame(row = rep(rows, each = 30L), rank = rep(seq_len(30L), 128L),
        neighbor = as.vector(t(fixture$graph$indices[rows, ])))
    for (g in c(1L, 2L, 4L, 8L)) {
        dev <- seq_len(g) - 1L
        fit <- benchmark_knn_current(fixture$x, dev)
        stopifnot(identical(fit$graph$indices, fixture$graph$indices),
            identical(fit$config$gpu_devices, dev), is.null(fit$config$indices),
            identical(fit$stages$knn, fit$seconds), fit$seconds >= 0,
            identical(getOption("faissR.cuvs_cagra_distribution"), "replicated"))
        file <- file.path(dir, paste0("neighbors-", g, ".csv"))
        export_knn_current(fit$graph, rows, file)
        stopifnot(identical(utils::read.csv(file), exact))
        reject(export_knn_current(fit$graph, rows, file))
        audit <- audit_knn_current(fit$graph, file)
        stopifnot(audit$passed, audit$mean_recall == 1, audit$holdout_recall == 1,
            identical(which(audit$held_out), seq.int(2L, 128L, by = 2L)))
    }
    wrong <- exact
    wrong$neighbor[wrong$row == 2] <- 50:79
    audit <- audit_knn_current(fit$graph, wrong)
    stopifnot(audit$mean_recall > 0.99, audit$holdout_recall < 0.99, !audit$passed)
    wrong$rank[1L] <- 2L
    reject(audit_knn_current(fit$graph, wrong))
    reject(audit_knn_current(fit$graph, exact, holdout = rep(1L, 64L)))
    reject(benchmark_knn_current(fixture$x, 1L))
}
# Metadata-only fixture. The odd size catches a swapped query and owner side
# without allocating a large graph or executing the CUDA backend.
test_owner_evidence <- function() {
    n <- 16385L
    own <- c(8193, 8192)
    remote <- rev(own)
    plan <- list(requested = "auto", selected = "sharded", target_recall = 0.99,
        owner_reuse = TRUE, query_and_result_bytes_upper_bound = 1384 * n,
        host_workspace_bytes = 800, max_device_bytes_estimate = 300,
        min_device_budget_bytes = 305)
    search <- list(device_query_rows = rep(n, 2L), device_cagra_search_rows = remote,
        device_owner_rerank_rows = own, device_query_seconds = c(3, 5),
        device_owner_rerank_seconds = c(1, 2), device_cagra_search_seconds = c(2, 3),
        device_query_upload_bytes = 384 * remote,
        device_owner_id_upload_bytes = 256 * own,
        device_candidate_download_bytes = rep(372 * n, 2L))
    fit <- list(distribution_plan = plan, search_timing = search, shard_rows = own,
        distribution = "sharded", query_merge_overlap_enabled = TRUE,
        device_free_bytes_at_build = c(400, 400), device_bytes_estimate = c(270, 280),
        host_workspace_required_bytes = 800,
        knn_selection = list(provider = "faissR", backend = "cuda",
            method = "cagra_width4", target_recall = 0.99,
            cuda_cagra_admission = list(fits = TRUE, device_count = 2, batch_rows = 4096,
                largest_reference_shard_rows = own[1])),
        build_timing = list(cpu_worker_limit = 8, build_waves = 1,
            device_cpu_team_limit = c(4, 4), device_build_seconds = c(3, 4)))
    verify <- function(x) .knn_owner_evidence(x, n, 0:1)
    verify(fit)
    reject(.knn_owner_evidence(fit, n, 0:3))
    for (field in names(search)) {
        bad <- fit
        bad$search_timing[[paste0(field, "_other")]] <- search[[field]]
        bad$search_timing[[field]] <- NULL
        reject(verify(bad))
    }
    reject(verify(within(fit, search_timing$device_owner_rerank_rows <- remote)))
    reject(verify(within(fit, search_timing$device_query_seconds <- c(5, 3))))
    reject(verify(within(fit, search_timing$device_cagra_search_seconds <- c(Inf, 3))))
    reject(verify(within(fit, distribution_plan$owner_reuse <- FALSE)))
    reject(verify(within(fit, distribution_plan$owner_reuse <- 1)))
    reject(verify(within(fit, distribution_plan$query_and_result_bytes_upper_bound <- 1)))
    reject(verify(within(fit, build_timing$device_cpu_team_limit <- c(5, 4))))
    reject(verify(within(fit, device_free_bytes_at_build <- c(400, 330))))
    reject(verify(within(fit, distribution_plan <- NULL)))
}

test_runners()
test_owner_evidence()
cat("PASS: CPU-only Figure 6 KNN contracts, exact holdouts and rejection checks\n")
