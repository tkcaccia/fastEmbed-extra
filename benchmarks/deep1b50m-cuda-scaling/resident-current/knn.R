# Figure 6, resident Deep1B. Source resident-common.R and load the graph
# validator once before benchmarking. Load x before entering the measured call.
.knn_current_call <- function(...) fastEmbedR::precompute_knn(...)

# The earlier sharded runner searched both reference halves for each row.
# Newer builds can rerank local candidates and search just the other half.
# Both routes still return one candidate list per query on every device.
.knn_owner_budget <- function(fit, n) {
    plan <- fit[["distribution_plan"]]
    selection <- fit[["knn_selection"]]
    admission <- selection[["cuda_cagra_admission"]]
    memory <- fit[["device_bytes_estimate"]]
    free <- fit[["device_free_bytes_at_build"]]
    scalar <- function(value)
        is.numeric(value) && length(value) == 1L && is.finite(value) && value > 0
    pair <- function(value)
        is.numeric(value) && length(value) == 2L && all(is.finite(value) & value > 0)
    stopifnot(n >= 4 * 4096, identical(selection[["provider"]], "faissR"),
        identical(selection[["backend"]], "cuda"), identical(selection[["method"]], "cagra_width4"),
        isTRUE(selection[["target_recall"]] == 0.99), isTRUE(admission[["fits"]]),
        isTRUE(admission[["device_count"]] == 2), isTRUE(admission[["batch_rows"]] == 4096),
        isTRUE(admission[["largest_reference_shard_rows"]] == ceiling(n / 2)),
        scalar(plan[["host_workspace_bytes"]]), scalar(fit[["host_workspace_required_bytes"]]),
        plan[["host_workspace_bytes"]] == fit[["host_workspace_required_bytes"]],
        scalar(plan[["max_device_bytes_estimate"]]), scalar(plan[["min_device_budget_bytes"]]),
        plan[["max_device_bytes_estimate"]] <= plan[["min_device_budget_bytes"]],
        pair(memory), pair(free), max(memory) <= plan[["max_device_bytes_estimate"]],
        plan[["max_device_bytes_estimate"]] <= 0.9 * min(free))
}

.knn_owner_evidence <- function(fit, n, devices) {
    plan <- fit[["distribution_plan"]]
    search <- fit[["search_timing"]]
    build <- fit[["build_timing"]]
    marked <- "owner_reuse" %in% names(plan)
    stopifnot(marked == ("target_recall" %in% names(plan)))
    if (marked) {
        stopifnot(is.logical(plan[["owner_reuse"]]), length(plan[["owner_reuse"]]) == 1L,
            !is.na(plan[["owner_reuse"]]), is.numeric(plan[["target_recall"]]),
            isTRUE(plan[["target_recall"]] == 0.99))
    }
    if (!isTRUE(plan[["owner_reuse"]])) {
        stopifnot(!any(grepl("^device_(owner|cagra_search)", names(search))))
        if (length(devices) == 2L && identical(fit[["distribution"]], "sharded")) {
            stopifnot(is.numeric(plan[["query_and_result_bytes_upper_bound"]]),
                isTRUE(plan[["query_and_result_bytes_upper_bound"]] ==
                    2 * n * (4 * 96 + 12 * 31)))
        }
        return(invisible(NULL))
    }
    .knn_owner_budget(fit, n)
    local <- c(ceiling(n / 2), floor(n / 2))
    remote <- rev(local)
    pair <- function(value) is.numeric(value) && is.null(dim(value)) &&
        length(value) == 2L && all(is.finite(value) & value > 0)
    exact <- function(value, expected) pair(value) && all(value == expected)
    teams <- build[["device_cpu_team_limit"]]
    gpu <- search[["device_cagra_search_seconds"]]
    rerank <- search[["device_owner_rerank_seconds"]]
    seconds <- search[["device_query_seconds"]]
    stopifnot(identical(devices, 0:1), identical(fit[["distribution"]], "sharded"),
        identical(plan[["requested"]], "auto"), identical(plan[["selected"]], "sharded"),
        exact(fit[["shard_rows"]], local), isTRUE(fit[["query_merge_overlap_enabled"]]),
        isTRUE(build[["cpu_worker_limit"]] == 8), isTRUE(build[["build_waves"]] == 1),
        pair(teams), all(teams == floor(teams)), sum(teams) <= 8,
        pair(build[["device_build_seconds"]]), pair(gpu), pair(rerank), pair(seconds),
        all(abs(seconds - gpu - rerank) <= 1e-8 * pmax(1, seconds)),
        exact(search[["device_query_rows"]], n),
        exact(search[["device_owner_rerank_rows"]], local),
        exact(search[["device_cagra_search_rows"]], remote),
        exact(search[["device_query_upload_bytes"]], 4 * 96 * remote),
        exact(search[["device_owner_id_upload_bytes"]], 4 * 64 * local),
        exact(search[["device_candidate_download_bytes"]], 12 * 31 * n),
        is.numeric(plan[["query_and_result_bytes_upper_bound"]]),
        isTRUE(plan[["query_and_result_bytes_upper_bound"]] ==
            n * (4 * 96 + 4 * 64 + 2 * 12 * 31)))
    invisible(NULL)
}

.knn_current_config <- function(fit, n, devices) {
    count <- length(devices)
    one <- count == 1L
    engine <- if (one) "cuda_cuvs_cagra" else "cuda_cuvs_multi_cagra"
    s <- fit$cagra_settings
    stopifnot(identical(fit$backend_used, engine), !isTRUE(fit$cpu_fallback),
        identical(fit$knn_provider, "faissR"), identical(fit$result_residency, "host"),
        identical(fit$exclude_self, TRUE), identical(fit$metric, "euclidean"),
        isTRUE(fit$index_base == 1L), identical(fit$full_host_input_copy, FALSE),
        identical(dim(fit$indices), c(n, 30L)), is.integer(fit$indices),
        identical(dim(fit$distances), c(n, 30L)), inherits(fit$distances, "float32"),
        isTRUE(fit$input_bytes == 4 * n * 96), isTRUE(fit$output_bytes == 8 * n * 30),
        isTRUE(fit$target_recall == 0.99), identical(s$builder, "nn_descent"),
        isTRUE(s$width == 4L), isTRUE(s$queue == 384L),
        isTRUE(s$graph_degree == 32L), isTRUE(s$intermediate_degree == 64L),
        isTRUE(s$batch_rows == (if (one) 512L else 4096L)),
        isTRUE(fit$nn_descent_niter == 20L))
    .knn_owner_evidence(fit, n, devices)
    if (one) {
        stopifnot(is.null(fit$devices) || identical(as.integer(fit$devices), devices))
        distribution <- "single"
        references <- queries <- n
        groups <- 1L
    } else {
        plan <- fit$distribution_plan
        distribution <- fit$distribution
        groups <- switch(distribution, sharded = 1L, hybrid = 2L,
            replicated = count, stop("Unexpected resident CAGRA distribution"))
        references <- if (distribution == "replicated")
            fit$device_reference_rows else fit$shard_rows
        queries <- fit$search_timing$device_query_rows
        shard_count <- count %/% groups
        stopifnot(identical(as.integer(fit$devices), devices),
            identical(plan$requested, "auto"), identical(plan$selected, distribution),
            isTRUE(plan$query_groups == groups),
            isTRUE(plan$reference_shards == shard_count),
            isTRUE(fit$index_build_count == shard_count),
            length(references) == count, length(queries) == count,
            all(is.finite(references)), all(is.finite(queries)),
            all(references > 0 & references == floor(references)),
            all(queries > 0 & queries == floor(queries)),
            all(colSums(matrix(as.double(references), nrow = shard_count)) == n),
            all(rowSums(matrix(as.double(queries), nrow = shard_count)) == n),
            isTRUE(fit$replication_bytes == 4 * n * (96 + 32) * (groups - 1)))
        if (distribution == "hybrid") {
            left <- seq_len(shard_count)
            right <- left + shard_count
            first <- fit$search_timing$device_query_first
            stopifnot(count >= 4L, length(first) == count,
                all(first[left] == 1), all(queries[left] == queries[1L]),
                all(first[right] == 1 + queries[1L]),
                all(references[left] == references[right]))
        }
    }
    # Keep scalar and per-device evidence without retaining an extra copy of
    # either graph matrix in the metadata. Build and search timers may overlap
    # upload, replication or assembly and must not be summed to recover elapsed.
    fields <- c("knn_provider", "knn_selection", "cagra_settings", "target_recall",
        "index_build_seconds", "build_seconds", "source_read_and_upload_seconds",
        "search_seconds", "graph_assembly_seconds", "query_search_and_merge_seconds",
        "query_merge_overlap_enabled", "index_replication_seconds", "replication_bytes",
        "index_build_count", "distribution_plan", "nn_descent_niter", "input_bytes",
        "output_bytes", "search_timing", "build_timing", "device_bytes_estimate",
        "device_free_bytes_at_build", "host_workspace_required_bytes")
    cfg <- unclass(fit)[intersect(fields, names(fit))]
    if (!one) cfg$distribution_plan$relative_work <-
        as.list(cfg$distribution_plan$relative_work)
    cfg$distribution <- distribution
    cfg$actual_backend <- engine
    cfg$gpu_devices <- devices
    cfg$device_reference_rows <- references
    cfg$per_device_work <- queries
    cfg$timing_scope <- "Resident precompute_knn with host output, excluding input loading and audit"
    cfg
}

benchmark_knn_current <- function(x, devices, workers = 8L, seed = 42L) {
    devices <- .resident_inputs(x, list(), devices, workers, seed)
    stopifnot(!isTRUE(attr(x, "faissR_row_major_float32", exact = TRUE)),
        identical(Sys.getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER", "20"), "20"))
    # Use the same public selector as the historical runner. Do not force
    # width4 directly: explicit method selection bypasses the size profile.
    old <- options(n.cores = workers, fastEmbedR.cuda_knn_method = "auto",
        faissR.cuvs_cagra_profile = NULL, faissR.cuvs_cagra_resident_search = NULL,
        faissR.cuvs_cagra_distribution = "auto", faissR.cuvs_cagra_overlap = NULL)
    on.exit(options(old))
    requested <- if (length(devices) == 1L) NULL else devices
    set.seed(seed)
    clock <- .resident_clock()
    fit <- clock$stage("knn", .knn_current_call(x, k = 30L, metric = "euclidean",
        backend = "cuda", n.cores = workers, storage = "resident",
        target_recall = 0.99, devices = requested))
    stages <- clock$values()
    config <- .knn_current_config(fit, nrow(x), devices)
    graph <- list(indices = fit$indices, distances = fit$distances,
        index_base = 1L, exclude_self = TRUE, metric = "euclidean")
    list(graph = graph, config = config, stages = stages, seconds = stages$knn)
}

# The historical exact-50m.csv has 128 one-based query IDs. Its Python
# runner sorted them and reserved rows[1::2], i.e. even positions in R.
# A supplied holdout vector contains query IDs, never indices into the CSV.
audit_knn_current <- function(graph, exact, holdout = NULL, workers = 8L,
                              validate = validate_resident_knn_cpp) {
    n <- nrow(graph$indices)
    checked <- .resident_graph(graph, n, workers, validate)
    if (is.character(exact) && length(exact) == 1L)
        exact <- utils::read.csv(exact, check.names = FALSE)
    stopifnot(is.data.frame(exact),
        identical(names(exact), c("row", "rank", "neighbor")),
        all(vapply(exact, function(v) is.numeric(v) && all(is.finite(v)) &&
            all(v == floor(v)), logical(1))),
        all(exact$row >= 1 & exact$row <= n),
        all(exact$neighbor >= 1 & exact$neighbor <= n),
        all(exact$neighbor != exact$row))
    exact <- exact[order(exact$row, exact$rank), , drop = FALSE]
    rows <- unique(exact$row)
    stopifnot(length(rows) >= 2L, length(rows) %% 2L == 0L,
        n != 50000000L || length(rows) == 128L,
        nrow(exact) == 30 * length(rows),
        all(exact$row == rep(rows, each = 30L)),
        all(exact$rank == rep(seq_len(30L), length(rows))))
    if (is.null(holdout)) holdout <- rows[seq.int(2L, length(rows), by = 2L)]
    stopifnot(is.numeric(holdout), !anyDuplicated(holdout),
        length(holdout) == length(rows) / 2L, all(holdout %in% rows))
    held <- rows %in% holdout
    reference <- matrix(exact$neighbor, ncol = 30L, byrow = TRUE)
    observed <- checked$indices[rows, , drop = FALSE]
    recall <- vapply(seq_along(rows), function(i) {
        stopifnot(!anyDuplicated(reference[i, ]))
        sum(observed[i, ] %in% reference[i, ]) / 30
    }, numeric(1))
    avg <- mean(recall)
    independent <- mean(recall[held])
    list(queries = length(rows), reference_rows = n, k = 30L,
        mean_recall = avg, min_recall = min(recall), screen_recall = mean(recall[!held]),
        holdout_queries = sum(held), holdout_recall = independent,
        passed = min(avg, independent) > 0.99,
        query_rows = rows, held_out = held, per_query_recall = recall)
}

# Export only the fixed query panel. The full graph goes to the two
# embedding workers in memory with the original distances intact.
export_knn_current <- function(graph, rows, path) {
    n <- nrow(graph$indices)
    stopifnot(is.integer(graph$indices), ncol(graph$indices) == 30L,
        is.numeric(rows), length(rows) > 0L, !anyDuplicated(rows),
        all(is.finite(rows)), all(rows == floor(rows) & rows >= 1 & rows <= n),
        n != 50000000L || length(rows) == 128L, is.character(path),
        length(path) == 1L, !file.exists(path))
    rows <- as.integer(rows)
    selection <- graph$indices[rows, , drop = FALSE]
    stopifnot(!anyNA(selection), all(selection >= 1L & selection <= n),
        all(selection != rows), !any(apply(selection, 1L, anyDuplicated) > 0L))
    records <- data.frame(row = rep(rows, each = 30L),
        rank = rep(seq_len(30L), length(rows)), neighbor = c(t(selection)))
    utils::write.csv(records, path, row.names = FALSE, quote = FALSE)
    invisible(records)
}
