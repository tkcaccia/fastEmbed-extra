# Run from compute-qualification so the standard fbin scan, query split,
# profile, clock and output checks come from the same protocol as scale.R.
source("protocol.R", local = TRUE)
source("planner-check/audit.R", local = TRUE)
stopifnot(n %in% c(131075L, 1000000L), g == 4L,
    identical(get0("cuvs_cagra_distribution_version", asNamespace("faissR"),
                   inherits = FALSE), 1L),
    identical(Sys.getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER", "20"), "20"))
dev <- seq_len(g) - 1L
limits <- list(ram = params$memory_limit_bytes, vram = 4 * 1024^3)
options(memory_limit = limits, faissR.cuvs_cagra_overlap = TRUE,
    faissR.cuvs_cagra_resident_search = NULL)
target <- 0.99
# One four-arm sweep by default. Rotate the order for requested repeats.
repeats <- as.integer(Sys.getenv("FER_PLANNER_REPEATS", "1"))
stopifnot(repeats %in% 1:4)
modes <- c("sharded", "hybrid", "replicated", "auto")
emit("planner-input", query_ids = q, profile = params, budget_bytes = limits,
    seed = 4771L, width = 4L, queue = 384L, nn_descent_niter = 20L,
    target = target, repeats = repeats, cards = dev, workers = getOption("n.cores"))
measure_distribution <- function(request, label) {
    set.seed(4771L)
    result <- timed(label, profile(dev, request))
    f <- result$value
    # Timed interval ends before float conversion, the exact scan and audit.
    d <- as_dbl(f$distances)
    check_graph(f$indices, d)
    scores <- agreement(f$indices[q, , drop = FALSE], ref)
    settings <- f$cagra_settings
    stopifnot(identical(settings$builder, "nn_descent"),
        settings$width == 4L, settings$queue == 384L,
        settings$graph_degree == params$graph_degree,
        settings$intermediate_degree == params$intermediate_degree,
        f$nn_descent_niter == 20L)
    error <- audit_distances(x, f$indices, d, q)
    ok <- all(is.finite(scores)) && all(scores > target)
    # jsonlite drops vector names in arrays. Keep the three score labels.
    plan <- f$distribution_plan
    plan$relative_work <- as.list(plan$relative_work)
    emit(label, request = request, distribution = f$distribution,
        seconds = result$seconds, engine = f$backend_used, devices = f$devices,
        distribution_plan = plan, recall = as.list(scores),
        recall_above_target = ok, max_normalized_squared_distance_error = error,
        index_build_count = f$index_build_count,
        build_seconds = f$index_build_seconds,
        source_upload_seconds = f$source_read_and_upload_seconds,
        native_build_seconds = f$build_seconds,
        replication_seconds = f$index_replication_seconds,
        query_wall = f$query_search_and_merge_seconds,
        assembly_seconds = f$graph_assembly_seconds,
        search_seconds = f$search_seconds,
        overlap_enabled = f$query_merge_overlap_enabled,
        query_detail = f$search_timing, build_detail = f$build_timing,
        logical_replication_bytes = f$replication_bytes,
        input_bytes = f$input_bytes, output_bytes = f$output_bytes,
        shard_rows = f$shard_rows, device_reference_rows = f$device_reference_rows,
        device_bytes_estimate = f$device_bytes_estimate,
        device_free_bytes = f$device_free_bytes_at_build,
        device_ids = f$device_ids, batch = f$query_batch_rows,
        search_batch_size = f$search_batch_size, merge = f$merge,
        host_workspace_required_bytes = f$host_workspace_required_bytes,
        provider = f$knn_provider, full_host_input_copy = f$full_host_input_copy,
        exact = f$exact, index_base = f$index_base,
        exclude_self = f$exclude_self, distance_type = f$distance_type)
    # Keep timing evidence even if a later structural check rejects the case.
    audit_plan(f, request, result$seconds, n, ncol(x), k, g, batch,
               params$graph_degree, limits$ram, limits$vram)
    if (!ok) stop("Recall@30 did not exceed 0.99 in both splits")
    list(selected = f$distribution, seconds = result$seconds,
         screen = unname(scores["screen"]), holdout = unname(scores["holdout"]))
}

runs <- list()
failed <- character()
for (i in seq_len(repeats)) {
    order_i <- modes[(seq_along(modes) + i - 2L) %% length(modes) + 1L]
    for (mode in order_i) {
        key <- sprintf("planner-%s-%d-r%d", mode, g, i)
        value <- tryCatch(measure_distribution(mode, key), error = function(e) {
            emit(paste0("planner-failure-", mode, "-r", i),
                request = mode, error = conditionMessage(e))
            NULL
        })
        if (is.null(value)) failed <- c(failed, key)
        else runs[[key]] <- value
    }
}
if (length(failed)) stop("Failed planner cases: ", paste(failed, collapse = ", "))
stopifnot(length(runs) == length(modes) * repeats)
medians <- setNames(vapply(modes, function(mode) {
    keys <- sprintf("planner-%s-%d-r%d", mode, g, seq_len(repeats))
    median(vapply(runs[keys], function(run) run$seconds, numeric(1)))
}, numeric(1)), modes)
emit("planner-complete", fits = runs, seconds_median = as.list(medians),
    speedup_vs_sharded = as.list(medians[["sharded"]] / medians),
    recall_above_target = TRUE, runs_per_mode = repeats)
