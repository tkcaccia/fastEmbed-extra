# Independent reconstruction of the reference shards and control-flow batches.
# Offsets here are zero based. The public result contains one-based neighbors.
partition_sizes <- function(total, parts) {
    total %/% parts + as.integer(seq_len(parts) <= total %% parts)
}

expected_work <- function(method, n, p, k, cards, batch, degree) {
    groups <- switch(method, sharded = 1L, hybrid = 2L, replicated = cards,
                     stop("Unknown CAGRA mode"))
    stopifnot(cards %% groups == 0, method != "hybrid" || cards >= 4L)
    shards <- cards %/% groups
    reference <- partition_sizes(n, shards)
    batches <- ceiling(n / batch)
    if (batches >= groups) {
        ends <- pmin(n, cumsum(partition_sizes(batches, groups)) * as.double(batch))
        queries <- diff(c(0, ends))
    } else queries <- partition_sizes(n, groups)
    query_rows <- rep(queries, each = shards)
    query_first <- rep(cumsum(queries) - queries, each = shards)
    ref_rows <- rep(reference, groups)
    ref_first <- rep(cumsum(reference) - reference, groups)
    # An entire batch must belong to the card's reference range for it to
    # read directly from its index. Even a straddling tail is uploaded whole.
    uploads <- vapply(seq_len(cards), function(i) {
        start <- query_first[i]
        end <- start + query_rows[i]
        at <- seq(start, end - 1, by = batch)
        size <- pmin(end - at, batch)
        remote <- at < ref_first[i] | at + size > ref_first[i] + ref_rows[i]
        4 * p * sum(size[remote])
    }, numeric(1))
    list(groups = groups, shards = shards, ref = ref_rows,
        first = query_first + 1, rows = query_rows, uploads = uploads,
        downloads = 12 * (k + 1) * query_rows,
        copies = 4 * n * (p + degree) * (groups - 1))
}

assert_values <- function(actual, expected) {
    stopifnot(is.numeric(actual), length(actual) == length(expected),
        all(is.finite(actual)), all(actual == expected))
}

positive <- function(x, count = 1L, zero = FALSE) {
    stopifnot(is.numeric(x), length(x) == count, all(is.finite(x)),
        if (zero) all(x >= 0) else all(x > 0))
}

audit_plan <- function(fit, requested, seconds, n, p, k, cards, batch, degree,
                       host_limit, device_limit) {
    positive(seconds)
    plan <- fit$distribution_plan
    mode <- fit$distribution
    t <- fit$search_timing
    stopifnot(is.list(plan), is.list(t), identical(plan$requested, requested),
        identical(plan$selected, mode),
        requested == "auto" || identical(mode, requested),
        identical(fit$backend_used, "cuda_cuvs_multi_cagra"),
        identical(fit$knn_provider, "faissR"), identical(fit$exact, FALSE),
        identical(fit$exclude_self, TRUE), identical(fit$index_base, 1L),
        identical(fit$distance_type, "float32"),
        identical(fit$full_host_input_copy, FALSE))
    expected <- expected_work(mode, n, p, k, cards, batch, degree)
    assert_values(fit$devices, seq_len(cards) - 1L)
    assert_values(fit$device_ids, fit$devices)
    assert_values(plan$query_groups, expected$groups)
    assert_values(plan$reference_shards, expected$shards)
    assert_values(fit$index_build_count, expected$shards)
    assert_values(fit$query_batch_rows, batch)
    assert_values(fit$search_batch_size, batch)
    assert_values(t$device_query_rows, expected$rows)
    positive(t$device_query_seconds, cards)
    assert_values(t$device_query_upload_bytes, expected$uploads)
    assert_values(t$device_candidate_download_bytes, expected$downloads)
    assert_values(fit$replication_bytes, expected$copies)
    assert_values(plan$index_copy_bytes_estimate, expected$copies)
    assert_values(fit$input_bytes, 4 * n * p)
    assert_values(fit$output_bytes, 8 * n * k)
    positive(plan$query_and_result_bytes_upper_bound)
    stopifnot(sum(expected$uploads + expected$downloads) <=
                  plan$query_and_result_bytes_upper_bound)
    if (mode == "replicated") {
        assert_values(fit$device_reference_rows, expected$ref)
        positive(t$device_assembly_seconds, cards)
        stopifnot(identical(fit$merge, "none"),
                  identical(fit$query_merge_overlap_enabled, FALSE))
    } else {
        assert_values(fit$shard_rows, expected$ref)
        stopifnot(identical(fit$merge, "native_host"),
                  identical(fit$query_merge_overlap_enabled, TRUE))
        positive(t$query_and_merge_overlap_seconds, zero = TRUE)
        if (mode == "hybrid") {
            assert_values(fit$replica_groups, 2)
            assert_values(t$device_query_first, expected$first)
            assert_values(fit$device_reference_rows, expected$ref)
        }
    }
    positive(plan$host_workspace_bytes)
    positive(plan$min_device_budget_bytes)
    positive(fit$device_bytes_estimate, cards)
    positive(fit$device_free_bytes_at_build, cards)
    assert_values(plan$host_workspace_bytes, fit$host_workspace_required_bytes)
    assert_values(plan$max_device_bytes_estimate, max(fit$device_bytes_estimate))
    stopifnot(plan$host_workspace_bytes + fit$input_bytes + fit$output_bytes <= host_limit,
        plan$max_device_bytes_estimate <= plan$min_device_budget_bytes,
        plan$min_device_budget_bytes <= device_limit,
        all(fit$device_bytes_estimate <= fit$device_free_bytes_at_build))
    # These small NN-descent controls fit in every distribution. Validate
    # the planner margin without interpreting relative work as elapsed time.
    positive(plan$min_sm_ghz)
    scores <- plan$relative_work
    stopifnot(identical(names(scores), c("sharded", "hybrid", "replicated")))
    positive(scores, 3L)
    if (requested == "auto") {
        eligible <- c(TRUE, n %/% batch >= 4, n %/% batch >= 2 * cards)
        scores[!eligible] <- Inf
        best <- names(which.min(scores))
        predicted <- if (scores[[best]] * 1.1 < scores[["sharded"]])
            best else "sharded"
        stopifnot(identical(mode, predicted))
    }
    for (key in c("index_build_seconds", "source_read_and_upload_seconds",
            "build_seconds", "search_seconds", "query_search_and_merge_seconds",
            "graph_assembly_seconds")) positive(fit[[key]])
    positive(fit$index_replication_seconds, zero = TRUE)
    stopifnot((fit$index_replication_seconds == 0) == (mode == "sharded"),
        fit$index_replication_seconds <= fit$index_build_seconds,
        fit$graph_assembly_seconds <= fit$query_search_and_merge_seconds + 0.001,
        fit$index_build_seconds + fit$query_search_and_merge_seconds <= seconds + 0.005)
    invisible(TRUE)
}

# Per-query agreement uses the complete reference. Recheck the actual
# distances too, so an offset error cannot hide behind valid-looking IDs.
audit_distances <- function(x, ids, distances, queries) {
    sq_error <- vapply(queries, function(i) {
        points <- x[ids[i, ], , drop = FALSE]
        d2 <- rowSums(base::sweep(points, 2L, x[i, ])^2)
        max(abs(d2 - distances[i, ]^2) / (1 + d2))
    }, numeric(1))
    stopifnot(all(is.finite(sq_error)), max(sq_error) <= 1e-4)
    max(sq_error)
}
