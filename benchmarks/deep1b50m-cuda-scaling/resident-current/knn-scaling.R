# Figure 6, resident KNN only. Run once per allocation from this directory.
# Keep the 26 December runner intact for its original measurements.
check_file <- function(path, expected) {
    path <- normalizePath(path, mustWork = TRUE)
    before <- file.info(path)[c("size", "mtime", "ctime")]
    text <- system2("sha256sum", c("--", shQuote(path)), stdout = TRUE)
    stopifnot(is.null(attr(text, "status")), length(text) == 1L,
              identical(substr(text, 1L, 64L), expected),
              identical(before, file.info(path)[names(before)]))
    before
}

scaling_reference <- function(path) {
    qpath <- paste0(path, ".queries")
    check_file(qpath, "bfeace7ab1899b41f5b4ea5506b407126701c8c4205214080e5c2d8382df8bdc")
    check_file(path, "dfc395311e5a298119f36f55dd647077943a0ed2bf9b5cd6de1394011e29cd32")
    read <- function(p, n) 1L + readBin(p, integer(), n, 4L, endian = "little")
    list(q = read(qpath, 1152L),
         gold = matrix(read(path, 34560L), ncol = 30L, byrow = TRUE))
}

scaling_recall <- function(observed, gold) {
    stopifnot(identical(dim(observed), c(1152L, 30L)),
              identical(dim(observed), dim(gold)), !anyNA(observed), !anyNA(gold))
    count <- vapply(seq_len(1152L), function(i) {
        stopifnot(!anyDuplicated(observed[i, ]), !anyDuplicated(gold[i, ]))
        sum(observed[i, ] %in% gold[i, ])
    }, integer(1))
    panels <- list(combined = 1:1152, official = 1:128, screen = seq(1, 128, 2),
                   heldout = seq(2, 128, 2), independent = 129:1152)
    hits <- vapply(panels, function(i) sum(count[i]), integer(1))
    recall <- hits / (30 * lengths(panels))
    list(hits = as.list(hits), recall = as.list(recall), min_hits = min(count),
         passed = min(count) > 0 && all(recall > .99))
}

scaling_checks <- function(search, q) {
    attempts <- search[["owner_attempts"]]
    m <- length(attempts)
    stopifnot(m %in% 1:2, ("retry_pilot" %in% names(search)) == (m == 2L),
              identical(search$owner_remote_queue_policy, "merged_block_pilot_v2"))
    for (i in seq_len(m)) {
        pilot <- search[[c("owner_pilot", "retry_pilot")[i]]]
        audit <- attempts[[i]][["frozen_graph_check"]]
        for (ids in list(pilot$sampled_rows, audit$row_ids)) {
            stopifnot(is.numeric(ids), length(ids) > 0L, all(is.finite(ids)),
                      all(ids > 0L & ids <= 50000000L), !any(ids %in% q))
        }
    }
}

scaling_distribution <- function(fit, devices, n) {
    g <- length(devices)
    if (g == 1L) {
        stopifnot(identical(as.integer(fit$device_ids), devices),
                  identical(fit$input_layout, "column_major"),
                  identical(fit$input_type, "float32"),
                  isTRUE(fit$nn_descent_niter == 20))
        return("single")
    }
    mode <- if (g == 2L) "sharded" else "hybrid"
    groups <- g %/% 2L
    plan <- fit$distribution_plan
    queries <- fit$search_timing$device_query_rows
    stopifnot(identical(as.integer(fit$devices), devices),
              identical(fit$distribution, mode),
              identical(plan$requested, "auto"), identical(plan$selected, mode),
              isTRUE(plan$query_groups == groups), isTRUE(plan$reference_shards == 2),
              isTRUE(fit$index_build_count == 2), length(fit$shard_rows) == g,
              all(fit$shard_rows == n/2), length(queries) == g,
              all(queries > 0), all(queries == floor(queries)),
              all(rowSums(matrix(queries, 2L)) == n),
              isTRUE(fit$replication_bytes == 4 * n * (96 + 32) * (groups - 1)))
    limits <- fit$build_timing$builder_final_iteration_limits
    stopifnot(length(limits) == 2L, all(limits %in% c(8L, 20L)))
    mode
}

scaling_config <- function(fit, devices, n) {
    one <- length(devices) == 1L
    engine <- if (one) "cuda_cuvs_cagra" else "cuda_cuvs_multi_cagra"
    s <- fit$cagra_settings
    stopifnot(identical(fit$knn_provider, "faissR"),
              identical(fit$backend_used, engine), !isTRUE(fit$cpu_fallback),
              identical(fit$result_residency, "host"), isTRUE(fit$exclude_self),
              identical(fit$metric, "euclidean"), isTRUE(fit$index_base == 1L),
              identical(fit$full_host_input_copy, FALSE),
              isTRUE(fit$input_bytes == 4 * n * 96), isTRUE(fit$output_bytes == 8 * n * 30),
              isTRUE(fit$target_recall == .99), identical(s$builder, "nn_descent"),
              isTRUE(s$width == 4L), isTRUE(s$queue == 384L),
              isTRUE(s$graph_degree == 32L), isTRUE(s$intermediate_degree == 64L),
              isTRUE(s$batch_rows == (if (one) 512L else 4096L)))
    mode <- scaling_distribution(fit, devices, n)
    keep <- c("knn_provider", "backend_used", "cagra_settings", "nn_descent_niter",
              "target_recall", "index_build_seconds", "build_seconds",
              "source_read_and_upload_seconds", "search_seconds", "graph_assembly_seconds",
              "query_search_and_merge_seconds", "replication_bytes", "index_build_count",
              "build_timing", "search_timing")
    c(list(distribution = mode, devices = devices), unclass(fit)[intersect(keep, names(fit))])
}

scaling_call <- function(x, devices, workers = 8L, seed = 42L) {
    devices <- .resident_inputs(x, list(), devices, workers, seed)
    stopifnot(!isTRUE(attr(x, "faissR_row_major_float32", exact = TRUE)),
              !nzchar(Sys.getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER")))
    old <- options(n.cores = workers, fastEmbedR.cuda_knn_method = "auto",
        faissR.cuvs_cagra_profile = NULL, faissR.cuvs_cagra_resident_search = NULL,
        faissR.cuvs_search_width = NULL, faissR.cuvs_itopk_size = NULL,
        faissR.cuvs_cagra_distribution = "auto", faissR.cuvs_cagra_overlap = NULL)
    on.exit(options(old))
    set.seed(seed)
    clock <- .resident_clock()
    fit <- clock$stage("knn", .knn_current_call(x, k = 30L, metric = "euclidean",
        backend = "cuda", n.cores = workers, storage = "resident",
        target_recall = 0.99, devices = devices))
    stages <- clock$values()
    config <- scaling_config(fit, devices, nrow(x))
    graph <- list(indices = fit$indices, distances = fit$distances,
                  index_base = 1L, exclude_self = TRUE, metric = "euclidean")
    list(graph = graph, config = config, stages = stages, seconds = stages$knn)
}

run_scaling <- function(work, gold, dest, count, validator) {
    stopifnot(count %in% c("1", "2", "4", "8"), !file.exists(dest))
    g <- as.integer(count)
    devices <- seq_len(g) - 1L
    n <- 50000000L
    stopifnot(faissR::cuda_available(), faissR::cuvs_available(),
              fastEmbedR:::massive_cuda_device_count_cpp() == g,
              fastEmbedR:::massive_nccl_available_cpp(),
              length(unique(fastEmbedR:::massive_cuda_device_uuids(devices))) == g)
    ref <- scaling_reference(gold)
    validate <- load_validator(validator)
    input <- file.path(work, "input.f32")
    stamp <- check_file(input, "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890")
    stopifnot(dir.create(dest))
    old <- options(n.cores = 8L, memory_limit = NULL)
    on.exit(options(old))
    x <- read_resident_features(work, n)
    stopifnot(identical(stamp, file.info(input)[names(stamp)]))
    io <- read_process_io()
    result <- measure_current("knn", function() scaling_call(x, devices), dest)
    traffic <- fit_io(io, read_process_io())
    graph <- .resident_graph(result$graph, n, 8L, validate)
    quality <- scaling_recall(graph$indices[ref$q, , drop = FALSE], ref$gold)
    if (g > 1L) scaling_checks(result$config$search_timing, ref$q)
    shared <- "../resident-paired-20261211/runner-source/shared/input-receipt.json"
    check_file(shared, "506b0f59e0c7bf8779ef93c42addfc00dbb70dc8687e2a3ee62f1964e9a14bc7")
    panel <- jsonlite::read_json(shared, simplifyVector = TRUE)$evaluation_rows
    stopifnot(length(panel) == 2000L, !any(panel %in% ref$q))
    quality$worker_distances <- check_graph_distances(
        x, graph, c(ref$q[1:128], panel))
    quality$distances <- check_graph_distances(x, graph, ref$q)
    quality$process_io_including_receipt <- traffic
    publish_receipt("knn-quality", quality, dest)
    stopifnot(quality$passed)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    stopifnot(length(args) == 5L)
    source("measure.R", local = TRUE)
    do.call(run_scaling, as.list(args))
}
