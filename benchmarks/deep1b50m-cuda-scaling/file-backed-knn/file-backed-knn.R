# Figure 6 KNN protocol replay. Stage input.f32 with ../resident-current/inputs.py prepare.
# Run from this directory. Keep the expensive output audit outside the clock.
file_knn_limits <- list(ram = floor(12.8 * 2^30), vram = 4.625 * 2^30)
file_knn_input <- "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890"

file_knn_builds <- function(packages) {
    pins <- read.csv("replay-pins.csv", colClasses = "character")
    stopifnot(setequal(names(packages), pins$package))
    for (i in seq_len(nrow(pins))) {
        pkg <- packages[[pins$package[i]]]
        stopifnot(identical(pkg$version, pins$version[i]),
            identical(pkg$revision, pins$revision[i]),
            isTRUE(grepl("^[0-9a-f]{64}$", pkg$native_sha256)))
    }
    packages
}

file_knn_call <- function(x, prefix, width) {
    stopifnot(length(width) == 1L, width %in% c(1L, 2L, 4L, 8L))
    # Match the original call and let the package select CAGRA settings.
    .knn_current_call(x, k = 30L, metric = "euclidean", backend = "cuda",
        n.cores = 8L, storage = "file_backed", output = prefix,
        memory_limit = file_knn_limits, target_recall = 0.99,
        devices = if (width == 1L) NULL else seq_len(width) - 1L,
        audit_rows = 0L)
}

file_knn_checks <- function(fit, prefix, width, rows, peak) {
    p <- fit$resources
    s <- fit$cagra_settings
    many <- width > 1L
    route <- if (many) "cuda_cuvs_multi_cagra_compact_routed" else
        "cuda_cuvs_cagra_compact_routed"
    # Check measured settings after the call without forcing the selector.
    settings <- c(search_width = 2, search_queue = 192, search_candidates = 64,
        rerank_shortlist = 96, nn_descent_iterations = 16, query_batch_rows = 4096,
        target_recall = 0.99)
    stopifnot(isTRUE(fit$validated), isTRUE(fit$index_reused),
        identical(fit$backend, "cuda"), identical(fit$method, route),
        identical(fit$knn_provider, "faissR"), identical(fit$residency, "file-backed"),
        identical(as.integer(fit$device_ids), seq_len(width) - 1L),
        isTRUE(fit$n_vertices == rows), isTRUE(fit$k == 30L),
        identical(s$builder, "nn_descent"), identical(s$candidate_order, "cached_reference"),
        identical(s$shortlist_merge, "cuda_bitonic"),
        all(vapply(names(settings), function(k) isTRUE(s[[k]] == settings[[k]]), TRUE)),
        isTRUE(p$memory_limit_bytes == file_knn_limits$ram),
        isTRUE(p$vram_budget_bytes == file_knn_limits$vram),
        isTRUE(p$cpu_worker_limit == 8L),
        isTRUE(p$output_bytes == 8 * rows * 30),
        isTRUE(sum(p$reference_group_rows) == rows),
        isTRUE(p$device_bytes_estimate > 0), isTRUE(p$device_bytes_estimate <= file_knn_limits$vram),
        isTRUE(peak > 0), isTRUE(peak <= file_knn_limits$ram))
    if (many) stopifnot(isTRUE(p$parallel$teams * p$parallel$replicas == width))
    paths <- c(fit$indices_path, fit$distances_path)
    stopifnot(identical(unname(paths), paste0(prefix, c(".indices.u32", ".distances.f32"))),
        all(file_test("-f", paths)), all(file.size(paths) == 4 * rows * 30))
    invisible(TRUE)
}

run_file_knn <- function(work, dest, cards) {
    stopifnot(.Platform$endian == "little", cards %in% c("1", "2", "4", "8"),
        !file.exists(dest), Sys.getenv("OMP_NUM_THREADS") == "8",
        Sys.getenv("OMP_THREAD_LIMIT") == "8",
        !nzchar(Sys.getenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER")),
        !nzchar(Sys.getenv("FAISSR_CUVS_CAGRA_BATCH_SIZE")))
    width <- as.integer(cards)
    rows <- 50000000L
    stopifnot(faissR::cuvs_available(), faissR:::file_cagra_compact_supported_cpp(),
        fastEmbedR:::massive_cuda_device_count_cpp() == width,
        length(unique(fastEmbedR:::massive_cuda_device_uuids(seq_len(width) - 1L))) == width)
    packages <- file_knn_builds(fixed_packages())
    input <- normalizePath(file.path(work, "input.f32"), mustWork = TRUE)
    stopifnot(file.size(input) == 4 * rows * 96)
    stamp <- check_file(input, file_knn_input)
    x <- fastEmbedR::massive_matrix(input, rows, 96L, format = "f32", access = "stream")
    stopifnot(x$nrow == rows, x$ncol == 96L, x$offset_bytes == 0,
        identical(x$access, "stream"), dir.create(dest, mode = "0700"))
    prefix <- file.path(normalizePath(dest), "knn")
    set.seed(42L)
    before <- read_process_io()
    stamp_fit("BEGIN", "knn-50m")
    start <- proc.time()
    fit <- file_knn_call(x, prefix, width)
    elapsed <- proc.time() - start
    stamp_fit("END", "knn-50m")
    io <- fit_io(before, read_process_io())
    hwm <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    stopifnot(length(hwm) == 1L, identical(io$status, "measured"),
        elapsed[["elapsed"]] > 0, identical(stamp, file.info(input)[names(stamp)]))
    peak <- as.numeric(strsplit(hwm, "[[:space:]]+")[[1L]][2L]) * 1024
    file_knn_checks(fit, prefix, width, rows, peak)
    plan <- fit$resources
    stopifnot(identical(fixed_packages(), packages))
    # Emit a completion record only after both data files and the route pass.
    # Recall and the physical per-card peaks require the separate audits.
    publish_receipt("knn", list(width = width, n = rows, k = 30L, seed = 42L,
        workers = 8L, input_sha256 = file_knn_input,
        protocol = "file-backed-knn-replay", packages = packages,
        wall_s = elapsed[["elapsed"]], cpu_s = sum(elapsed[1:2]),
        peak_rss_bytes = peak, io = io$delta, limit = file_knn_limits,
        backend = fit$backend, provider = fit$knn_provider, route = fit$method,
        card = fit$device_ids, storage = fit$residency, validated = fit$validated,
        params = fit$cagra_settings, device_bytes_estimate = plan$device_bytes_estimate,
        teams = if (width == 1L) 1L else plan$parallel$teams,
        replicas = if (width == 1L) 1L else plan$parallel$replicas,
        routed_query_rows = plan$routed_query_rows, routing_s = fit$routing_seconds,
        build_and_upload_s = fit$build_and_upload_seconds,
        search_s = fit$knn_search_seconds, merge_and_write_s = fit$graph_write_seconds,
        fit_checks_passed = TRUE), dest)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    if (length(args) != 3L) stop("Usage: file-backed-knn.R WORK NEW_FIT_DIR CARDS")
    source("../resident-current/knn-scaling.R", local = TRUE)
    source("../resident-current/measure.R", local = TRUE, chdir = TRUE)
    source("../file-backed-embeddings/export-fixed.R", local = TRUE)
    do.call(run_file_knn, as.list(args))
}
