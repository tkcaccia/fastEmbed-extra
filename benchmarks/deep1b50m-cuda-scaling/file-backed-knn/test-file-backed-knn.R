# Base R only. Exercise dispatch and receipt guards with a tiny fake return.
# No CUDA, package installation, network access or feature matrix is needed.
source("../file-backed-embeddings/export-fixed.R")
source("file-backed-knn.R")
.knn_current_call <- function(...) list(...)
reject <- function(expr) stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))

fixture <- function() {
    root <- tempfile("file-knn-")
    stopifnot(dir.create(root))
    on.exit(unlink(root, recursive = TRUE))
    pins <- read.csv("replay-pins.csv", colClasses = "character")
    pkgs <- lapply(seq_len(nrow(pins)), function(i) list(
        version = pins$version[i], revision = pins$revision[i],
        native_sha256 = strrep("a", 64L)))
    names(pkgs) <- pins$package
    stopifnot(identical(fixed_builds(pkgs), pkgs))
    reject(fixed_builds(pkgs[-1L]))
    pkgs$faissR$revision <- strrep("a", 40L)
    reject(fixed_builds(pkgs))
    pkgs$faissR$revision <- pins$revision[pins$package == "faissR"]
    pkgs$fastEmbedR$revision <- NULL
    reject(fixed_builds(pkgs))
    pkgs$fastEmbedR$revision <- pins$revision[pins$package == "fastEmbedR"]
    reject(fixed_builds(c(pkgs, pkgs[1L])))
    pkgs$fastEmbedR$native_sha256 <- NULL
    reject(fixed_builds(pkgs))
    prefix <- file.path(root, "knn")
    n <- 32L
    files <- paste0(prefix, c(".indices.u32", ".distances.f32"))
    writeBin(rep(1:30, n), files[1], size = 4L, endian = "little")
    writeBin(rep(as.numeric(1:30), n), files[2], size = 4L, endian = "little")
    reject(file_knn_call(NULL, prefix, 3L))
    for (g in c(1L, 2L, 4L, 8L)) {
        call <- file_knn_call("input", prefix, g)
        stopifnot(identical(call[[1L]], "input"), call$output == prefix, call$k == 30L,
            call$backend == "cuda", call$n.cores == 8L, call$metric == "euclidean",
            call$storage == "file_backed", call$audit_rows == 0L, call$target_recall == .99,
            call$memory_limit$ram == 13743895347, call$memory_limit$vram == 4966055936,
            "devices" %in% names(call), identical(call$devices, if (g == 1L) NULL else seq_len(g) - 1L))
        fit <- list(n_vertices = n, k = 30L, validated = TRUE, index_reused = TRUE,
            indices_path = files[1], distances_path = files[2], backend = "cuda",
            knn_provider = "faissR", residency = "file-backed", device_ids = seq_len(g) - 1L,
            method = if (g == 1L) "cuda_cuvs_cagra_compact_routed" else
                "cuda_cuvs_multi_cagra_compact_routed",
            cagra_settings = list(search_width = 2, search_queue = 192, search_candidates = 64,
                target_recall = .99, rerank_shortlist = 96, nn_descent_iterations = 16,
                query_batch_rows = 4096, builder = "nn_descent", candidate_order = "cached_reference",
                shortlist_merge = "cuda_bitonic"),
            resources = list(memory_limit_bytes = 13743895347, vram_budget_bytes = 4966055936,
                device_bytes_estimate = 1024, cpu_worker_limit = 8, output_bytes = 8 * n * 30,
                reference_group_rows = c(16, 16), parallel = list(teams = 1, replicas = g)))
        check <- function(x) file_knn_checks(x, prefix, g, n, 1024)
        stopifnot(check(fit))
        reject(check(within(fit, backend <- "cpu")))
        reject(check(within(fit, validated <- FALSE)))
        reject(check(within(fit, device_ids <- 99L)))
        reject(check(within(fit, cagra_settings$builder <- "ivf")))
        reject(check(within(fit, resources$device_bytes_estimate <- 5 * 2^30)))
        reject(check(within(fit, resources$memory_limit_bytes <- NULL)))
        reject(file_knn_checks(fit, prefix, g, n, 13 * 2^30))
        if (g > 1L) reject(check(within(fit, resources$parallel$replicas <- 1L)))
    }
    writeBin(1L, files[2])
    reject(check(fit))
    unlink(files[1])
    reject(check(fit))
}
fixture()
cat("File-backed KNN dispatch and output guard fixtures passed.\n")
