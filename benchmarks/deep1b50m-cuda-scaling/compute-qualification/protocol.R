# Qualification only. No benchmark package source is loaded from this folder.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) stop("usage: qualification input.fbin rows host|1|2|4|8 output")
n <- as.integer(args[2])
host <- identical(args[3], "host")
g <- if (host) 0L else as.integer(args[3])
out <- args[4]
k <- 30L
stopifnot(n >= 4099L, n <= 50000000L, host || g %in% c(1L,2L,4L,8L))
if (!dir.create(out, recursive = TRUE)) stop("Need a fresh output folder")
options(warn = 1, n.cores = max(2L, g))
suppressPackageStartupMessages(library(fastEmbedR))
invisible(suppressPackageStartupMessages(loadNamespace("faissR")))
stopifnot(as.character(packageVersion("fastEmbedR")) == "0.2",
    as.character(packageVersion("faissR")) == "0.1.3")
as_dbl <- function(x) {
    if (inherits(x, "float32")) return(float::dbl(x))
    as.matrix(x)
}
emit <- function(.case_id, ...) {
    entry <- list(case = .case_id, timestamp = as.numeric(Sys.time()), ...)
    json <- jsonlite::toJSON(entry, auto_unbox = TRUE, digits = 12,
        matrix = "rowmajor", null = "null")
    writeLines(json, file.path(out, paste0(.case_id, ".json")))
    cat("RECEIPT", json, "\n")
    flush(stdout())
}
clock <- function() proc.time()[["elapsed"]]
timed <- function(label, expr) {
    gc()
    cat("BEGIN", label, sprintf("%.4f", as.numeric(Sys.time())), "\n")
    flush(stdout())
    start <- clock()
    value <- force(expr)
    seconds <- clock() - start
    cat("END", label, sprintf("%.4f", as.numeric(Sys.time())), "\n")
    flush(stdout())
    list(value = value, seconds = seconds)
}
read_input <- function(path) {
    f <- file(path, "rb")
    on.exit(close(f))
    h <- readBin(f, "integer", n = 2L, size = 4L, endian = "little")
    stopifnot(length(h) == 2L, h[1] >= n, h[2] == 96L)
    count <- as.double(n) * h[2]
    v <- readBin(f, "numeric", size = 4L, n = count, endian = "little")
    stopifnot(length(v) == count, all(is.finite(v)))
    matrix(v, nrow = n, byrow = TRUE)
}
relative <- function(x, ref) {
    stopifnot(identical(dim(x), dim(ref)), all(is.finite(x)),
        all(is.finite(ref)), sum(ref^2) > 0)
    sqrt(sum((x - ref)^2) / sum(ref^2))
}
# Exact CPU reference for fixed random and separately held-out queries.
nearest <- function(x, q, width) {
    norm <- rowSums(x^2)
    ans <- matrix(0L, length(q), width)
    for (start in seq(1L, length(q), 16L)) {
        r <- start:min(length(q), start + 15L)
        d <- norm - 2 * tcrossprod(x, x[q[r], , drop = FALSE])
        for (j in seq_along(r)) {
            d[q[r[j]], j] <- Inf
            ans[r[j], ] <- head(order(d[, j], method = "radix"), width)
        }
    }
    ans
}
agreement <- function(a, b) {
    stopifnot(identical(dim(a), dim(b)))
    v <- vapply(seq_len(nrow(a)), function(i)
        length(intersect(a[i, ], b[i, ])) / ncol(a), numeric(1))
    c(screen = mean(head(v, length(v)/2)), holdout = mean(tail(v,length(v)/2)))
}
check_graph <- function(ids, distances) {
    stopifnot(identical(dim(ids), c(n, k)), identical(dim(distances), c(n, k)),
        all(is.finite(ids)), all(ids >= 1L & ids <= n), all(ids == floor(ids)),
        all(ids != seq_len(n)), all(is.finite(distances)), min(distances) >= 0)
    for (j in seq_len(k - 1L)) {
        stopifnot(all(distances[, j] <= distances[, j+1L] + 1e-6))
        for (i in (j+1L):k) stopifnot(all(ids[, j] != ids[, i]))
    }
}
x <- read_input(args[1])
set.seed(4771)
q <- sample.int(n, 256L)
ref <- nearest(x, q, k)
emit("input", n = n, features = ncol(x), query_seed = 4771,
    queries_per_split = length(q) / 2L, neighbors = k, gpus = g,
    versions = lapply(list(fastEmbedR="fastEmbedR", faissR="faissR"), function(p)
        as.character(packageVersion(p))))
if (host) {
    # Validate the reference and the audit on real rows without using CUDA.
    brute <- t(vapply(head(q, 16), function(i) {
        d <- rowSums((x - x[rep(i,n), ])^2)
        d[i] <- Inf
        order(d)[seq_len(k)]
    }, integer(k)))
    stopifnot(identical(brute, ref[1:16, ]), all(agreement(ref,ref) == 1))
    ids <- outer(seq_len(n)-1L, seq_len(k), function(i,j) (i+j) %% n + 1L)
    d <- matrix(rep(seq_len(k), each = n), nrow = n)
    check_graph(ids, d)
    ids[n,k] <- ids[n,k-1L]
    stopifnot(inherits(try(check_graph(ids, d), silent=TRUE), "try-error"))
    emit("host_only", checked_exact_queries = nrow(brute),
        duplicate_last_row_rejected = TRUE, gpu_validation = FALSE)
    quit("no", status = 0L)
}
stopifnot(fastEmbedR:::embedding_cuda_available_cpp(),
    fastEmbedR:::massive_cuda_device_count_cpp() == g,
    fastEmbedR:::massive_nccl_available_cpp())
xf <- float::fl(x)
batch <- 4096L
params <- list(builder = "nn_descent", graph_degree = 32L,
    intermediate_degree = 64L, batch_rows = batch,
    memory_limit_bytes = 8 * 1024^3)
profile <- function(devices, mode) {
    old <- options(faissR.cuvs_cagra_distribution = mode)
    on.exit(options(old))
    fastEmbedR:::run_faissr_cuda_cagra(xf, k, "cagra_width4", "euclidean",
        "float32", 0.99, devices, params, max(2L, g))
}
graph_run <- function(devices, mode, label = paste0("knn-",mode)) {
    cards <- length(devices)
    result <- timed(label, profile(devices, mode))
    fit <- result$value
    idx <- fit$indices
    dist <- as_dbl(fit$distances)
    check_graph(idx, dist)
    recall <- agreement(idx[q, ], ref)
    if (length(devices) > 1L) {
        rows <- fit$search_timing$device_query_rows
        stopifnot(identical(fit$distribution, mode),
            length(rows) == cards, all(rows > 0),
            length(fit$search_timing$device_query_seconds) == cards,
            all(fit$search_timing$device_query_seconds > 0))
        if (mode == "replicated") {
            stopifnot(sum(rows) == n, length(fit$device_reference_rows) == cards,
                all(fit$device_reference_rows == n), fit$index_build_count == 1L,
                identical(fit$merge, "none"))
        } else if (mode == "hybrid") {
            stopifnot(fit$replica_groups == 2L,
                fit$index_build_count == cards/2, sum(fit$shard_rows) == 2*n,
                sum(rows) == n*cards/2, all(rows < n),
                isTRUE(fastEmbedR:::valid_hybrid_cagra(fit, n, NULL)))
        } else stopifnot(sum(fit$shard_rows) == n, all(rows == n),
            fit$index_build_count == cards)
    }
    emit(label, seconds = result$seconds, recall = as.list(recall),
        engine = fit$backend_used, devices = devices, distribution = fit$distribution,
        shard_rows = fit$shard_rows, replica_groups = fit$replica_groups,
        build_seconds = fit$index_build_seconds,
        query_wall = fit$query_search_and_merge_seconds,
        replication_seconds = fit$index_replication_seconds,
        logical_replication_bytes = fit$replication_bytes,
        query_detail = fit$search_timing, index_build_count = fit$index_build_count)
    list(ids = idx, distances = fit$distances, recall = recall)
}
