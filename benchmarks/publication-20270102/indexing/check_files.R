#!/usr/bin/env Rscript
# Supplementary Table S8. These are boundary checks, not full-data fits.
# Run with Rscript --vanilla check_files.R on a 64-bit Unix system.
# Set TMPDIR before starting R to a filesystem supporting sparse files of
# at least 2.4 TB logical length. Only a few blocks per file are written.

Sys.setenv(CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2",
           OMP_THREAD_LIMIT = "2", OPENBLAS_NUM_THREADS = "1",
           MKL_NUM_THREADS = "1", BLIS_NUM_THREADS = "1",
           VECLIB_MAXIMUM_THREADS = "1")
options(warn = 2, n.cores = 2L)

reject <- function(expression, pattern) {
    err <- tryCatch(force(expression), error = identity)
    stopifnot(inherits(err, "error"),
              grepl(pattern, conditionMessage(err), ignore.case = TRUE))
}

disk_kib <- function(path) {
    out <- system2("du", c("-k", shQuote(path)), stdout = TRUE)
    kib <- as.numeric(sub("[[:space:]].*$", "", out))
    stopifnot(is.null(attr(out, "status")), length(kib) == length(path),
              all(is.finite(kib)), all(kib > 0))
    sum(kib)
}

write_at <- function(path, offset, write_data) {
    con <- file(path, "wb")
    on.exit(close(con))
    seek(con, offset, rw = "write")
    write_data(con)
}

write_u64 <- function(con, x) {
    # Encode each exactly representable integer as eight little-endian bytes.
    stopifnot(all(is.finite(x) & x >= 0 & x < 2^53 & x == floor(x)))
    bytes <- outer(256^(0:7), x, function(base, val) floor(val / base) %% 256)
    writeBin(as.raw(bytes), con)
}

check_graph <- function(root, n, k) {
    offsets <- file.path(root, "offsets.u64")
    indices <- file.path(root, "indices.u64")
    values <- file.path(root, "values.f32")
    paths <- c(offsets, indices, values)
    edge <- (n - 1) * k
    ids <- sort(c(2^31 + 1, 2^32 + 1, n - seq_len(k - 2L)))
    weights <- seq_len(k) / 64
    write_at(offsets, (n - 1) * 8, function(con) write_u64(con, c(edge, n * k)))
    write_at(indices, edge * 8, function(con) write_u64(con, ids))
    write_at(values, edge * 4, function(con) {
        writeBin(weights, con, size = 4L, endian = "little")
    })
    stopifnot(all(file.size(paths) == c((n + 1) * 8, n * k * 8, n * k * 4)))
    read_knn <- function(row) fastEmbedR:::massive_read_knn_rows_cpp(
        indices, values, n, k, n, row, 1L, 4096)
    fit <- read_knn(n)
    stopifnot(identical(fit$indices, matrix(ids, 1L)),
              identical(fit$distances, matrix(weights, 1L)))
    reject(read_knn(n + 1), "range|dimension")
    read_csr <- function(mode, limit) fastEmbedR:::massive_read_csr_graph_edges_cpp(
        offsets, indices, values, n, mode, n, 1L, limit)
    for (mode in c("stream", "mmap")) {
        stopifnot(identical(read_csr(mode, 4096),
                            list(from = rep(n, k), to = ids, weight = weights)))
    }
    reject(read_csr("stream", 24 * k - 1), "byte limit")
    cat(sprintf("PASS KNN and CSR last row, %.0f logical edges, %.0f KiB allocated\n",
                n * k, disk_kib(paths)))
}

check_queries <- function(root, n, d, k) {
    # Only the query IDs are wide. The exact search uses 64 reference rows.
    ids <- c(1, 2^31 + 1, 2^32 + 1, n - 1, n)
    ref <- outer(1:64, seq_len(d), function(i, j) i * j / 8)
    query <- ref[c(4L, 53L, 9L, 24L, 61L), ] + 1 / 128
    input <- file.path(root, sprintf("queries-%d.f32", d))
    reference <- file.path(root, sprintf("reference-%d.f32", d))
    writeBin(as.double(t(ref)), reference, size = 4L, endian = "little")
    write_at(input, 0, function(con) {
        for (i in seq_along(ids)) {
            seek(con, (ids[i] - 1) * d * 4, rw = "write")
            writeBin(query[i, ], con, size = 4L, endian = "little")
        }
    })
    stopifnot(file.size(input) == n * d * 4)
    for (mode in c("stream", "mmap")) {
        x <- fastEmbedR::massive_matrix(input, n, d, access = mode)
        for (i in seq_along(ids)) {
            stopifnot(identical(fastEmbedR::massive_read_rows(x, ids[i], 1L),
                                query[i, , drop = FALSE]))
        }
        reject(fastEmbedR::massive_read_rows(x, n + 1, 1L), "range|bound|rows")
    }
    x <- fastEmbedR::massive_matrix(input, n, d, access = "stream")
    y <- fastEmbedR::massive_matrix(reference, nrow(ref), d, access = "stream")
    search <- function(rows) fastEmbedR:::faissr_matrix_knn_batch_cpp(
        x, y, rows, k, "cpu", "stream_exact", 13L, 128 * 2^20, 2L, FALSE)
    for (rows in list(ids, tail(ids, 2L))) {
        fit <- search(rows)
        stopifnot(isTRUE(fit$exact), fit$backend_used == "faiss_cpu_stream_exact",
                  fit$residency == "file-backed", fit$peak_device_bytes == 0)
        for (j in seq_along(rows)) {
            distances <- sqrt(rowSums(sweep(ref, 2L, query[match(rows[j], ids), ])^2))
            keep <- order(distances)[seq_len(k)]
            stopifnot(identical(fit$indices[j, ], keep),
                      max(abs(fit$distances[j, ] - distances[keep])) < 1e-5)
        }
    }
    reject(search(n + 1), "row_ids")
    cat(sprintf("PASS %d columns, five scattered and two contiguous CPU queries\n", d))
}

check_plan <- function(n, d, k) {
    # Supply hypothetical capacities. The selector neither allocates nor searches an index.
    select <- fastEmbedR:::faissr_knn_select_cpp
    request <- list(backend = "cuda", metric = "euclidean", n_reference = n,
                    n_query = n, n_features = d, k = k, target_recall = 0.99,
                    self_query = TRUE, file_backed = TRUE, allow_ivf = TRUE,
                    allow_cuda_profile = TRUE, cuda_device_count = 1L,
                    cuda_free_bytes = 12 * 2^30, host_available_bytes = 24 * 2^30,
                    memory_limit_bytes = 24 * 2^30)
    plan <- select(request)
    res <- plan$resources
    stopifnot(identical(plan$method, "cagra_sharded"),
              identical(res$builder, "nn_descent"),
              res$output_bytes == 12 * n * k,
              res$device_bytes_estimate <= request$cuda_free_bytes,
              res$reference_chunk_rows == 1e7, res$n_shards == 1000)
    request$cuda_device_count <- 2L
    reject(select(request), "file-backed sharded CUDA CAGRA")
    cat(sprintf("PASS %d columns, CUDA planner only, %.0f shards of %.0f rows\n",
                d, res$n_shards, res$reference_chunk_rows))
}

check_pca <- function(root, n, d, mode) {
    # The unwritten prefix consists of zeros. Its centered cross-product
    # is known exactly from the full-data mean, so only the tail is read.
    values <- cbind(seq_len(8L) - 4, c(2, -1, 5, 0, 4, 1, -2, 3),
                    c(1, 3, 2, 4, -2, 1, 0, 5))[, seq_len(d)]
    rows <- nrow(values)
    prefix <- n - rows
    input <- file.path(root, sprintf("pca-%s-%d-input.f32", mode, d))
    output <- file.path(root, sprintf("pca-%s-%d-output.f32", mode, d))
    part <- paste0(output, ".part")
    write_at(input, prefix * d * 4, function(con) {
        writeBin(as.double(t(values)), con, size = 4L, endian = "little")
    })
    write_at(part, (prefix - 1) * d * 4, function(con) {
        writeBin(numeric(d), con, size = 4L, endian = "little")
    })
    stopifnot(file.size(input) == n * d * 4, file.size(part) == prefix * d * 4)
    x <- fastEmbedR::massive_matrix(input, n, d, access = mode)
    sums <- fastEmbedR:::massive_pca_mean_chunk_cpp(
        x, prefix + 1, rows, 1L, matrix(0, 1L, d))
    stopifnot(identical(sums, matrix(colSums(values), 1L)))
    means <- colSums(values) / n
    checkpoint <- matrix(prefix * tcrossprod(means), d * d, 1L)
    counts <- numeric()
    covariance_progress <- function(done, sums) {
        stopifnot(is.double(done), identical(dim(sums), c(d * d, 1L)))
        counts <<- c(counts, done)
    }
    fit <- fastEmbedR:::massive_pca_covariance_cpp(
        x, rows, 1L, TRUE, means, prefix, checkpoint, covariance_progress, 1L)
    expected <- (crossprod(values) - n * tcrossprod(means)) / (n - 1)
    error <- max(abs(fit$covariance - expected))
    stopifnot(identical(counts, n), identical(fit$center, means),
              error <= 16 * .Machine$double.eps * max(abs(expected)))

    # A signed column permutation makes the projected scores exactly representable.
    loadings <- diag(d)[, c(seq_len(d)[-1L], 1L), drop = FALSE]
    loadings[, 1L] <- -loadings[, 1L]
    counts <- numeric()
    project_progress <- function(done) counts <<- c(counts, done)
    fastEmbedR:::massive_pca_project_cpp(
        x, output, loadings, numeric(d), rep(1, d), rows, 1L, prefix,
        project_progress, TRUE)
    stopifnot(identical(counts, n), !file.exists(part), file.size(output) == n * d * 4)
    projected <- fastEmbedR::massive_matrix(output, n, d, access = mode)
    stopifnot(identical(fastEmbedR::massive_read_rows(projected, prefix, rows + 1L),
                        rbind(rep(0, d), values %*% loadings)))
    cat(sprintf("PASS PCA %s, %d columns, covariance error %.3g, exact projected tail\n",
                mode, d, error))
}

main <- function() {
    stopifnot(.Platform$OS.type == "unix", .Machine$sizeof.pointer == 8L,
              nzchar(Sys.which("du")), identical(Sys.getenv("CUDA_VISIBLE_DEVICES"), ""))
    versions <- c(faissR = "0.1.3", fastEmbedR = "0.2.0")
    for (pkg in names(versions)) {
        stopifnot(requireNamespace(pkg, quietly = TRUE))
        version <- as.character(utils::packageVersion(pkg))
        if (version != versions[[pkg]]) stop("Unexpected ", pkg, " version ", version)
        cat(pkg, version, "\n")
    }
    root <- tempfile("s8-sparse-")
    stopifnot(dir.create(root, mode = "0700"))
    on.exit(unlink(root, recursive = TRUE))
    probe <- file.path(root, "probe")
    write_at(probe, 8 * 2^20, function(con) writeBin(as.raw(1L), con))
    if (disk_kib(probe) > 256) stop("TMPDIR must support sparse files")
    n <- 1e10
    k <- 30L
    cat(sprintf("Checking %.0f logical rows at rank %d\n", n, k))
    check_graph(root, n, k)
    for (d in 2:3) {
        check_queries(root, n, d, k)
        check_plan(n, d, k)
        for (mode in c("stream", "mmap")) check_pca(root, n, d, mode)
    }
    allocated <- disk_kib(list.files(root, full.names = TRUE))
    stopifnot(allocated <= 4096)
    cat(sprintf("PASS sparse file checks, %.0f KiB allocated before cleanup\n", allocated))
}

main()
