# One resident process per allocation. No graph-file round trip.
# From the directory containing the worker scripts, after inputs.py prepare.
suppressPackageStartupMessages(library(fastEmbedR))
suppressPackageStartupMessages(library(faissR))
for (file in c("resident-common.R", "load-validator.R", "knn.R",
               "embeddings.R")) source(file, local = TRUE)

stamp_fit <- function(phase, name) {
    cat(phase, name, sprintf("%.6f", as.numeric(Sys.time())), "\n")
    flush(stdout())
}

publish_receipt <- function(name, result, dest) {
    path <- file.path(dest, paste0(name, ".json"))
    stopifnot(!file.exists(path), !file.exists(paste0(path, ".part")))
    jsonlite::write_json(result, paste0(path, ".part"), auto_unbox = TRUE,
        digits = NA, na = "null", null = "null", matrix = "rowmajor")
    stopifnot(file.rename(paste0(path, ".part"), path))
}

read_resident_features <- function(work, n) {
    file <- file.path(work, "input.f32")
    size <- 4 * as.double(n) * 96
    stopifnot(isTRUE(file.size(file) == size))
    input <- fastEmbedR::massive_matrix(file, n, 96L, format = "f32")
    x <- fastEmbedR:::massive_read_rows_cpp(input, 1L, n, size, float32 = TRUE)
    stopifnot(inherits(x, "float32"), identical(dim(x), c(n, 96L)))
    x
}

export_layout <- function(y, n, path) {
    stopifnot(!file.exists(path), identical(dim(y), c(n, 2L)))
    stream <- file(path, "wb")
    on.exit(close(stream))
    low <- rep(Inf, 2L)
    high <- rep(-Inf, 2L)
    for (first in seq.int(1L, n, 262144L)) {
        rows <- seq.int(first, min(n, first + 262143L))
        piece <- y[rows, , drop = FALSE]
        if (inherits(piece, "float32")) piece <- float::dbl(piece)
        stopifnot(all(is.finite(piece)))
        low <- pmin(low, apply(piece, 2L, min))
        high <- pmax(high, apply(piece, 2L, max))
        writeBin(as.double(t(piece)), stream, size = 4L, endian = "little")
    }
    stopifnot(all(high > low))
    list(finite_rows = n, minimum = low, maximum = high)
}

measure_current <- function(name, func, dest) {
    invisible(gc())
    stamp_fit("BEGIN", name)
    start <- proc.time()[["elapsed"]]
    result <- func()
    end <- proc.time()[["elapsed"]]
    stamp_fit("END", name)
    elapsed <- end - start
    stopifnot(is.finite(result$seconds), result$seconds > 0,
        elapsed + 0.02 >= result$seconds)
    fields <- c("seconds", "stages", "config", "repair")
    receipt <- result[intersect(names(result), fields)]
    receipt$outside_clock_seconds <- max(0, elapsed - result$seconds)
    receipt$worker_seconds <- elapsed
    publish_receipt(name, receipt, dest)
    result
}

fit_current <- function(work, dest, cards, exact, validator) {
    n <- 50000000L
    workers <- 8L
    devices <- seq_len(cards) - 1L
    stopifnot(cards %in% c(1L, 2L, 4L, 8L), dir.exists(work),
        dir.create(dest), faissR::cuda_available(), faissR::cuvs_available(),
        fastEmbedR:::massive_cuda_device_count_cpp() == cards,
        fastEmbedR:::massive_nccl_available_cpp())
    validate <- load_validator(validator)
    ids <- fastEmbedR:::massive_cuda_device_uuids(devices)
    stopifnot(length(unique(ids)) == cards)
    options(n.cores = workers, memory_limit = NULL)
    publish_receipt("execution", list(devices = devices, identities = ids,
        rows = n, cpu_workers = workers, seed = 42L, storage = "resident",
        faissR = as.character(packageVersion("faissR")),
        fastEmbedR = as.character(packageVersion("fastEmbedR"))), dest)
    start <- proc.time()[["elapsed"]]
    x <- read_resident_features(work, n)
    publish_receipt("input-load", list(seconds = proc.time()[["elapsed"]] - start), dest)
    write_result <- function(name, y) {
        path <- file.path(work, paste0(name, ".f32"))
        limits <- export_layout(y, n, path)
        stopifnot(file.size(path) == n * 8)
        publish_receipt(paste0(name, "-coordinates"), limits, dest)
    }
    knn <- measure_current("knn", function()
        benchmark_knn_current(x, devices, workers), dest)
    check <- audit_knn_current(knn$graph, exact, workers = workers, validate = validate)
    publish_receipt("knn-audit", check, dest)
    export_knn_current(knn$graph, check$query_rows, file.path(work, "predicted.csv"))
    stopifnot(check$passed)
    graph <- knn$graph
    rm(knn)
    for (name in c("tsne", "umap")) {
        fit <- measure_current(name, function()
            benchmark_embedding(name, x, graph, devices, workers), dest)
        write_result(name, fit$layout)
        rm(fit)
    }
    publish_receipt("complete", list(rows = n, cards = cards,
        exported = c("tsne", "umap"), k = 30L), dest)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    stopifnot(length(args) == 5L)
    fit_current(args[1], args[2], as.integer(args[3]), args[4], args[5])
}
