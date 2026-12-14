args <- commandArgs(TRUE)
mode <- match.arg(args[1L], c("prepare", "fuzzy", "binary"))
seed <- as.integer(args[2L])
input <- args[3L]
output <- args[4L]
lib <- Sys.getenv("USPS_UMAP_LIBRARY", "/opt/cagra-library")
for (pkg in c("gpuinfo", "faissR", "fastEmbedR")) {
    stopifnot(dirname(normalizePath(find.package(pkg))) == lib)
}
suppressPackageStartupMessages(library(fastEmbedR))
suppressPackageStartupMessages(library(float))
dataset_env <- new.env(parent = emptyenv())
load(input, envir = dataset_env)
x <- dataset_env$dataset$data
labels <- as.character(dataset_env$dataset$labels)
stopifnot(inherits(x, "float32"), identical(dim(x), c(11000L, 256L)),
    identical(sort(unique(labels)), as.character(0:9)), all(table(labels) == 1100))
workers <- 2L
k <- 30L
write_audit <- function(value, file) {
    path <- file.path(output, file)
    stopifnot(!file.exists(path), !file.exists(paste0(path, ".part")))
    jsonlite::write_json(value, paste0(path, ".part"), auto_unbox = TRUE,
        digits = NA, pretty = TRUE, null = "null")
    stopifnot(file.rename(paste0(path, ".part"), path))
}
if (mode == "prepare") {
    set.seed(20261127L)
    rows <- sort(unlist(lapply(split(seq_along(labels), labels), sample, size = 200L)))
    raw <- faissR::nn(x, k = k, method = "flat", backend = "cpu",
        n_threads = workers, exclude_self = TRUE, output = "float")
    stopifnot(isTRUE(raw$exact), identical(dim(raw$indices), c(nrow(x), k)),
        identical(dim(raw$distances), c(nrow(x), k)), all(raw$indices != seq_len(nrow(x))),
        all(raw$indices >= 1L & raw$indices <= nrow(x)),
        all(apply(raw$indices, 1L, anyDuplicated) == 0L),
        inherits(raw$distances, "float32"))
    graph <- list(indices = raw$indices, distances = raw$distances, exclude_self = TRUE,
        method = raw$backend_used, knn_provider = "faissR")
    saveRDS(list(graph = graph, rows = rows), file.path(output, "neighbors.rds"),
        compress = FALSE)
    write_audit(list(status = "pass", exact = TRUE, n = nrow(x), k = k,
        engine = raw$backend_used, n_eval = length(rows), class_counts = as.list(table(labels))),
        "reference.json")
    writeLines(capture.output(sessionInfo()), file.path(output, "sessionInfo.txt"))
    quit(status = 0L)
}
prepared <- readRDS(file.path(output, "neighbors.rds"))
graph <- prepared$graph
stopifnot(identical(dim(graph$indices), c(nrow(x), k)))
invisible(gc())
start <- proc.time()[["elapsed"]]
fit <- umap(graph, graph_mode = mode, backend = "cpu", n.cores = workers,
    storage = "resident", seed = seed)
seconds <- proc.time()[["elapsed"]] - start
rss <- as.numeric(sub("[^0-9]+([0-9]+).*", "\\1",
    grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)))
layout <- fit$layout
config <- attr(layout, "fastEmbedR_config")
stopifnot(identical(dim(layout), c(nrow(x), 2L)),
    fit$parameters$graph_mode == mode, fit$parameters$backend == "cpu",
    fit$timings["knn", "elapsed"] == 0, all(is.finite(layout)),
    is.finite(seconds), seconds > 0, is.finite(rss), rss > 0)
scope <- c("graph_elapsed_sec", "initialization_elapsed_sec", "optimization_elapsed_sec",
    "graph_nnz", "n_epochs", "optimizer_backend", "init_backend", "n.cores_effective",
    "graph_prep_backend", "optimizer_schedule")
layout_double <- if (inherits(layout, "float32")) float::dbl(layout) else layout
sample <- prepared$rows
quality <- fastEmbedR:::exact_structure_metrics_cpp(float::dbl(x[sample, , drop = FALSE]),
    layout_double[sample, , drop = FALSE], k, workers)
stopifnot(all(is.finite(quality)))
case <- sprintf("%s-%d", mode, seed)
write_audit(list(status = "pass", mode = mode, seed = seed, seconds = seconds,
    peak_through_fit_kib = rss, n = nrow(x), k = k, actual_backend = fit$parameters$backend,
    knn_seconds = unname(fit$timings["knn", "elapsed"]),
    trustworthiness = unname(quality[1L, "trustworthiness"]),
    preservation = unname(quality[1L, "knn_preservation"]),
    config = config[intersect(scope, names(config))]), paste0(case, ".json"))
if (seed == 42L) {
    gg <- data.frame(row = seq_len(nrow(x)), digit = labels,
        x = layout_double[, 1L], y = layout_double[, 2L])
    out <- gzfile(file.path(output, paste0(case, "-layout.csv.gz")), "wt")
    write.csv(gg, out, row.names = FALSE)
    close(out)
}
