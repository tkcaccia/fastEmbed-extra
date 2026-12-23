# Quality diagnostic only. Reuse one rank-30 graph and the same FP32 start.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L)
mode <- args[1]
n <- as.integer(args[3])
root <- args[4]
host <- mode == "host"
stopifnot(mode %in% c("host", "native", "replay"), n >= 2000L, n <= 1000000L,
          !host || n <= 4096L)
suppressPackageStartupMessages(library(fastEmbedR))
invisible(loadNamespace("faissR"))
options(n.cores = 2L, warn = 1)
bin <- function(name) file.path(root, "scratch", name)
receipt <- function(name) file.path(root, "receipts", paste0(name, ".json"))
emit <- function(name, x) {
    stopifnot(!file.exists(receipt(name)))
    jsonlite::write_json(x, receipt(name), auto_unbox = TRUE, digits = 15,
                         pretty = TRUE, null = "null")
}
read4 <- function(name, type, count) {
    stopifnot(file.size(bin(name)) == count * 4)
    readBin(bin(name), type, n = count, size = 4L, endian = "little")
}
write4 <- function(name, x) {
    stopifnot(!file.exists(bin(name)))
    writeBin(as.vector(x), bin(name), size = 4L, endian = "little")
}
dbl <- function(x) if (inherits(x, "float32")) float::dbl(x) else x
clock <- function() unname(proc.time()["elapsed"])
read_input <- function() {
    con <- file(args[2], "rb")
    on.exit(close(con))
    h <- readBin(con, "integer", 2L, size = 4L, endian = "little")
    stopifnot(h[1] >= n, h[2] == 96L)
    x <- readBin(con, "numeric", n * 96L, size = 4L, endian = "little")
    stopifnot(length(x) == n * 96L, all(is.finite(x)))
    matrix(x, nrow = n, byrow = TRUE)
}
init <- matrix(read4("init.f32", "numeric", 2L * n), nrow = n, byrow = TRUE)
stopifnot(all(is.finite(init)))
if (!host) stopifnot(fastEmbedR:::embedding_cuda_available_cpp(),
                      fastEmbedR:::massive_cuda_device_count_cpp() == 1L,
                      fastEmbedR:::massive_nccl_available_cpp())

fit <- function(graph, label) {
    stopifnot(length(graph$offsets) == n + 1L, graph$offsets[1] == 0L,
              all(diff(graph$offsets) >= 0), tail(graph$offsets, 1L) == length(graph$neighbors),
              all(graph$neighbors >= 0 & graph$neighbors < n))
    started <- clock()
    ans <- fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
        as.integer(graph$offsets), graph$neighbors, graph$weights, init,
        200L, 5L, 1, 0.1, 1, 42L, 0L, device_limit = Inf)
    elapsed <- clock() - started
    y <- dbl(ans$Y)
    stopifnot(identical(ans$optimizer, "cuda_resident_umap_coordinated"),
              all(ans$per_device_edge_visits > 0), identical(dim(y), c(n, 2L)),
              all(is.finite(y)), all(apply(y, 2, sd) > 0))
    write4(paste0(label, ".f32"), t(y))
    list(optimizer = ans$optimizer, seconds = elapsed, phases = ans$device_phase_seconds,
         visits = ans$per_device_edge_visits, delta_scale = ans$delta_scale,
         graph_cache = ans$graph_cache_mode)
}

if (mode == "replay") {
    arms <- jsonlite::read_json(receipt("cuml"), simplifyVector = FALSE)$arms
    replays <- list()
    for (arm in names(arms)) {
        if (!isTRUE(arms[[arm]]$graph_exported)) {
            replays[[arm]] <- list(status = "no exposed graph")
            next
        }
        tag <- paste0(arm, "-cuml")
        offsets <- read4(paste0(tag, ".ptr"), "integer", n + 1L)
        count <- tail(offsets, 1L)
        stopifnot(count > 0, count <= 60L * n)
        g <- list(offsets = offsets,
                  neighbors = read4(paste0(tag, ".id"), "integer", count),
                  weights = float::fl(read4(paste0(tag, ".wt"), "numeric", count)))
        replays[[arm]] <- fit(g, paste0(arm, "-replay"))
    }
    emit("replay", replays)
    quit("no", status = 0L)
}

x <- read_input()
xf <- float::fl(x)
started <- clock()
if (host) {
    d <- as.matrix(stats::dist(x))
    diag(d) <- Inf
    ids <- apply(d, 1L, function(row) head(order(row), 30L))
    ids <- t(ids)
    distances <- float::fl(matrix(d[cbind(seq_len(n), as.vector(ids))], nrow = n))
    graph_method <- "CPU exact fixture only"
} else if (nzchar(Sys.getenv("COMMON_KNN"))) {
    result <- readRDS(Sys.getenv("COMMON_KNN"))
    ids <- result$ids
    distances <- result$distances
    stopifnot(identical(dim(ids), c(n, 30L)), identical(dim(distances), dim(ids)))
    graph_method <- "reused audited one-GPU CAGRA, NN-descent"
} else {
    params <- list(builder = "nn_descent", graph_degree = 32L, intermediate_degree = 64L,
                   batch_rows = 4096L, memory_limit_bytes = 8 * 1024^3)
    result <- fastEmbedR:::run_faissr_cuda_cagra(xf, 30L, "cagra_width4", "euclidean",
                                                "float32", 0.99, NULL, params, 2L)
    ids <- result$indices
    distances <- result$distances
    graph_method <- result$backend_used
}
knn_seconds <- clock() - started
raw <- list(indices = ids, distances = distances, metric = "euclidean", exclude_self = TRUE)
patched <- fastEmbedR::repair_embedding_neighbors(xf, raw, slots = 1L, n.cores = 2L)
affected <- rowSums(raw$indices != patched$indices | dbl(raw$distances) != dbl(patched$distances)) > 0L
stopifnot(sum(affected) == patched$neighbor_repair$changed_rows,
          all(raw$indices[, 1:29] == patched$indices[, 1:29]))
sources <- list(raw = raw)
if (any(affected)) sources$repaired <- patched
arms <- list()
for (arm in names(sources)) {
    graph <- sources[[arm]]
    write4(paste0(arm, ".ids"), t(graph$indices - 1L))
    write4(paste0(arm, ".dist"), t(dbl(graph$distances)))
    start <- clock()
    prepared <- fastEmbedR::prepare_umap_knn(graph$indices, graph$distances,
        backend = if (host) "cpu" else "cuda", graph_mode = "fuzzy", n.cores = 2L)
    seconds <- clock() - start
    csr <- prepared$graph
    tag <- paste0(arm, "-native")
    write4(paste0(tag, ".ptr"), as.integer(csr$offsets))
    write4(paste0(tag, ".id"), csr$neighbors)
    write4(paste0(tag, ".wt"), dbl(csr$weights))
    arms[[arm]] <- list(graph_s = seconds, nnz = csr$nnz,
                        fit = if (host) NULL else fit(csr, tag))
}
emit("native", list(rows = n, host_test_only = host,
    versions = list(fastEmbedR = as.character(packageVersion("fastEmbedR")),
                    faissR = as.character(packageVersion("faissR"))),
    graph_method = graph_method, knn_seconds = knn_seconds, repair = patched$neighbor_repair,
    matched_controls = list(k = 30L, epochs = 200L, min_dist = 0.1, learning_rate = 1,
        repulsion = 1, negative_rate = 5, seed = 42L, start = "supplied float32"),
    arms = arms))
