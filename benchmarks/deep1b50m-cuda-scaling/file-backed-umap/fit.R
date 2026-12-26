# One fresh R process per configuration. The driver checks all receipts.
args <- commandArgs(TRUE)
stopifnot(length(args) == 4L)
prefix <- args[[1L]]
out <- args[[2L]]
n <- as.numeric(args[[3L]])
cards <- as.integer(args[[4L]])
stopifnot(n %in% c(1e7, 5e7), cards %in% 1:2, dir.create(out, mode = "0700"))
devices <- seq_len(cards) - 1L
cap <- if (n == 5e7) c(12.8, 4.625) else c(3.5, 1.125)
limit <- list(ram = floor(cap[1L] * 2^30), vram = floor(cap[2L] * 2^30))
build <- function(name) {
    pkg <- utils::packageDescription(name)
    dll <- list.files(system.file("libs", package = name),
                      pattern = "\\.so$", recursive = TRUE, full.names = TRUE)
    stopifnot(length(dll) > 0L)
    code <- file.path(system.file("R", package = name), paste0(name, c(".rdb", ".rdx")))
    checks <- tools::md5sum(c(dll, code))
    stopifnot(!anyNA(checks))
    list(version = pkg$Version, revision = pkg$RemoteSha,
         code_md5 = as.list(setNames(unname(checks), basename(names(checks)))))
}
packages <- lapply(c(faissR = "faissR", fastEmbedR = "fastEmbedR"), build)
io <- function() {
    lines <- readLines("/proc/self/io", warn = FALSE)
    setNames(as.numeric(sub(".*: ", "", lines)), sub(":.*", "", lines))
}
stamp <- function(tag) {
    cat(tag, "umap", sprintf("%.6f", as.numeric(Sys.time())), "\n")
    flush(stdout())
}
t0 <- proc.time()[[3L]]
knn <- fastEmbedR::massive_knn_graph(prefix, n, 30L, access = "stream")
import <- proc.time()[[3L]] - t0
stopifnot(isTRUE(knn$validated), knn$storage == "fixed_knn", knn$n_vertices == n,
          knn$n_edges == 30 * n, knn$metric == "euclidean", is.null(knn$neighbor_repair))
invisible(gc())
dest <- file.path(out, "xy.f32")
before <- io()
stamp("BEGIN")
t0 <- proc.time()[[3L]]
fit <- fastEmbedR::umap(knn, output = dest, storage = "file_backed", backend = "cuda",
                        devices = devices, memory_limit = limit, graph_mode = "fuzzy",
                        seed = 42L, n.cores = 8L, checkpoint = FALSE, resume = FALSE)
elapsed <- proc.time()[[3L]] - t0
stamp("END")
traffic <- io() - before
g <- fit$graph
s <- fit$initialization
stopifnot(identical(fit$path, dest), fit$nrow == n, fit$ncol == 2L, fit$backend == "cuda",
          fit$mode == "out_of_core_graph", fit$optimizer == "synchronized_cuda_nccl",
          isTRUE(g$validated), isTRUE(g$symmetrized), g$n_vertices == n, g$source_k == 30L,
          g$storage == "reciprocal", g$weight_method == "umap_fuzzy_union",
          s$backend == "cuda", s$layout$path == file.path(out, "xy.fuzzy.spectral.f32"))
spectral <- s$resources
spectral$output <- NULL
par <- fit$parameters
stopifnot(length(unique(par$gpu_identity)) == cards)
par$gpu_identity <- NULL
receipt <- list(packages = packages, rows = n, cards = cards, limit = limit,
                import_seconds = import, fit_seconds = elapsed, graph_seconds = fit$graph_seconds,
                spectral_seconds = s$seconds, native_seconds = as.list(fit$stage_seconds),
                io = as.list(traffic), edges = g$n_edges, visits = fit$updates$edge_visits,
                spectral = spectral, backend = fit$native_backend_used, parameters = par,
                optimizer = fit$resources)
jsonlite::write_json(receipt, file.path(out, "fit.json"), auto_unbox = TRUE,
                     digits = NA, pretty = TRUE, null = "null", na = "null")
