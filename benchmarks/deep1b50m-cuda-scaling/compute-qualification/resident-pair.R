# Isolate graph preparation and optimization on one or more GPUs.
# KNN input holds audited row-major, one-based uint32 IDs and float distances.
suppressPackageStartupMessages(library(fastEmbedR))
args <- commandArgs(TRUE)
stopifnot(length(args) == 6L)
src <- args[1L]
n <- as.integer(args[2L])
k <- 30L
dev <- seq_len(as.integer(args[3L])) - 1L
dest <- args[4L]
workers <- as.integer(args[5L])
arms <- strsplit(args[6L], ",", fixed = TRUE)[[1]]
stopifnot(dir.create(dest), n > k, length(dev) > 0L, workers > 0L,
    all(arms %in% c("host", "graph", "fresh")), !anyDuplicated(arms))
input <- function(suffix, type) {
    f <- file.path(src, paste0("knn.", suffix))
    stopifnot(file.size(f) == 4 * n * k)
    reader <- file(f, "rb")
    on.exit(close(reader))
    x <- matrix(0L, nrow = n, ncol = k)
    for (i in seq.int(1L, n, 131072L)) {
        j <- min(n, i + 131071L)
        b <- readBin(reader, "integer", (j-i+1L)*k, size = 4L,
            endian = "little")
        stopifnot(length(b) == (j-i+1L)*k)
        x[i:j, ] <- matrix(b, ncol = k, byrow = TRUE)
    }
    if (type == "int") return(x)
    methods::new("float32", Data = x)
}
ids <- input("indices.u32", "int")
invisible(loadNamespace("float"))
distances <- input("distances.f32", "bits")
for (i in seq_len(k)) {
    stopifnot(all(ids[, i] >= 1L), all(ids[, i] <= n),
        !any(ids[, i] == seq_len(n)))
}
options(memory_limit = list(ram = "16GB", vram = "12GB"), n.cores = workers)
seed <- as.integer(Sys.getenv("FIT_SEED", "42"))
start <- Sys.getenv("FIT_START")
stopifnot(is.finite(seed), seed > 0, file.size(start) == 8 * n)
init <- matrix(readBin(start, "numeric", n * 2, size = 4L,
    endian = "little"), n, 2, byrow = TRUE)
stopifnot(all(is.finite(init)))
controlled <- function(cfg) {
    cfg$min_dist <- 0.1
    cfg$learning_rate <- 1
    cfg$repulsion_strength <- 1
    cfg$negative_sample_rate <- 5L
    cfg
}
stamp <- function(stage, name) {
    cat(stage, name, sprintf("%.6f", as.numeric(Sys.time())), "\n")
    flush(stdout())
}
run <- function(arm) {
    gc()
    stamp("BEGIN", arm)
    t <- proc.time()[["elapsed"]]
    if (arm == "host") {
        graph <- fastEmbedR::prepare_umap_knn(ids, distances,
            backend = "cuda", n.cores = workers)
        graph$config <- controlled(graph$config)
        graph$initialization <- init
        graph$initialization_parameters <- list(init_backend = "external")
        fit <- fastEmbedR:::run_resident_umap_multigpu(graph, NULL, 2L, seed,
            "cuda", workers, 200L, "fuzzy", dev)
    } else if (arm == "graph") {
        knn <- fastEmbedR:::coerce_knn_input(ids, distances)
        cfg <- fastEmbedR:::prepare_umap_configuration(knn, "cuda", workers,
            "fuzzy")
        cfg <- fastEmbedR:::configure_prepared_umap(list(config = cfg),
            "cuda", 2L, workers, 200L)
        fit <- fastEmbedR:::fit_resident_cuda_neighbors(knn, controlled(cfg),
            seed, dev, init)
    } else {
        fit <- fastEmbedR::umap_knn(ids, distances, backend = "cuda",
            devices = dev, n.cores = workers, seed = seed)
    }
    elapsed <- proc.time()[["elapsed"]] - t
    stamp("END", arm)
    cfg <- attr(fit, "fastEmbedR_config")
    y <- if (inherits(fit, "float32")) float::dbl(fit) else as.matrix(fit)
    stopifnot(all(is.finite(y)), all(apply(y, 2L, sd) > 0),
        identical(dim(y), c(n, 2L)), cfg$n_epochs == 200L,
        identical(cfg$gpu_devices, dev),
        length(cfg$per_device_edge_visits) == length(dev))
    if (arm != "host") stopifnot(cfg$graph_build$membership_rows_solved == n,
        identical(cfg$graph_cache$graph_cache_mode, "retained_device_csr"))
    if (arm != "fresh") stopifnot(identical(cfg$init_backend, "external"),
        cfg$min_dist == 0.1, cfg$learning_rate == 1, cfg$repulsion_strength == 1,
        cfg$negative_sample_rate == 5L)
    writeBin(as.vector(t(y)), file.path(dest, paste0(arm, ".f32")),
        size = 4L, endian = "little")
    keys <- c("graph_build", "graph_nnz", "graph_cache", "graph_prep_backend",
        "initialization_elapsed_sec", "optimization_elapsed_sec",
        "synchronization_seconds", "device_phase_seconds", "optimizer",
        "per_device_edge_visits", "n_epochs", "init_backend", "min_dist",
        "repulsion_strength", "learning_rate", "negative_sample_rate")
    info <- list(method = arm, seed = seed, seconds = elapsed, rows = n, devices = dev,
        config = cfg[intersect(keys, names(cfg))])
    jsonlite::write_json(info, file.path(dest, paste0(arm, ".json")),
        auto_unbox = TRUE, digits = 15)
    print(unlist(info[c("method","seconds")]))
}
for (arm in arms) run(arm)
