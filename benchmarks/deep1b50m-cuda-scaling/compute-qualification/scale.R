# A single resident allocation. Every embedding reuses one audited KNN.
source("protocol.R", local = TRUE)
stopifnot(g %in% c(1L, 2L, 4L), n %in% c(131075L, 1000000L))
full <- n == 1000000L
cards <- c(1L, 2L, 4L)[c(1L, 2L, 4L) <= g]
failures <- character()
attempt <- function(label, expr) {
    tryCatch(force(expr), error = function(e) {
        failures <<- c(failures, label)
        emit(paste0("failed-", label), error = conditionMessage(e))
        NULL
    })
}
one <- graph_run(NULL, "auto", "knn-1")
if (full) saveRDS(one, "common-knn.rds", compress = FALSE)
for (m in cards[cards > 1L]) {
    dev <- seq_len(m) - 1L
    key <- paste0("knn-sharded-", m)
    invisible(attempt(key, graph_run(dev, "sharded", key)))
    if (m == 4L) {
        invisible(attempt("knn-hybrid-4", graph_run(dev, "hybrid", "knn-hybrid-4")))
    }
}
if (full) {
    raw <- list(indices = one$ids, distances = one$distances,
        metric = "euclidean", exclude_self = TRUE)
    repair <- function(slots) {
        res <- timed(paste0("repair-", slots),
            fastEmbedR::repair_embedding_neighbors(xf, raw, slots = slots, n.cores = g))
        emit(paste0("repair-", slots), seconds = res$seconds,
            changed_rows = res$value$neighbor_repair$changed_rows)
        list(ids = res$value$indices, distances = res$value$distances)
    }
    u <- repair(1L)
    tgraph <- repair(2L)
} else u <- tgraph <- one
set.seed(42)
ys <- matrix(rnorm(n * 2L), n) * if (full) 1e-4 else 0.25
yu <- matrix(runif(n * 2L, -10, 10), n)
if (full && nzchar(Sys.getenv("UMAP_START"))) {
    z <- readBin(Sys.getenv("UMAP_START"), "numeric", size = 4L,
        n = 2L * n, endian = "little")
    stopifnot(length(z) == 2L * n, all(is.finite(z)))
    yu <- matrix(z, ncol = 2L, byrow = TRUE)
    rm(z)
}
matched_controls <- function(cfg) {
    cfg$min_dist <- 0.1
    cfg$learning_rate <- 1
    cfg$negative_sample_rate <- 5L
    cfg$repulsion_strength <- 1
    cfg
}
u_fit <- function(method, dev, steps) {
    if (method == "host") {
        z <- fastEmbedR::prepare_umap_knn(u$ids, u$distances,
            backend = "cuda", n.cores = g)
        z$config <- matched_controls(z$config)
        z$initialization <- yu
        z$initialization_parameters <- list(init_backend = "external")
        return(fastEmbedR:::run_resident_umap_multigpu(z, NULL, 2L, 42L,
            "cuda", g, steps, "fuzzy", dev))
    }
    neighbors <- fastEmbedR:::coerce_knn_input(u$ids, u$distances)
    dev <- fastEmbedR:::massive_validate_devices(dev, "cuda", n)
    cfg <- fastEmbedR:::prepare_umap_configuration(neighbors, "cuda", g, "fuzzy")
    cfg <- fastEmbedR:::configure_prepared_umap(list(config = cfg), "cuda",
        2L, g, steps)
    fastEmbedR:::fit_resident_cuda_neighbors(neighbors, matched_controls(cfg),
        42L, dev, if (method == "graph") yu else NULL)
}
t_fit <- function(dev, steps) {
    if (steps == 750L)
        return(fastEmbedR::tsne_knn(tgraph$ids, tgraph$distances,
            Y_init = ys, n_neighbors = k, perplexity = k, backend = "cuda",
            devices = dev, early_exaggeration_iter = 250L, n_iter = 500L,
            seed = 42L))
    fastEmbedR::tsne_knn(tgraph$ids, tgraph$distances,
        Y_init = ys, n_neighbors = k, perplexity = k, backend = "cuda",
        devices = dev, early_exaggeration_iter = 0L, n_iter = steps,
        learning_rate = 40, final_momentum = 0.8, auto_config = FALSE, seed = 42L)
}
evaluate <- function(method, dev, label, steps, grid = NULL) {
    ts <- method == "tsne"
    m <- length(dev)
    if (ts) {
        Sys.setenv(FASTEMBEDR_TSNE_FFT_GRID = grid)
        on.exit(Sys.unsetenv("FASTEMBEDR_TSNE_FFT_GRID"))
        fit <- timed(label, t_fit(dev, steps))
    } else fit <- timed(label, u_fit(method, dev, steps))
    cfg <- attr(fit$value, "fastEmbedR_config")
    layout <- as_dbl(fit$value)
    stopifnot(identical(dim(layout), c(n, 2L)), all(is.finite(layout)),
        all(apply(layout, 2L, sd) > 0))
    if (ts) {
        if (m == 1L) {
            stopifnot(identical(cfg$probabilities, "implicit_uniform_cuda"))
        } else {
            stopifnot(identical(cfg$probabilities, "implicit_uniform_cuda_shards"),
                identical(cfg$graph_cache$graph_cache_mode, "resident_uniform_ids"),
                isTRUE(cfg$graph_cache$graph_cache_bytes == 4 * as.double(n) * k),
                identical(cfg$optimizer, "cuda_resident_coordinated_nccl"),
                length(cfg$per_device_attraction_edges) == m,
                sum(cfg$per_device_attraction_edges) == n * as.double(k),
                all(cfg$per_device_attraction_edges > 0),
                identical(cfg$affinity_upload_mode, "concurrent_cuda_shards"),
                length(cfg$per_device_repulsion_rows) == m,
                sum(cfg$per_device_repulsion_rows) == n)
            stopifnot(identical(cfg$fft_ownership, "coordinator_global_fft"),
                all(cfg$per_device_repulsion_rows == c(n, rep(0, m - 1L))))
        }
        stopifnot(isTRUE(cfg$max_iter_actual == steps))
    } else {
        engine <- if (m > 1L) "cuda_resident_umap_coordinated_nccl" else
            "cuda_resident_umap_coordinated"
        stopifnot(identical(cfg$optimizer, engine), isTRUE(cfg$n_epochs == steps),
            isTRUE(cfg$min_dist == 0.1), isTRUE(cfg$learning_rate == 1),
            isTRUE(cfg$negative_sample_rate == 5L), isTRUE(cfg$repulsion_strength == 1),
            length(cfg$per_device_edge_visits) == m,
            all(cfg$per_device_edge_visits > 0))
        if (method != "host") stopifnot(
            identical(cfg$graph_cache$graph_cache_mode, "retained_device_csr"),
            cfg$graph_build$membership_rows_solved == n,
            isTRUE(cfg$graph_build$membership_parameters_reused))
        if (method != "fresh") stopifnot(identical(cfg$init_backend, "external"))
    }
    if (full && steps >= 200L)
        writeBin(as.vector(t(layout)), paste0(label, ".f32"), size = 4L, endian = "little")
    emit(label, seconds = fit$seconds, optimizer = cfg$optimizer, n = n,
        steps = steps, devices = dev, init = cfg$init_backend, graph_nnz = cfg$graph_nnz,
        graph = cfg$graph_prep_backend, graph_work = cfg$graph_build,
        edge_visits = cfg$per_device_edge_visits, cache = cfg$graph_cache,
        min_dist = cfg$min_dist, learning_rate = cfg$learning_rate,
        negative_rate = cfg$negative_sample_rate, repulsion = cfg$repulsion_strength,
        per_device_phases = cfg$device_phase_seconds,
        init_s = cfg$initialization_elapsed_sec, opt_s = cfg$optimization_elapsed_sec,
        sync_s = cfg$synchronization_seconds,
        attraction_edges = cfg$per_device_attraction_edges,
        affinity_upload = cfg$affinity_upload_mode, probabilities = cfg$probabilities,
        fft_ownership = cfg$fft_ownership, grid = cfg$fft_grid_size,
        repulsion_rows = cfg$per_device_repulsion_rows,
        stages = cfg$cuda_stage_seconds, max_abs = max(abs(layout)))
    layout
}
compare <- function(method, steps, grid = NULL) {
    stem <- paste(c(method, steps, grid), collapse = "-")
    control <- NULL
    for (m in cards) {
        label <- paste(stem, m, sep = "-")
        z <- attempt(label, evaluate(method, seq_len(m) - 1L, label, steps, grid))
        if (is.null(z)) next
        if (m == 1L) control <- z
        if (m > 1L && !is.null(control)) {
            init <- switch(method, tsne = ys, fresh = 0, yu)
            err <- relative(z - init, control - init)
            emit(paste0(label, "-audit"), relative_error = err, short_test = steps < 10L)
            if (steps < 10L && err >= 0.002) failures <<- c(failures, label)
        }
    }
    invisible(control)
}
if (!full) {
    compare("tsne", 3L, 64L)
    a <- compare("host", 5L)
    b <- compare("graph", 5L)
    if (!is.null(a) && !is.null(b))
        emit("common-start", relative_error = relative(b - yu, a - yu))
    compare("fresh", 5L)
} else {
    compare("tsne", 3L, 256L)
    compare("graph", 200L)
    compare("host", 200L)
    compare("fresh", 200L)
    compare("tsne", 750L, 256L)
    compare("tsne", 750L, 1024L)
}
emit("complete", rows = n, failed = failures, success = !length(failures),
    full = full, scope = "current candidate, excluding KNN and separate graph repair")
if (length(failures)) stop(paste(failures, collapse = ", "))
