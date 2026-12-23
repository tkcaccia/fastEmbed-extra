source("protocol.R", local = TRUE)
one <- graph_run(NULL, "auto")
devices <- seq_len(g) - 1L
if (g > 1L) {
    shards <- graph_run(devices, "sharded")$recall
    replicas <- graph_run(devices, "replicated")$recall
    emit("knn-audit", recall_change = as.list(replicas - one$recall),
        target = .99, replicated_above_target = all(replicas > .99))
}
set.seed(42)
y <- scale(matrix(rnorm(n * 2L), n), scale = FALSE) / 4
pca_case <- function(dev) {
    label <- paste0("pca-",length(dev))
    res <- timed(label, fastEmbedR::pca(xf, ncomp = 2L, backend = "cuda",
        devices = dev, center = TRUE, scale = FALSE, seed = 42L))
    fit <- res$value
    stopifnot(identical(fit$covariance_reduction, "cuda_fp64_per_device"),
        fit$mean_workers == length(dev), all(is.finite(fit$scores)))
    for (rows in fit$device_rows)
        stopifnot(length(rows) == length(dev), sum(rows) == n, min(rows) > 0)
    err <- relative(fit$scores, scale(x, center=TRUE, scale=FALSE) %*% fit$loadings)
    emit(label, seconds = res$seconds, timing = as.list(fit$timing),
        backend = fit$engine, rows = fit$device_rows, projection_error = err)
    stopifnot(err < 1e-4)
    tcrossprod(fit$loadings)
}
embedding <- function(dev, method) {
    prev <- options(fastEmbedR.cuda_wide_csr_build = method == "fresh",
        fastEmbedR.cuda_wide_csr_reuse = TRUE)
    on.exit(options(prev))
    if (method == "tsne") return(fastEmbedR::tsne_knn(one$ids, one$distances,
        Y_init = y, n_neighbors = k, perplexity = k, backend = "cuda",
        devices = dev, early_exaggeration_iter = 0L, n_iter = 2L,
        learning_rate = 40, final_momentum = 0, auto_config = FALSE, seed = 42L))
    if (method == "fresh")
        return(fastEmbedR:::fast_knn_umap_core(one$ids, one$distances,
            backend = "cuda", devices = dev, n_threads = max(2L,g),
            n_epochs = 5L, seed = 42L))
    z <- fastEmbedR::prepare_umap_knn(one$ids, one$distances,
        backend = "cuda", n.cores = max(2L,g))
    z$initialization <- y
    z$initialization_parameters <- list(init_backend = "external")
    fastEmbedR:::run_resident_umap_multigpu(z, NULL, 2L, 42L, "cuda",
        max(2L,g), 5L, "fuzzy", dev)
}
fit_case <- function(dev, method) {
    label <- paste(method, length(dev), sep="-")
    res <- timed(label, embedding(dev, method))
    cfg <- attr(res$value, "fastEmbedR_config")
    layout <- as_dbl(res$value)
    stopifnot(identical(dim(layout), c(n, 2L)), all(is.finite(layout)))
    if (method == "tsne") {
        if (length(dev) > 1L) stopifnot(
            identical(cfg$optimizer, "cuda_resident_coordinated_nccl"),
            length(cfg$per_device_attraction_edges) == length(dev),
            sum(cfg$per_device_attraction_edges) == n * as.double(k),
            all(cfg$per_device_attraction_edges > 0),
            identical(cfg$affinity_upload_mode, "concurrent_cuda_shards"),
            length(cfg$cuda_stage_seconds$per_device_attraction) == length(dev),
            all(cfg$cuda_stage_seconds$per_device_attraction > 0))
    } else {
        engine <- if (length(dev) > 1L) "cuda_resident_umap_coordinated_nccl" else
            "cuda_resident_umap_coordinated"
        stopifnot(identical(cfg$optimizer, engine),
            length(cfg$per_device_edge_visits) == length(dev),
            all(cfg$per_device_edge_visits > 0),
            identical(dim(cfg$device_phase_seconds), c(4L, length(dev))))
        if (method == "fresh") stopifnot(
            identical(cfg$graph_cache$graph_cache_mode, "retained_device_csr"),
            cfg$graph_build$membership_rows_solved == n,
            isTRUE(cfg$graph_build$membership_parameters_reused))
    }
    emit(label, seconds = res$seconds, optimizer = cfg$optimizer,
        init = cfg$init_backend, graph_nnz = cfg$graph_nnz,
        graph = cfg$graph_prep_backend, graph_work = cfg$graph_build,
        edge_visits = cfg$per_device_edge_visits,
        per_device_phases = cfg$device_phase_seconds,
        attraction_edges = cfg$per_device_attraction_edges,
        stages = cfg$cuda_stage_seconds, max_abs = max(abs(layout)),
        neighbor_retention = as.list(agreement(nearest(layout,q,k),ref)))
    layout
}
a <- pca_case(0L)
if (g > 1L) {
    b <- pca_case(devices)
    err <- relative(b,a)
    emit("pca-audit", projection_subspace_error = err)
    stopifnot(err < 1e-4)
}
for (method in c("tsne", "external", "fresh")) {
    a <- fit_case(0L, method)
    if (g > 1L) {
        b <- fit_case(devices, method)
        err <- if (method == "fresh") relative(b, a) else relative(b-y, a-y)
        emit(paste0(method, "-audit"), relative_error = err)
        stopifnot(err < 1e-3)
    }
}
emit("complete", scope = "short CUDA execution and agreement only",
    tSNE_iterations = 2L, UMAP_epochs = 5L)
