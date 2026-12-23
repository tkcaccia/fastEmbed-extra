# Offline timing-contract tests. No GPU calls or numerical fits.
Sys.setenv(CUDA_VISIBLE_DEVICES = "")
source("resident-common.R", local = TRUE)
source("embeddings.R", local = TRUE)
source("fixture.R", local = TRUE)
f <- test_fixture()
n <- nrow(f$x)
# The public estimators get the original graph, no starting coordinates.
for (run in list(call_tsne, call_umap)) {
    call <- as.list(body(run)[[2L]])
    stopifnot("nn" %in% names(call), identical(call$nn, quote(graph)),
        !any(c("Y_init", "init", "init_data", "initialization") %in% names(call)))
}
bad <- function(expr) stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))
response <- function(cfg) {
    times <- c(preprocess = 0, knn = .001, initialization = .002, embedding = .003)
    list(layout = f$init, parameters = c(cfg, list(nn_engine = "supplied",
        backend = "cuda")), timings = cbind(elapsed = times))
}
call_tsne <- function(x, graph, devices, workers, seed) {
    stopifnot(identical(x, f$x), identical(graph, f$graph), workers == 8L, seed == 42L)
    many <- length(devices) > 1L
    response(list(perplexity = 30, n_neighbors = 30, init = "pca_rsvd",
        init_backend = "cuda_native_rsvd", early_exaggeration_iter_actual = 250,
        n_iter_actual = 500, max_iter_actual = 750, gpu_devices = devices,
        optimizer = if (many) "cuda_resident_coordinated_nccl" else
            "opentsne_fitsne_fft_grid_native_cuda",
        probabilities = if (many) "implicit_uniform_cuda_shards" else
            "implicit_uniform_cuda", fft_ownership = "coordinator_global_fft",
        per_device_attraction_edges = tabulate((seq_len(n * 30) %% length(devices)) + 1L)))
}
call_umap <- function(x, graph, devices, workers, seed) {
    stopifnot(identical(x, f$x), identical(graph, f$graph), workers == 8L, seed == 42L)
    many <- length(devices) > 1L
    e <- rep(10, length(devices))
    response(list(optimizer = if (many) "cuda_resident_umap_coordinated_nccl"
        else "cuda_resident_umap_coordinated", gpu_devices = devices,
        per_device_edge_visits = e * 200, n_epochs = 200, knn_n_neighbors = 30,
        graph_mode = "fuzzy", graph_nnz = sum(e), initialization_reuse_hit = FALSE,
        init_backend = "cuda_wide_csr_diffusion", initialization_elapsed_sec = .001,
        optimization_elapsed_sec = .003, graph_build = list(membership_rows_solved = n,
            membership_parameters_reused = TRUE, device_edges = e,
            routing = if (many) "cuda_exchange" else "cuda_local"),
        graph_cache = list(graph_cache_mode = "retained_device_csr")))
}
for (cards in c(1, 2, 4, 8)) {
    devices <- seq_len(cards) - 1L
    for (method in c("tsne", "umap")) {
        value <- benchmark_embedding(method, f$x, f$graph, devices)
        stopifnot(is.null(value$stages$knn),
            value$stages$supplied_graph_handling == .001)
        cfg <- value$config
        check <- if (method == "tsne") verify_tsne else verify_umap
        bad(check(modifyList(cfg, list(init_backend = "user")), n, devices))
        bad(check(modifyList(cfg, list(max_iter_actual = 749,
            n_epochs = 199)), n, devices))
        if (method == "umap")
            bad(check(modifyList(cfg, list(initialization_reuse_hit = TRUE)), n, devices))
    }
}
original <- call_tsne
call_tsne <- function(...) {
    fit <- original(...)
    fit$parameters$nn_engine <- "cuda_cuvs_cagra"
    fit
}
bad(benchmark_embedding("tsne", f$x, f$graph, 0L))
cat("PASS native starts, separate KNN, full schedules, device assignments\n")
