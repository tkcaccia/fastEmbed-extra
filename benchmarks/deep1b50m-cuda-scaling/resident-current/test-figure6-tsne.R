# Test the call and timing contract without a GPU or a large data file.
Sys.setenv(CUDA_VISIBLE_DEVICES = "")
source("figure6-tsne.R", local = TRUE)
source("fixture.R", local = TRUE)
f <- test_fixture()
x <- float::float32(f$x@Data[1:128, , drop = FALSE])
args <- as.list(body(run_scaling_tsne)[[2L]])
stopifnot(identical(args$nn, quote(graph)), identical(args$devices, quote(devices)),
    identical(args$perplexity, 30), identical(args$keep_knn, FALSE),
    identical(args$backend, "cuda"), is.null(args$Y_init), is.null(args$init_data))
run_scaling_tsne <- function(x, graph, devices, workers, seed) {
    n <- nrow(x)
    g <- length(devices)
    stopifnot(identical(graph, f$graph), workers == 8L, seed == 42L)
    cfg <- list(nn_engine = "supplied", backend = "cuda", prepared_knn = TRUE,
        keep_knn = FALSE, gpu_devices = devices, n_neighbors = 30L,
        perplexity = 30, init = "pca_rsvd", init_backend = "cuda_native_rsvd",
        early_exaggeration_iter_actual = 250, n_iter_actual = 500,
        max_iter_actual = 750, optimizer = "opentsne_fitsne_fft_grid_native_cuda",
        probabilities = "implicit_uniform_cuda")
    if (g > 1L) {
        cfg$optimizer <- "cuda_resident_coordinated_nccl"
        cfg$probabilities <- "implicit_uniform_cuda_shards"
        cfg$fft_ownership <- "coordinator_global_fft"
        cfg$per_device_attraction_edges <- rep(30 * n / g, g)
        cfg$pca_distribution <- "cuda_row_sharded_rsvd"
        cfg$pca_device_rows <- rep(n / g, g)
        cfg$initial_layout_upload <- "root_broadcast"
        cfg$pca_stage_seconds <- list(input = 0, preprocess = 1,
            workspace = 1, solve = 1)
    }
    list(layout = f$init[seq_len(n), ], parameters = cfg,
        timings = cbind(elapsed = c(knn = 1, initialization = 3, embedding = 2)))
}
bad <- function(expr) stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))
pins <- tsne_sources()
stopifnot(identical(pins$package, c("faissR", "fastEmbedR")),
    identical(substr(pins$exact_public_commit, 1L, 7L),
        c("2eb68be", "1970e1b")))
packages <- setNames(lapply(pins$exact_public_commit, function(rev)
    list(revision = rev, native_sha256 = strrep("a", 64L))), pins$package)
stopifnot(identical(check_tsne_builds(rev(packages)), rev(packages)))
other <- read.csv("../file-backed-knn/replay-pins.csv",
    colClasses = "character")
for (name in pins$package) {
    wrong <- packages
    wrong[[name]]$revision <- other$revision[other$package == name]
    bad(check_tsne_builds(wrong))
}
bad(check_tsne_builds(packages["faissR"]))
packages$faissR$native_sha256 <- "invalid"
bad(check_tsne_builds(packages))
cat("PASS resident t-SNE source lock and rejection of file-backed builds\n")
for (width in c(1L, 2L, 4L, 8L)) {
    devices <- seq_len(width) - 1L
    fit <- timed_scaling_tsne(x, f$graph, devices)
    stopifnot(fit$stages$supplied_graph_handling == 1,
        fit$stages$initialization == 3, is.null(fit$stages$knn))
    cfg <- fit$config
    bad(check_scaling_pca(modifyList(cfg, list(keep_knn = TRUE)), 128, devices))
    bad(check_scaling_pca(modifyList(cfg, list(pca_device_rows = 0)), 128, devices))
    if (width > 1L) {
        cfg$initial_layout_upload <- NULL
        bad(check_scaling_pca(cfg, 128, devices))
    }
}
cat("PASS saved graph, native PCA and device assignment checks on mocked fits\n")
