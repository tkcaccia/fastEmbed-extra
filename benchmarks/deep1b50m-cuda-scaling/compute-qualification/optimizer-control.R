# Single-card control. Run with a seed-42 float32 UMAP_START from score_scale.py.
source("protocol.R", local = TRUE)
stopifnot(g == 1L, n == 1000000L)
one <- graph_run(NULL, "auto", "knn-1")
write4 <- function(name, x) {
    path <- file.path(out, name)
    stopifnot(!file.exists(path))
    writeBin(as.vector(t(x)), path, size = 4L, endian = "little")
}
init <- matrix(readBin(Sys.getenv("UMAP_START"), "numeric", 2L*n,
    size = 4L, endian = "little"), ncol = 2L, byrow = TRUE)
stopifnot(nrow(init) == n, all(is.finite(init)))
write4("input.ids", one$ids - 1L)
write4("input.dist", as_dbl(one$distances))
csr <- fastEmbedR::prepare_umap_knn(one$ids, one$distances,
    backend = "cuda", n.cores = 2L)$graph
w <- as_dbl(csr$weights)
first <- which(csr$neighbors + 1L == rep(one$ids[,1L],diff(csr$offsets)))
stopifnot(length(first) == n, all(w[first] == 1))
emit("unit", edges = length(w), closest = length(first),
    subunit_closest = sum(w[first] != 1))
fit <- function(sync, label, seed) {
    r <- timed(label, if (sync) {
        fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(
            as.integer(csr$offsets), csr$neighbors, csr$weights,
            init, 200L, 5L, 1, 0.1, 1, seed, 0L, device_limit = Inf)$Y
    } else {
        fastEmbedR:::umap_cuda_optimize_csr_cpp(csr$offsets, csr$neighbors,
            csr$weights, csr$epochs_per_sample, init, 200L, 5L, 1, 0.1, 1,
            seed, 0L)
    })
    y <- as_dbl(r$value)
    stopifnot(identical(dim(y), c(n,2L)), all(is.finite(y)), all(apply(y,2,sd)>0))
    write4(paste0(label, ".f32"), y)
    emit(label, seconds = r$seconds, seed = seed, fixed_start = 42L, epochs = 200L,
        coordinated = sync, min_dist = 0.1, hardware = "single CUDA device")
}
for (seed in c(42L,43L,44L)) {
    for (sync in if (seed %% 2 == 0) c(TRUE,FALSE) else c(FALSE,TRUE)) {
        fit(sync, paste0(if (sync) "sync-" else "immediate-", seed), seed)
    }
}
emit("complete", success = TRUE)
