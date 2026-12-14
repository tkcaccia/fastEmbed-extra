args <- commandArgs(TRUE)
input <- args[[1L]]
out <- args[[2L]]
variant <- args[[3L]]
ncores <- 4L
set.seed(42)
suppressPackageStartupMessages(library(float))
manifest <- read.csv(file.path(input, "manifest.csv"))
stopifnot(nrow(manifest) == 1L, manifest$dataset == "COIL20")
host <- fastEmbedR::massive_matrix(file.path(input, "data_float32.bin"),
    manifest$n, manifest$p, format = "f32")
x <- fastEmbedR:::massive_read_rows_cpp(host, 1L, as.integer(manifest$n),
    4 * as.double(manifest$n) * manifest$p, float32 = TRUE)
stopifnot(inherits(x, "float32"), identical(dim(x), c(1440L, 16384L)))
writeLines(capture.output(sessionInfo()), file.path(out, "session.txt"))
paths <- vapply(c("faissR", "fastEmbedR"), find.package, character(1L))
expected <- if (variant == "latest") "/opt/fer-ada-latest/library" else "/opt/cagra-library"
stopifnot(all(startsWith(paths, paste0(expected, "/"))))
writeLines(paths, file.path(out, "packages.txt"))
writeLines(capture.output(dput(Sys.getenv(c("OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LD_LIBRARY_PATH")))),
    file.path(out, "environment.txt"))
so <- file.path(paths[["faissR"]], "libs/faissR.so")
writeLines(system2("ldd", so, stdout = TRUE), file.path(out, "faissR.ldd"))

elapsed <- system.time({
    g <- faissR::nn(x, k = 30L, exclude_self = TRUE, backend = "cpu",
        method = "flat", metric = "euclidean", output = "float", n_threads = ncores)
})[["elapsed"]]
stopifnot(isTRUE(g$exact), g$backend_used == "faiss_flat_l2",
    identical(dim(g$indices), c(1440L, 30L)))
dist <- if (inherits(g$distances, "float32")) float::dbl(g$distances) else g$distances
stopifnot(all(is.finite(dist)), all(g$indices != row(g$indices)))
saveRDS(list(indices = g$indices, distances = dist), file.path(out, "graph-audit.rds"))
scalar <- function(x) if (length(x) == 1L) as.character(x) else NA_character_

full <- system.time({
    u <- fastEmbedR::umap(x, n_neighbors = 30L, n_components = 2L,
        graph_mode = "fuzzy", backend = "cpu", storage = "resident",
        n.cores = ncores, seed = 42L)
})[["elapsed"]]
y <- if (inherits(u$layout, "float32")) float::dbl(u$layout) else u$layout
stopifnot(identical(dim(y), c(1440L, 2L)), all(is.finite(y)),
    identical(u$parameters$graph_mode, "fuzzy"))
writeLines(capture.output(dput(u$timings)), file.path(out, "umap-stage-times.txt"))
write.csv(data.frame(
    variant = variant, method = g$backend_used, threads = ncores,
    nn_elapsed_s = elapsed, index_build_s = scalar(g$index_build_seconds),
    index_search_s = scalar(g$search_seconds), input_layout = scalar(g$input_layout),
    umap_elapsed_s = full,
    blas_threads_after = RhpcBLASctl::blas_get_num_procs(),
    omp_threads_after = RhpcBLASctl::omp_get_max_threads()
), file.path(out, "fit.csv"), row.names = FALSE)
