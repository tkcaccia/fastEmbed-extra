# Production faissR coarse solver on a disjoint random training panel.
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L || (length(args) == 4L && args[4L] == "--two"))
groups <- if (length(args) == 4L) 2L else c(4L, 8L)
root <- args[3L]
library(faissR)
con <- file(args[1L], "rb")
hdr <- readBin(con, integer(), 2L, 4L, endian = "little")
stopifnot(hdr[1L] >= 1000000L, hdr[2L] == 96L)
x <- matrix(readBin(con, numeric(), 96000000L, 4L, endian = "little"),
    ncol = 96L, byrow = TRUE)
close(con)
ids <- readBin(args[2L], integer(), 65536L, 4L, endian = "little")
stopifnot(length(ids) == 65536L, !anyDuplicated(ids), all(ids >= 0L),
    all(ids < 1000000L))
fit <- x[ids + 1L, , drop = FALSE]
rm(x)
invisible(gc())
for (g in groups) {
    start <- proc.time()[3L]
    y <- fast_kmeans(fit, centers = g, backend = "cpu",
        max_iter = 20L, n_init = 1L, n_threads = 3L, seed = 42L,
        tuning = "fixed")$centers
    stopifnot(identical(dim(y), c(g, 96L)), all(is.finite(y)))
    path <- file.path(root, paste0(g, "-centers.bin"))
    stopifnot(!file.exists(path))
    writeBin(as.vector(t(y)), path, size = 8L, endian = "little")
    cat("faissR", as.character(packageVersion("faissR")),
        "clusters", g, "seconds", proc.time()[3L] - start, "\n")
}
