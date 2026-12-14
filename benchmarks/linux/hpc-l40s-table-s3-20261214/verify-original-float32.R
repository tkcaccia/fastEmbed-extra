#!/usr/bin/env Rscript
# Ada input qualification only. No scientific fit is executed here.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(dirname(normalizePath(script, mustWork = TRUE)), "common.R"))
suppressPackageStartupMessages(library(float))
args <- commandArgs(TRUE)
stopifnot(length(args) == 4L)
verify <- function() {
    dataset <- args[[1L]]
    expected_n <- as.integer(args[[3L]])
    expected_p <- as.integer(args[[4L]])
    loaded <- load_dataset("/scratch/firenze/NN/Data", dataset)
    stopifnot(identical(dim(loaded$data), c(expected_n, expected_p)))
    stream <- file(args[[2L]], "rb")
    on.exit(close(stream), add = TRUE)
    block_rows <- max(1L, floor(2^20 / expected_p))
    for (first in seq.int(1L, expected_n, by = block_rows)) {
        take <- seq.int(first, min(expected_n, first + block_rows - 1L))
        values <- as_double_matrix(loaded$data[take, , drop = FALSE])
        expected <- writeBin(as.vector(t(values)), raw(), size = 4L, endian = "little")
        observed <- readBin(stream, "raw", n = length(expected))
        if (!identical(expected, observed)) stop("Canonical R float32 values differ at row ", first)
    }
    stopifnot(length(readBin(stream, "raw", n = 1L)) == 0L)
    cat("Verified exact resident float32 feature bytes for", dataset, "\n")
}
verify()
