args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L, !file.exists(args[2L]))
n <- as.integer(args[1L])
stopifnot(as.character(n) == args[1L], n >= 1000L, n <= 50000000L)
set.seed(420L)
out <- file(args[2L], "wb")
tryCatch({
    for (first in seq.int(1L, n, 65536L)) {
        count <- min(65536L, n - first + 1L)
        writeBin(rnorm(2L * count, sd = 0.1), out, size = 4L,
            endian = "little")
    }
}, finally = close(out))
stopifnot(file.size(args[2L]) == 8 * n)
