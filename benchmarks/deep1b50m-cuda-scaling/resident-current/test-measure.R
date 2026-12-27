# CPU-only checks. Use the validator produced by build-validator.sh.
Sys.setenv(CUDA_VISIBLE_DEVICES = "")
source("measure.R", local = TRUE)
source("fixture.R", local = TRUE)
test_measure <- function() {
    folder <- tempfile("fit-clock-")
    stopifnot(dir.create(folder))
    on.exit(unlink(folder, recursive = TRUE))
    f <- test_fixture()
    n <- nrow(f$x)
    raw <- file.path(folder, "input.f32")
    writeBin(as.double(t(float::dbl(f$x))), raw, size = 4L, endian = "little")
    x <- read_resident_features(folder, n)
    stopifnot(identical(x@Data, f$x@Data), !isTRUE(attr(x,
        "faissR_row_major_float32", exact = TRUE)))
    check <- load_validator(commandArgs(TRUE)[1])
    g <- structure(c(f$graph, list(index_base = 1L, metric = "euclidean",
        exclude_self = TRUE)), class = "fastEmbedR_knn")
    saved <- file.path(folder, "frozen graph.rds")
    saveRDS(g, saved, compress = FALSE)
    checksum <- function() substr(system2("sha256sum", shQuote(saved), stdout = TRUE), 1, 64)
    digest <- checksum()
    distance <- check_graph_distances(x, g, seq_len(n))
    stopifnot(distance$queries == n, distance$distances == n * 30L)
    bad <- g
    bad$distances <- float::fl(float::dbl(g$distances) + 0.1)
    stopifnot(inherits(try(check_graph_distances(x, bad, seq_len(n)),
        silent = TRUE), "try-error"))
    stopifnot(identical(read_matched_graph(saved, digest, n), g),
        inherits(try(read_matched_graph(saved, digest, n+1L), silent = TRUE), "try-error"))
    g$exclude_self <- FALSE
    saveRDS(g, saved, compress = FALSE)
    stopifnot(inherits(try(read_matched_graph(saved, digest, n), silent = TRUE), "try-error"),
        inherits(try(read_matched_graph(saved, checksum(), n), silent = TRUE), "try-error"))
    stopifnot(check(f$graph$indices, f$graph$distances, n, 30L, 2L))
    for (y in list(f$init, float::fl(f$init))) {
        dest <- tempfile(tmpdir = folder)
        limits <- export_layout(y, n, dest)
        stopifnot(identical(limits$finite_rows, n), file.size(dest) == 8 * n)
        back <- matrix(readBin(dest, "numeric", 2*n, size=4, endian="little"), n, 2L, byrow=TRUE)
        stopifnot(identical(back, f$init))
        stopifnot(inherits(try(export_layout(y, n, dest), silent = TRUE),
            "try-error"))
    }
    fails <- f$init
    fails[n, 2L] <- NaN
    stopifnot(inherits(try(export_layout(fails, n,
        tempfile(tmpdir=folder)), silent = TRUE), "try-error"))
    path <- file.path(folder, "io.txt")
    stopifnot(is.null(read_process_io(path)))
    fake <- c("rchar: 1", "read_bytes: 4294967296", "write_bytes: 1024",
        "cancelled_write_bytes: 0")
    for (bad in list(fake[-3L], c(fake, fake[2L]),
            sub("1024", "NaN", fake), sub("1024", "9007199254740992", fake))) {
        writeLines(bad, path)
        stopifnot(is.null(read_process_io(path)))
    }
    writeLines(fake, path)
    base <- read_process_io(path)
    stopifnot(isTRUE(base[1L] == 2^32),
        fit_io(NULL, base)$status == "unavailable",
        fit_io(base, base - 1)$status == "unavailable",
        fit_io(base, base + 8192)$delta$read_bytes == 8192)
    fit <- measure_current("fixture", function() {
        writeBin(raw(65536L), file.path(folder, "temporary"))
        Sys.sleep(0.025)
        list(seconds = 0.02, stages = list(optimizer = 0.02),
            config = list(k = 30L), layout = f$init)
    }, folder)
    record <- jsonlite::read_json(file.path(folder, "fixture.json"))
    if (!is.null(read_process_io())) {
        stats <- record$storage_io
        stopifnot(stats$status == "measured", stats$delta$write_bytes >= 0,
            stats$delta$write_bytes ==
                stats$after$write_bytes - stats$before$write_bytes)
        message("Fixture storage writes in bytes: ", stats$delta$write_bytes)
    } else stopifnot(record$storage_io$status == "unavailable")
    stopifnot(is.null(record$layout), record$seconds == 0.02,
        record$worker_seconds >= record$seconds)
    invisible(TRUE)
}
test_measure()
