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
    fit <- measure_current("fixture", function() {
        Sys.sleep(0.025)
        list(seconds = 0.02, stages = list(optimizer = 0.02),
            config = list(k = 30L), layout = f$init)
    }, folder)
    record <- jsonlite::read_json(file.path(folder, "fixture.json"))
    stopifnot(is.null(record$layout), record$seconds == 0.02,
        record$worker_seconds >= record$seconds)
    invisible(TRUE)
}
test_measure()
