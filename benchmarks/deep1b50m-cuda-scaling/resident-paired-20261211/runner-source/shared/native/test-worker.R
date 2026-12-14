suppressPackageStartupMessages(library(float))
source("fit.R")
temporary <- tempfile("resident-comparator-fixture-")
dir.create(temporary)
local({
    on.exit(unlink(temporary, recursive = TRUE))
    n <- 37L
    k <- 30L
    graph <- list(indices = matrix(as.integer(outer(seq_len(n) - 1L, seq_len(k),
        function(row, shift) (row + shift) %% n + 1L)), n, k),
        distances = float::fl(matrix(rep(seq_len(k) / 7, each = n), n, k)))
    files <- export_knn(graph, file.path(temporary, "small"), n, k, 11L)
    stopifnot(files$rows_audited == n, files$bytes_per_file == n * k * 4,
        files$index_base == 1L)
    read_data <- function(path, format, count) {
        link <- file(path, "rb")
        on.exit(close(link))
        readBin(link, format, n = count, size = 4L, endian = "little")
    }
    read_ids <- read_data(files$indices_path, "integer", n * k)
    read_distances <- read_data(files$distances_path, "double", n * k)
    stopifnot(identical(read_ids, c(t(graph$indices))),
        identical(read_distances, c(t(float::dbl(graph$distances)))))
    raw <- list(indices_path = files$indices_path, distances_path = files$distances_path)
    restored <- materialize_knn(raw, n, k,
        function(indices, distances, n, k, nref, first, count, bytes) {
            rows <- seq.int(first, length.out = count)
            stopifnot(nref == n, n == 37L, k == 30L)
            list(indices = matrix(read_ids, n, k, byrow = TRUE)[rows, , drop = FALSE],
                distances = matrix(read_distances, n, k, byrow = TRUE)[rows, , drop = FALSE])
        }, 7L)
    stopifnot(identical(graph$indices, restored$indices),
        identical(graph$distances, restored$distances))

    audit <- file.path(temporary, "rows.csv")
    write.csv(data.frame(row = c(2L, 35L)), audit, row.names = FALSE)
    rows <- read_audit_rows(audit, n)
    output <- file.path(temporary, "neighbors.csv")
    write_neighbors(graph$indices, rows, output)
    frame <- read.csv(output)
    stopifnot(identical(frame$row, rep(rows, each = k)),
        identical(frame$rank, rep(seq_len(k), 2L)),
        identical(frame$neighbor, c(t(graph$indices[rows, ]))))

    xy <- float::fl(cbind(seq_len(n) / 13, -(seq_len(n) + 1L) / 17))
    layout <- file.path(temporary, "layout.f32")
    receipt <- export_layout(xy, layout, n, 5L)
    stopifnot(receipt$finite, receipt$rows == n, receipt$bytes == n * 8,
        identical(read_initialization(layout, n, 4L), float::dbl(xy)),
        identical(receipt$minimum, unname(apply(float::dbl(xy), 2, min))),
        identical(receipt$maximum, unname(apply(float::dbl(xy), 2, max))),
        grepl("^[0-9a-f]{64}$", checksum(layout)))

    clock <- phase_clock(temporary)
    stopifnot(clock$stage("knn", {
        stopifnot(file.exists(file.path(temporary, "call.active")),
            identical(readLines(file.path(temporary, "phase")), "knn"))
        2L
    }, timed_fit = TRUE) == 2L)
    stopifnot(!file.exists(file.path(temporary, "call.active")))
    clock$stage("coordinate_export", {
        stopifnot(!file.exists(file.path(temporary, "call.active")))
    })
    clock$mark("complete")
    stopifnot(identical(names(clock$values()), c("knn", "coordinate_export")),
        identical(sub(".*\\t", "", readLines(file.path(temporary, "phases.tsv"))),
            c("knn", "coordinate_export", "complete")))
    write_result(list(status = "pass", phases = clock$values()),
        file.path(temporary, "result.json"))
    stopifnot(identical(jsonlite::fromJSON(file.path(temporary, "result.json"))$status, "pass"))

    reject <- function(expr) stopifnot(inherits(tryCatch(force(expr),
        error = identity), "error"))
    bad <- graph
    bad$indices[7L, 1L] <- 7L
    rejected_prefix <- file.path(temporary, "bad")
    reject(export_knn(bad, rejected_prefix, n, k, 9L))
    stopifnot(!any(file.exists(paste0(rejected_prefix,
        c(".indices.u32", ".distances.f32", ".indices.u32.part", ".distances.f32.part")))))
    reject(read_initialization(layout, n - 1L))
    xy_bad <- float::dbl(xy)
    xy_bad[n, 2L] <- Inf
    rejected_layout <- file.path(temporary, "invalid.f32")
    reject(export_layout(xy_bad, rejected_layout, n, 8L))
    stopifnot(!any(file.exists(c(rejected_layout, paste0(rejected_layout, ".part")))))
})
cat("Resident comparator input, output, phase and failure fixtures passed.\n")
