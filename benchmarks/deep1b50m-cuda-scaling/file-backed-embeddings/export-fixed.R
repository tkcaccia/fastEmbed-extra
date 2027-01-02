# Shared Figure 6 inputs. Run once on a host that can hold the resident RDS.
# Only deserialize a trusted graph whose digest was recorded at generation.
fixed_limit <- list(ram = floor(12.8 * 2^30), vram = 4.625 * 2^30)

fixed_devices <- function(cards) {
    stopifnot(length(cards) == 1L, cards %in% c("1", "2", "4", "8"))
    seq_len(as.integer(cards)) - 1L
}

check_cuda_width <- function(devices) {
    stopifnot(faissR::cuda_available(),
        fastEmbedR:::massive_cuda_device_count_cpp() == length(devices),
        length(devices) == 1L || fastEmbedR:::massive_nccl_available_cpp())
}

fixed_packages <- function() {
    pkg <- function(name) {
        info <- utils::packageDescription(name)
        dll <- getLoadedDLLs()[[name]][["path"]]
        list(version = info$Version, revision = info$RemoteSha,
             native_sha256 = fixed_hash(dll))
    }
    list(fastEmbedR = pkg("fastEmbedR"), faissR = pkg("faissR"))
}

# Workers and tests run in their own directory. Resolve the pin file
# when this script is sourced, before a caller can change directories.
if (sys.nframe() > 0L) {
    fixed_pin_file <- file.path(normalizePath(".."), "file-backed-knn",
        "replay-pins.csv")
}

fixed_builds <- function(packages = fixed_packages()) {
    pins <- read.csv(fixed_pin_file, colClasses = "character")
    expected <- c("faissR", "fastEmbedR")
    stopifnot(identical(sort(pins$package), sort(expected)),
        identical(sort(names(packages)), sort(expected)),
        all(grepl("^[0-9a-f]{40}$", pins$revision)))
    for (i in seq_len(nrow(pins))) {
        name <- pins$package[i]
        pkg <- packages[[name]]
        if (!identical(pkg$version, pins$version[i]) ||
            !identical(pkg$revision, pins$revision[i]))
            stop("Install the Figure 6 file-backed revision of ", name)
        stopifnot(isTRUE(grepl("^[0-9a-f]{64}$", pkg$native_sha256)))
    }
    packages
}

fixed_hash <- function(path, skip = 0L) {
    digest::digest(file = path, algo = "sha256", skip = skip)
}

fixed_original <- function(ids, distances) {
    identical(ids, "8cd105020acfad361465064d3eb5b3be329870de2ffbbda729056c5f8c140fd7") &&
        identical(distances, "621ca5cd0fa8487c674808b546fe944448db128b264dd970c1634d83a5ebd21a")
}

# Copy bit patterns, preserving the one-based IDs and the exact float32 values.
# Each matrix is column-major in R and each output holds complete rows.
fixed_write <- function(g, ids, distances, block = 65536L) {
    n <- nrow(g$indices)
    fi <- file(ids, "wb")
    on.exit(close(fi))
    fd <- file(distances, "wb")
    on.exit(close(fd), add = TRUE)
    for (a in seq.int(1L, n, block)) {
        rows <- seq.int(a, min(n, a + block - 1L))
        index <- g$indices[rows, , drop = FALSE]
        bits <- g$distances@Data[rows, , drop = FALSE]
        d <- float::dbl(float::float32(bits))
        # For N=50M this key fits exactly in an R double.
        stopifnot(all(index >= 1L & index <= n), !any(index == rows),
            !anyDuplicated(as.double(index) * n + rows),
            all(is.finite(d)), all(d >= 0), all(d[, -1L] >= d[, -30L] - 1e-6))
        writeBin(as.integer(t(index)), fi, size = 4L, endian = "little")
        writeBin(as.integer(t(bits)), fd, size = 4L, endian = "little")
    }
}

export_fixed <- function(rds, expected, dest, n = 50000000L) {
    stopifnot(requireNamespace("float", quietly = TRUE),
        requireNamespace("jsonlite", quietly = TRUE),
        grepl("^[a-f0-9]{64}$", expected), identical(fixed_hash(rds), expected))
    g <- readRDS(rds)
    stopifnot(inherits(g, "fastEmbedR_knn"), identical(g$index_base, 1L),
        isTRUE(g$exclude_self), identical(g$metric, "euclidean"),
        is.null(g$neighbor_repair), is.null(g$neighbor_corrections),
        is.null(attr(g, "neighbor_repair", exact = TRUE)),
        is.integer(g$indices), inherits(g$distances, "float32"),
        identical(dim(g$indices), c(as.integer(n), 30L)),
        identical(dim(g$indices), dim(g$distances)), dir.create(dest, mode = "0700"))
    i <- file.path(dest, "knn.indices.u32")
    d <- file.path(dest, "knn.distances.f32")
    fixed_write(g, i, d)
    stopifnot(all(file.size(c(i, d)) == 120 * n))
    x <- list(n = n, k = 30L, rds_sha256 = expected,
        ids_sha256 = fixed_hash(i), distances_sha256 = fixed_hash(d))
    x$historical <- fixed_original(x$ids_sha256, x$distances_sha256)
    if (expected == "372c42ffaf7f28fb18dbdd9a3a0af3cc5253d965243e9403e62ee26e1869a3b7")
        stopifnot(x$historical)
    jsonlite::write_json(x, file.path(dest, "graph.json"), auto_unbox = TRUE, pretty = TRUE)
    invisible(x)
}

# Input preparation and validation are outside the embedding timers.
fixed_inputs <- function(data, ids, distances, n = 50000000L) {
    paths <- normalizePath(c(data, ids, distances), mustWork = TRUE)
    stamp <- file.info(paths)[c("size", "mtime", "ctime")]
    prefix <- sub("\\.indices\\.u32$", "", paths[2L])
    header <- stamp$size[1L] - 384 * n
    stopifnot(header %in% c(0, 8), all(stamp$size[2:3] == 120 * n),
        paths[2L] == paste0(prefix, ".indices.u32"),
        paths[3L] == paste0(prefix, ".distances.f32"))
    if (header == 8) {
        dims <- readBin(paths[1L], integer(), n = 2L, size = 4L, endian = "little")
        stopifnot(identical(dims, c(as.integer(n), 96L)))
    }
    sha <- fixed_hash(paths[1L], header)
    if (n == 5e7) stopifnot(sha ==
        "31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890")
    graph <- jsonlite::read_json(file.path(dirname(prefix), "graph.json"))
    stopifnot(isTRUE(graph$n == n), isTRUE(graph$k == 30L),
        isTRUE(grepl("^[a-f0-9]{64}$", graph$rds_sha256)),
        identical(graph$ids_sha256, fixed_hash(paths[2L])),
        identical(graph$distances_sha256, fixed_hash(paths[3L])),
        identical(graph$historical, fixed_original(graph$ids_sha256, graph$distances_sha256)),
        identical(stamp, file.info(paths)[names(stamp)]))
    list(data = paths[1L], format = if (header == 8) "fbin" else "f32",
        prefix = prefix, graph = graph, feature_sha256 = sha,
        historical = graph$historical, stamp = stamp)
}

fixed_layout <- function(path, n) {
    stopifnot(isTRUE(file.size(path) == n * 8))
    con <- file(path, "rb")
    on.exit(close(con))
    lo <- rep(Inf, 2L)
    hi <- -lo
    for (a in seq.int(1L, n, 131072L)) {
        count <- 2 * min(131072L, n - a + 1)
        z <- readBin(con, numeric(), n = count, size = 4L, endian = "little")
        stopifnot(length(z) == count, all(is.finite(z)))
        dim(z) <- c(2L, count / 2)
        lo <- pmin(lo, c(min(z[1L, ]), min(z[2L, ])))
        hi <- pmax(hi, c(max(z[1L, ]), max(z[2L, ])))
    }
    stopifnot(all(hi > lo))
    list(rows = n, minimum = lo, maximum = hi, sha256 = fixed_hash(path))
}

fixed_process <- function() {
    field <- function(path, key) {
        if (!file.exists(path)) return(NA_real_)
        x <- grep(paste0("^", key, ":"), readLines(path, warn = FALSE), value = TRUE)
        if (length(x) == 1L) as.numeric(strsplit(x, "[[:space:]]+")[[1L]][2L]) else NA_real_
    }
    c(read_bytes = field("/proc/self/io", "read_bytes"),
        write_bytes = field("/proc/self/io", "write_bytes"),
        peak_rss_bytes = 1024 * field("/proc/self/status", "VmHWM"))
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    if (length(args) != 3L) stop("Usage: Rscript export-fixed.R GRAPH_RDS GRAPH_SHA256 NEW_DIR")
    export_fixed(args[1L], args[2L], args[3L])
}
