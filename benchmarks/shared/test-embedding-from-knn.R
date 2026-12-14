script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "embedding-neighbors.R"))
source(file.path(here, "run-embedding-from-knn.R"))
backend <- match.arg(commandArgs(TRUE)[1L], c("cpu", "metal", "cuda"))

test_runner <- function(backend) {
    work <- tempfile("embedding-benchmark-test-")
    dir.create(work)
    on.exit(unlink(work, recursive = TRUE), add = TRUE)
    n <- 100L
    k <- 30L
    x <- rbind(matrix(0, 34L, 2L), cbind(seq_len(66L), 1))
    d <- as.matrix(dist(x))
    diag(d) <- Inf
    ids <- t(apply(d, 1L, order))[, seq_len(k)]
    ds <- matrix(d[cbind(rep(seq_len(n), k), c(ids))], n)
    prefix <- file.path(work, "original")
    features <- file.path(work, "features.f32")
    init <- file.path(work, "init.f32")
    knn <- file.path(work, "knn.rds")
    writeBin(as.double(t(x)), features, size = 4L, endian = "little")
    writeBin(sin(seq_len(n * 2L)) / 100, init, size = 4L, endian = "little")
    paths <- paste0(prefix, c(".indices.u32", ".distances.f32"))
    writeBin(as.integer(t(ids)), paths[[1L]], size = 4L, endian = "little")
    writeBin(as.double(t(ds)), paths[[2L]], size = 4L, endian = "little")
    saveRDS(list(indices = ids, distances = ds), knn)
    hash <- tools::md5sum(paths)
    cfg <- list(rows = n, k = k, knn_prefix = prefix,
        input = list(path = features, format = "f32", rows = n, columns = 2L),
        backend = backend, workers = if (backend == "cpu") 4L else 1L,
        memory_limit = if (backend == "cuda") list(ram = "1GB", vram = "1GB")
            else if (backend == "metal") "2GB" else "1GB",
        perplexity = 30, early_exaggeration_iter = 2L, n_iter = 4L)
    run <- function(method, storage, mode = "fuzzy", host = FALSE) {
        case <- cfg
        case$method <- method
        case$storage <- storage
        case$graph_mode <- mode
        case$output <- tempfile(paste0(method, "-", mode, "-"), tmpdir = work)
        if (host) case$knn_rds <- knn
        if (!(method == "umap" && host)) case$init <- init
        receipt <- run_embedding_from_knn(case)
        stopifnot(receipt$neighbor_repair$status == "applied",
            receipt$neighbor_repair$changed_rows == 34L,
            receipt$audited_output_rows == n,
            identical(tools::md5sum(paths), hash))
        cat(method, storage, mode, receipt$backend,
            receipt$neighbor_repair$changed_rows, "\n")
    }
    run("tsne", "file_backed")
    for (mode in c("binary", "fuzzy")) run("umap", "file_backed", mode)
    if (backend == "cpu") {
        run("tsne", "resident")
        run("tsne", "resident", host = TRUE)
        for (mode in c("binary", "fuzzy"))
            run("umap", "resident", mode, host = TRUE)
    }
}

test_runner(backend)
