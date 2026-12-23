# CPU-only check of the production pair, resident CSR and CUDA scalar rules.
# Rscript --vanilla check-pruning.R /path/to/fastEmbedR /fresh/path/result.json
Sys.setenv(CUDA_VISIBLE_DEVICES = "", OPENBLAS_NUM_THREADS = 1L,
    OMP_NUM_THREADS = 1L)
suppressPackageStartupMessages(library(fastEmbedR))
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L, !file.exists(args[2L]))
src <- normalizePath(file.path(args[1L], "src"), mustWork = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
here <- dirname(normalizePath(script))
root <- tempfile("prune-parity-")
stopifnot(dir.create(root))

# Use actual scalar function bodies from this build. Fail on source drift.
extract <- function(lines, from, until, before = 0L, after = 0L) {
    i <- which(startsWith(lines, from))
    j <- which(startsWith(lines, until))
    stopifnot(length(i) == 1L, length(j) == 1L, j > i)
    lines[seq.int(i - before, j - 1L + after)]
}
build <- function() {
    wide <- readLines(file.path(src, "wide-csr-cuda-build.cuh"))
    cuda <- readLines(file.path(src, "embedding_cuda_kernels.cpp"))
    text <- c(extract(wide, "using WideEdgeKey = ",
        "__global__ void wide_compact_edges", after = -1L),
        extract(wide, "struct WideScheduledEdge {",
            'extern "C" int fastembedr_cuda_umap_wide_graph_counts', after = -2L),
        extract(cuda, "static __device__ __forceinline__ unsigned int mix_uint(",
            "static __device__ __forceinline__ float deterministic_unit("),
        extract(cuda, "positive_samples_this_epoch_umap_schedule(",
            "// Read the same coordinates that other threads update", before = 1L))
    writeLines(text, file.path(root, "scalar.inc"))
    binary <- file.path(root, "check")
    status <- system2(Sys.getenv("CXX", "c++"),
        c("-std=c++17", "-ffp-contract=off", "-O2",
            paste0("-I", shQuote(c(src, root))),
            shQuote(file.path(here, "check-pruning.cpp")), "-o", shQuote(binary)))
    stopifnot(status == 0L)
    binary
}

fixture <- function(n) {
    # Three tiles with an incomplete final tile. Reciprocal and one-way
    # neighbors visit every block cell. The long tail straddles both cutoffs.
    shifts <- c(65536L, -65536L, 1L, -1L, 65L, -65L, 661L, -661L,
        1024L, -1024L, -200L, 200L, 2:19)
    ids <- outer(seq_len(n) - 1L, shifts, function(i, j) (i + j) %% n + 1L)
    storage.mode(ids) <- "integer"
    d <- outer(1 + (seq_len(n) %% 97L) / 100,
        c((1:23) / 10, 2.5, 3, 4, 5, 6, 8, 11))
    d[seq.int(1L, n, 997L), ] <- 0
    d[seq.int(2L, n, 991L), 1:2] <- 0
    prefix <- file.path(root, "raw")
    writeBin(c(t(ids)), paste0(prefix, ".indices.u32"), size = 4L, endian = "little")
    writeBin(c(t(d)), paste0(prefix, ".distances.f32"), size = 4L, endian = "little")
    raw <- fastEmbedR::massive_knn_graph(prefix, n, 30L)
    pair <- fastEmbedR:::umap_pair_graph(raw, file.path(root, "graph"), "384MB", 1L)
    csr <- fastEmbedR::prepare_umap_knn(ids, float::fl(d), backend = "cpu",
        n.cores = 1L, graph_mode = "fuzzy")$graph
    stopifnot(pair$n_edges >= csr$nnz, csr$nnz > 0,
        length(csr$offsets) == n + 1L, inherits(csr$weights, "float32"))
    for (name in c("offsets", "neighbors", "weights")) {
        x <- csr[[name]]
        if (inherits(x, "float32")) x <- methods::slot(x, "Data")
        writeBin(as.integer(x), file.path(root, name), size = 4L, endian = "little")
    }
}

run <- function() {
    on.exit(unlink(root, recursive = TRUE))
    binary <- build()
    n <- 2L * 65536L + 65L
    fixture(n)
    gc()
    status <- system2(binary, c(shQuote(root), n, shQuote(args[2L])))
    stopifnot(status == 0L)
    cat(readLines(args[2L]), sep = "\n")
}
run()
