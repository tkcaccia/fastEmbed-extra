# Recreate the 1M resident UMAP graph only when native.R was omitted.
suppressPackageStartupMessages(library(fastEmbedR))
invisible(loadNamespace("faissR"))
options(n.cores = 4L, warn = 1)
n <- 1000000L
a <- readRDS("common-knn.rds")
stopifnot(identical(dim(a$ids), c(n, 30L)),
          identical(dim(a$distances), dim(a$ids)))
f <- file("prefix.fbin", "rb")
header <- readBin(f, "integer", 2L, size = 4L, endian = "little")
stopifnot(header[1L] >= n, header[2L] == 96L)
v <- readBin(f, "numeric", n * 96L, size = 4L, endian = "little")
close(f)
stopifnot(length(v) == 96L * n, all(is.finite(v)))
x <- float::fl(matrix(v, nrow = n, byrow = TRUE))
raw <- list(indices = a$ids, distances = a$distances,
            metric = "euclidean", exclude_self = TRUE)
patched <- repair_embedding_neighbors(x, raw, slots = 1L, n.cores = 4L)
calc <- function() proc.time()[["elapsed"]]
t0 <- calc()
p <- prepare_umap_knn(patched$indices, patched$distances,
                      graph_mode = "fuzzy", backend = "cuda", n.cores = 4L)
elapsed <- calc() - t0
g <- p$graph
w <- g$weights
if (inherits(w, "float32")) w <- float::dbl(w)
put <- function(name, x) {
    path <- file.path("pair-csr", name)
    stopifnot(!file.exists(path))
    writeBin(as.vector(x), path, size = 4L, endian = "little")
}
put("ptr", as.integer(g$offsets))
put("ids", as.integer(g$neighbors))
put("weights", w)
jsonlite::write_json(list(graph_s = elapsed, edges = length(w),
    changed_rows = patched$neighbor_repair$changed_rows),
    "records/local-prep/preparation.json", auto_unbox = TRUE, digits = 12)
