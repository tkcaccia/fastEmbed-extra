# Input files are zero-based u32 IDs and float32 distances in row order.
suppressPackageStartupMessages(library(fastEmbedR))
args <- commandArgs(TRUE)
n <- as.integer(args[1])
ids <- matrix(readBin(args[2], "integer", 30L*n, size=4L), nrow=n, byrow=TRUE)
dst <- matrix(readBin(args[3], "numeric", 30L*n, size=4L), nrow=n, byrow=TRUE)
stopifnot(all(is.finite(dst)), min(dst)>=0, min(ids)>=0, max(ids)<n)
p <- prepare_umap_knn(ids+1L,float::fl(dst),backend="cuda",n.cores=2L)
g <- p$graph
w <- if (inherits(g$weights,"float32")) float::dbl(g$weights) else g$weights
stopifnot(length(w)==length(g$neighbors), tail(g$offsets,1L)==length(w),
          max(w)==1, min(w)>0)
put <- function(v,key) {
    path <- file.path(args[4],key)
    stopifnot(!file.exists(path))
    writeBin(as.vector(v),path, size=4L, endian="little")
}
put(as.integer(g$offsets),"ptr")
put(as.integer(g$neighbors),"ids")
put(w,"weights")
print(list(nnz=g$nnz,n=n))
