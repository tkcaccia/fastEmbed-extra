# The input is a previously audited rank-30 graph. It is never consumed.
suppressPackageStartupMessages(library(fastEmbedR))
args <- commandArgs(TRUE)
n <- as.integer(args[1])
src <- args[2]
target <- args[3]
workers <- as.integer(args[4])
stopifnot(workers > 0, workers <= 8L)
g <- fastEmbedR:::massive_knn_graph(file.path(src,"knn"), n, 30L)
start <- proc.time()[["elapsed"]]
p <- fastEmbedR:::umap_pair_graph(g, target, "4GB", workers)
elapsed <- proc.time()[["elapsed"]] - start
stopifnot(p$n_vertices == n, p$n_edges > 0, p$n_edges <= 60 * as.double(n),
    file.size(p$indices_path) == p$n_edges*4)
jsonlite::write_json(list(n=n, edges=p$n_edges, build=elapsed,
    workers=workers, method="umap_pair_graph", files=unname(file.size(
    paste0(target,c(".offsets.u64",".pairs.u64",".tiles.u64"))))),
    paste0(target,".json"), auto_unbox=TRUE,digits=12)
