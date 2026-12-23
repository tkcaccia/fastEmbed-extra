# Run the short correctness test first, in the same R process.
# Retain every warm observation. Fit times always exclude their audits.
source("smoke.R", local = TRUE)
stopifnot(n == 131075L, g %in% c(1L, 2L))
if (g == 2L) stopifnot(all(replicas > 0.99))
n <- 1000000L
x <- read_input(args[1])
xf <- float::fl(x)
set.seed(4771)
q <- sample.int(n, 256L)
ref <- nearest(x, q, k)
set.seed(42)
y <- scale(matrix(rnorm(n * 2L), n), scale = FALSE) / 4
emit("warm-input", n = n, query_seed = 4771, holdout_queries = 128L,
    neighbors = k, perplexity = k, rounds = 3L, init_seed = 42L)

# Prefix output and stage names so no control receipts are overwritten.
base_emit <- emit
base_timed <- timed
emit <- function(key, ...) base_emit(paste0(prefix, key), ...)
timed <- function(label, expr) base_timed(paste0(prefix, label), expr)
arms <- if (g == 1L) "auto" else c("auto", "sharded", "replicated")
orderings <- if (g == 1L) list(0L) else list(0L, devices)
for (i in 1:3) {
    prefix <- paste0("warm-", i, "-")
    for (mode in arms) {
        candidate <- graph_run(if (mode == "auto") NULL else devices, mode)
        if (i == 1L && mode == "auto") one <- candidate
        rm(candidate)
    }
    arms <- c(tail(arms,-1L), arms[1L])
    for (dev in orderings) {
        z <- pca_case(dev)
        if (i == 1L && length(dev) == 1L) ref_pca <- z
        stopifnot(relative(z, ref_pca) < 1e-4)
    }
    for (method in c("tsne", "external", "fresh")) {
        for (dev in orderings) {
            label <- paste0(method, "-timing-", length(dev))
            fit <- timed(label, embedding(dev, method))
            cfg <- attr(fit$value, "fastEmbedR_config")
            coord <- as_dbl(fit$value)
            stopifnot(identical(dim(coord),c(n,2L)),all(is.finite(coord)))
            if (method == "tsne" && length(dev) == 2L) stopifnot(
                identical(cfg$optimizer, "cuda_resident_coordinated_nccl"),
                sum(cfg$per_device_attraction_edges) == n*k,
                length(cfg$cuda_stage_seconds$per_device_attraction) == 2L,
                all(cfg$cuda_stage_seconds$per_device_attraction > 0))
            if (method != "tsne") {
                stopifnot(length(cfg$per_device_edge_visits) == length(dev),
                    all(cfg$per_device_edge_visits > 0))
                if (method == "fresh") stopifnot(
                    cfg$graph_build$membership_rows_solved == n,
                    isTRUE(cfg$graph_build$membership_parameters_reused))
            }
            if (length(dev) == 1L) single <- coord else multi <- coord
            emit(label, seconds=fit$seconds, optimizer=cfg$optimizer,
                graph_builder=cfg$graph_prep_backend, nnz=cfg$graph_nnz,
                initialization=cfg$initialization_elapsed_sec,
                optimization=cfg$optimization_elapsed_sec,
                cuda_stages=cfg$cuda_stage_seconds, edge_visits=cfg$per_device_edge_visits,
                device_phases=cfg$device_phase_seconds,
                attraction_edges=cfg$per_device_attraction_edges)
            rm(coord, fit)
        }
        if (g == 2L) {
            e <- if (method=="fresh") relative(multi,single) else
                relative(multi-y,single-y)
            emit(paste0(method,"-error"), relative_l2=e, within_tolerance=e<1e-3)
            rm(single,multi)
        }
    }
    orderings <- rev(orderings)
}
base_emit("warm-complete", scope="Three warmed short checks. No full-fit timings.",
    rows=n, tSNE_iterations=2L, UMAP_epochs=5L)
# Exercise the small weighted case and a reversed device order separately.
# These fixtures are excluded from the warm timings.
if (g == 2L) local({
    rows <- 513L
    set.seed(420)
    distances <- as.matrix(dist(matrix(rnorm(rows * 5L), rows)))
    diag(distances) <- Inf
    ids <- t(apply(distances, 1L, function(z) order(z)[seq_len(k)]))
    d <- matrix(distances[cbind(rep(seq_len(rows),k), as.vector(ids))],rows)
    initial <- scale(matrix(rnorm(rows * 2L),rows),scale=FALSE)/4
    run <- function(dev, p, weights=d) {
        values <- fastEmbedR::tsne_knn(ids,weights,Y_init=initial,
            n_neighbors=k,perplexity=p,backend="cuda",devices=dev,
            early_exaggeration_iter=0L,n_iter=2L,learning_rate=40,
            final_momentum=0,auto_config=FALSE,seed=420L)
        as_dbl(values) - initial
    }
    weighted <- relative(run(0:1,10),run(0L,10))
    uniform <- relative(run(0:1,30,matrix(1,rows,k)),run(0:1,30))
    base_emit("affinity-fixture", weighted_error=weighted, uniform_error=uniform)
    stopifnot(max(weighted,uniform)<1e-3)
    offsets <- 2L * 0:rows
    ids <- as.integer(rbind(seq_len(rows) %% rows, (seq_len(rows)+257L) %% rows))
    weights <- rep(c(1,0.375),rows)
    for (dimension in 2:3) {
        init <- matrix(sin(seq_len(rows*dimension)),rows,dimension)
        optimize <- function(dev, cap=Inf) {
            fastEmbedR:::umap_cuda_optimize_csr_multigpu_cpp(offsets,ids,weights,
                init,13L,5L,1,0.1,1,7L,dev,device_limit=cap)
        }
        a <- optimize(0L)
        for (cap in c(Inf,12*(rows+1L)*dimension + 24*length(ids))) {
            b <- optimize(c(1L,0L),cap)
            stopifnot(identical(a$Y,b$Y),all(b$per_device_edge_visits>0),
                sum(b$per_device_edge_visits)==sum(a$per_device_edge_visits))
        }
        base_emit(paste0("reversed-owners-",dimension,"d"),exact=TRUE)
    }
})
