# Small CPU-only replay of resident and file-backed workflows.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply the path to fit-precomputed.R.")
source(args[[1L]])

check_pca <- function(x, source, path, budget) {
    resident <- fastEmbedR::pca(x, ncomp = 2L, backend = "cpu",
        n.cores = 1L, seed = 42L, storage = "resident")
    backed <- fastEmbedR::pca(source, ncomp = 2L, backend = "cpu",
        n.cores = 1L, seed = 42L, storage = "file_backed",
        output = file.path(path, "pca.f32"), memory_limit = budget)
    scores <- fastEmbedR::massive_read_rows(backed$scores, 3L, 5L)
    reference <- prcomp(float::dbl(x), rank. = 2L)$rotation
    cosine <- function(fit) {
        loadings <- fit$loadings
        if (inherits(loadings, "float32")) loadings <- float::dbl(loadings)
        basis <- qr.Q(qr(loadings))
        min(svd(crossprod(reference, basis), nu = 0L, nv = 0L)$d)
    }
    agreement <- c(resident = cosine(resident), file_backed = cosine(backed))
    stopifnot(grepl("cpu", resident$backend), grepl("cpu", backed$backend),
        identical(dim(resident$scores), c(nrow(x), 2L)),
        all(is.finite(resident$scores)), all(is.finite(scores)),
        identical(dim(scores), c(5L, 2L)), all(agreement >= .99))
    print(list(method = "PCA", minimum_loading_cosine = agreement,
        resident_backend = resident$backend, file_backed_backend = backed$backend,
        file_backed_resources = backed$resources))
}

check_clustering <- function(neighbors, k, n) {
    graph <- fastEmbedR::knn_graph(neighbors, k = k, backend = "cpu",
        n.cores = 1L)
    stopifnot(identical(graph$parameters$source, "precomputed_knn"))
    for (method in c("leiden", "louvain")) {
        fit <- fastEmbedR::graph_cluster(graph, method = method,
            backend = "cpu", n.cores = 1L, seed = 42L)
        stopifnot(identical(fit$backend, "cpu"), length(fit$membership) == n,
            all(is.finite(fit$membership)), all(fit$membership >= 1L))
        cat(method, "passed on the shared prepared graph\n")
    }
}

reproduce_cpu <- function() {
    set.seed(42L)
    x <- matrix(rnorm(192L * 8L), 192L, 8L)
    k <- 30L
    budget <- 1024^3
    # Round the resident and file-backed inputs to the same float32 values.
    x <- float::fl(x)
    path <- tempfile("fastembedr-reproduction-")
    stopifnot(dir.create(path))
    on.exit(unlink(path, recursive = TRUE), add = TRUE)
    source_file <- file.path(path, "input.f32")
    writeBin(as.vector(t(float::dbl(x))), source_file, size = 4L,
        endian = "little")
    source <- fastEmbedR::massive_matrix(source_file, nrow(x), ncol(x))
    check_pca(x, source, path, budget)
    resident <- fastEmbedR::precompute_knn(x, k = k, backend = "cpu",
        n.cores = 1L, target_recall = .99, storage = "resident")
    backed <- fastEmbedR::precompute_knn(source, k = k, backend = "cpu",
        n.cores = 1L, target_recall = .99, storage = "file_backed",
        memory_limit = budget, output = file.path(path, "knn"))
    distance <- as.matrix(dist(float::dbl(x)))
    diag(distance) <- Inf
    exact <- t(apply(distance, 1L, function(row) order(row)[seq_len(k)]))
    resident_recall <- mean(vapply(seq_len(nrow(x)), function(i) {
        mean(resident$indices[i, ] %in% exact[i, ])
    }, numeric(1L)))
    backed_recall <- mean(vapply(seq_len(nrow(x)), function(i) {
        row <- fastEmbedR:::massive_read_graph_edges(backed, first = i, n = 1L)
        mean(row$to %in% exact[i, ])
    }, numeric(1L)))
    stopifnot(resident_recall == 1, backed_recall == 1)
    cat("Independent exact-reference recall", resident_recall,
        backed_recall, "\n")
    shared <- write_matched_knn_formats(resident, file.path(path, "shared"))
    resident <- readRDS(shared$resident_path)
    backed <- shared$file_backed
    for (i in seq_len(nrow(x))) {
        row <- fastEmbedR:::massive_read_graph_edges(backed, first = i, n = 1L)
        stopifnot(identical(as.integer(row$to), as.integer(resident$indices[i, ])),
            identical(as.numeric(row$distance),
                as.numeric(float::dbl(resident$distances[i, , drop = FALSE]))))
    }
    cat("Matched neighbor IDs and float32 distances in all rows\n")
    check_clustering(resident, k, nrow(x))
    for (method in c("umap", "tsne")) {
        on_ram <- fit_precomputed_embedding(method, x, resident, "cpu", 2L,
            42L, early = 20L, iterations = 40L)
        output <- file.path(path, paste0(method, ".f32"))
        on_disk <- fit_precomputed_embedding(method, source, backed, "cpu",
            2L, 42L, output, budget, early = 20L, iterations = 40L)
        backing <- fastEmbedR::massive_matrix(output, nrow(x), 2L)
        layout <- fastEmbedR::massive_read_rows(backing, 1L, nrow(x))
        resident_backend <- on_ram$fit$parameters$backend
        backed_backend <- on_disk$fit$backend
        stopifnot(identical(dim(on_ram$fit$layout), c(nrow(x), 2L)),
            identical(dim(layout), c(nrow(x), 2L)),
            all(is.finite(on_ram$fit$layout)), all(is.finite(layout)),
            any(grepl("cpu", resident_backend)), any(grepl("cpu", backed_backend)),
            on_ram$timing["knn", "elapsed"] == 0,
            on_disk$timing[["knn"]] == 0,
            all(file.exists(c(backed$indices_path, backed$values_path))))
        print(list(method = method, resident_backend = resident_backend,
            file_backed_backend = backed_backend))
        cat(method, "resident and file-backed embedding passed\n")
        print(on_disk$timing)
    }
    print(sessionInfo())
}

reproduce_cpu()
