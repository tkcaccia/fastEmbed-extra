# Use a single bounded faissR search on the original saved KNN graph.
prepare_paired_repairs <- function(data, graph, memory_limit, n.cores) {
    if (!inherits(graph, "fastEmbedR_massive_graph") ||
        !identical(graph$storage, "fixed_knn") || !is.null(graph$packed_graph) ||
        !is.null(graph$neighbor_repair) || !is.null(graph$neighbor_corrections))
        stop("Supply the original validated fixed-width KNN graph.", call. = FALSE)
    start <- proc.time()[["elapsed"]]
    tsne <- fastEmbedR::repair_embedding_neighbors(data, graph,
        slots = 2L, memory_limit = memory_limit, n.cores = n.cores)
    seconds <- proc.time()[["elapsed"]] - start
    # The exact search orders the distinct anchors by distance and ID.
    # One-slot UMAP therefore uses the first hit in its last original slot.
    umap <- tsne
    umap$neighbor_repair$slots <- 1L
    correction <- tsne$neighbor_corrections
    if (!is.null(correction)) {
        umap$neighbor_corrections$ids <- correction$ids[, 1L, drop = FALSE]
        umap$neighbor_corrections$distances <-
            correction$distances[, 1L, drop = FALSE]
    }
    list(tsne = tsne, umap = umap, common_repair_seconds = seconds)
}

# Run on Chiamaka, where the validated source features and distances reside.
export_tsne_repair <- function(graph, directory) {
    stopifnot(isTRUE(graph$k == 30L), identical(graph$index_dtype, "uint32"),
        identical(graph$neighbor_repair$slots, 2L), !file.exists(directory))
    correction <- fastEmbedR:::embedding_graph_corrections(graph)
    metadata <- graph$neighbor_repair
    stopifnot(length(correction$rows) == metadata$changed_rows)
    source <- graph$indices_path
    digest <- function(path) {
        output <- system2("sha256sum", c("--", shQuote(path)), stdout = TRUE)
        value <- sub(" .*", "", output)
        stopifnot(is.null(attr(output, "status")), length(value) == 1L,
            grepl("^[a-f0-9]{64}$", value))
        value
    }
    source_identity <- fastEmbedR:::massive_checkpoint_input_files_identity(source)
    source_sha <- digest(source)
    stopifnot(identical(source_identity,
        fastEmbedR:::massive_checkpoint_input_files_identity(source)),
        identical(correction, fastEmbedR:::embedding_graph_corrections(graph)))

    stopifnot(dir.create(directory))
    path <- file.path(directory, "tsne-tail-edits.u32")
    write_tsne_tail_edits(path, correction)
    metadata$source_graph <- NULL
    receipt <- list(schema = "fastembedr-tsne-tail-edits-v1",
        rows = as.integer(graph$n_vertices), k = graph$k, slots = metadata$slots,
        source_sha256 = source_sha, edits_sha256 = digest(path),
        changed_rows = metadata$changed_rows, neighbor_repair = metadata)
    jsonlite::write_json(receipt, file.path(directory, "tsne-tail-edits.json"),
        auto_unbox = TRUE, pretty = TRUE)
    invisible(receipt)
}

write_tsne_tail_edits <- function(path, correction) {
    stream <- file(path, "wb")
    on.exit(close(stream))
    n <- length(correction$rows)
    if (n == 0L) return(invisible(NULL))
    for (first in seq.int(1L, n, by = 65536L)) {
        rows <- seq.int(first, min(first + 65535, n))
        values <- cbind(correction$rows[rows],
            correction$ids[rows, , drop = FALSE])
        writeBin(as.integer(t(values)), stream, size = 4L, endian = "little")
    }
}
