# Prepare the original KNN for a saved-input embedding benchmark.
prepare_embedding_neighbors <- function(data, nn, method, memory_limit,
        n.cores) {
    if (!is.character(method) || length(method) != 1L ||
        !method %in% c("tsne", "umap"))
        stop("Choose tsne or umap for neighbor preparation.", call. = FALSE)
    slots <- if (method == "tsne") 2L else 1L
    if (is.null(data)) stop(
        "Neighbor preparation needs the original feature data.", call. = FALSE)
    file <- inherits(nn, "fastEmbedR_massive_graph")
    if (!is.list(nn) || !is.null(nn[["packed_graph"]]) ||
        !is.null(nn[["neighbor_corrections"]]) ||
        !is.null(nn[["neighbor_repair"]]) ||
        !is.null(attr(nn, "neighbor_repair", exact = TRUE)) ||
        (file && !identical(nn$storage, "fixed_knn")) ||
        (!file && !all(c("indices", "distances") %in% names(nn)))) stop(
        "Neighbor preparation needs the original KNN graph and distances.",
        call. = FALSE)

    start <- proc.time()[["elapsed"]]
    graph <- tryCatch(fastEmbedR::repair_embedding_neighbors(data, nn,
        slots = slots, memory_limit = memory_limit, n.cores = n.cores),
        faissr_duplicate_repair_insufficient_anchors = function(e) NULL)
    seconds <- proc.time()[["elapsed"]] - start

    if (is.null(graph)) {
        audit <- list(method = method, slots = slots, changed_rows = 0L,
            status = "insufficient_distinct_anchors", metadata = NULL)
        return(list(graph = nn, audit = audit, seconds = seconds))
    }
    if (file && (!identical(graph$indices_path, nn$indices_path) ||
        !identical(graph$values_path, nn$values_path) ||
        !identical(graph$k, nn$k))) stop(
        "Prepared graph must retain the original files and neighbor count.",
        call. = FALSE)
    metadata <- graph$neighbor_repair
    changed <- metadata$changed_rows
    if (!is.list(metadata) || !identical(metadata$slots, slots) ||
        length(changed) != 1L || !is.finite(changed) || changed < 0 ||
        changed != floor(changed) || !is.null(metadata$skip_reason) ||
        (file && changed > 0L &&
            length(graph$neighbor_corrections$rows) != changed)) stop(
        "The package did not record valid neighbor preparation.",
        call. = FALSE)
    audit <- list(method = method, slots = slots, changed_rows = changed,
        status = if (changed > 0) "applied" else "no_eligible_rows",
        metadata = metadata)
    list(graph = graph, audit = audit, seconds = seconds)
}

# Pass the repair metadata recorded by the actual fitted embedding.
check_embedding_neighbors <- function(audit, metadata) {
    status <- if (is.list(audit)) audit$status else NULL
    if (identical(status, "insufficient_distinct_anchors")) {
        if (identical(audit$changed_rows, 0L) && is.null(audit$metadata) &&
            is.null(metadata)) return(invisible(TRUE))
    } else if (length(status) == 1L &&
        status %in% c("applied", "no_eligible_rows") &&
        is.list(audit$metadata) && identical(audit$metadata, metadata) &&
        identical(audit$changed_rows, metadata$changed_rows) &&
        isTRUE((audit$changed_rows > 0) == (status == "applied"))) {
        return(invisible(TRUE))
    }
    stop("The fit did not record the prepared neighbor graph.",
        call. = FALSE)
}
