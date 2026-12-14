#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || length(args) > 2L) {
    stop("Usage: Rscript --vanilla benchmarks/worked-example-flow18/code.R ",
        "OUTPUT_DIR [DOWNLOAD_CACHE]", call. = FALSE)
}
out <- args[[1L]]
cache_dir <- if (length(args) == 2L) args[[2L]] else tempdir()
if (file.exists(out) || !dir.create(out, recursive = TRUE)) {
    stop("Choose an output directory that does not yet exist.", call. = FALSE)
}
source("benchmarks/worked-example-flow18/fit-example.R")

as_coordinates <- function(layout) {
    coords <- if (inherits(layout, "float32")) float::dbl(layout) else layout
    stopifnot(identical(dim(coords), c(8000L, 2L)), all(is.finite(coords)))
    coords
}
fit_config <- list(
    tsne = attr(y_t, "fastEmbedR_config"),
    umap = attr(y_u, "fastEmbedR_config"))
stopifnot(identical(fit_config$tsne$max_iter_actual, 750L),
    identical(fit_config$umap$n_epochs, 500L),
    identical(fit_config$tsne$backend, "cpu"),
    identical(fit_config$umap$backend, "cpu"))
layouts <- list("t-SNE" = as_coordinates(y_t), "Fuzzy UMAP" = as_coordinates(y_u))
evaluate <- function(name, coords, config) {
    score <- fastEmbedR::evaluate_embedding(x, coords, k = 30L,
        sample_size_for_global_metrics = 1000L,
        sample_size_for_local_metrics = 1000L, seed = 42L, n.cores = 1L,
        backend = "cpu")
    stopifnot(score$local_sample_size == 1000L,
        score$rank_metric_backend == "cpu_exact",
        all(is.finite(c(score$trustworthiness, score$knn_preservation))))
    data.frame(Method = name, Rows = nrow(coords), Dimensions = ncol(coords),
        Backend = config$backend, Trustworthiness = score$trustworthiness,
        Preservation = score$knn_preservation, check.names = FALSE)
}
outcomes <- do.call(rbind, Map(evaluate, names(layouts), layouts, fit_config))
utils::write.csv(outcomes, file.path(out, "fit-summary.csv"), row.names = FALSE)
example_output <- c(
    sprintf("%-10s %5s %4s %7s %15s %12s",
        "Method", "Rows", "Dims", "Backend", "Trustworthiness", "Preservation"),
    sprintf("%-10s %5d %4d %7s %15.3f %12.3f", outcomes$Method,
        outcomes$Rows, outcomes$Dimensions, outcomes$Backend,
        outcomes$Trustworthiness, outcomes$Preservation))
writeLines(example_output, file.path(out, "example-output.txt"))
writeLines(example_output)

draw_layouts <- function() {
    palette <- grDevices::hcl.colors(96L, "Viridis")
    bounds <- range(marker)
    point_col <- palette[cut(marker, breaks = seq(bounds[1], bounds[2],
        length.out = length(palette) + 1L), include.lowest = TRUE)]
    graphics::layout(matrix(1:3, nrow = 1L), widths = c(1, 1, 0.32))
    graphics::par(mar = c(2.8, 2.9, 2, 0.7), cex.main = 0.95, mgp = c(1.65, 0.5, 0))
    for (name in names(layouts)) {
        coords <- layouts[[name]]
        graphics::plot(coords[, 1L], coords[, 2L], asp = 1,
            xlab = "Coordinate 1", ylab = "Coordinate 2",
            main = name, pch = 16, cex = 0.30, col = point_col)
    }
    graphics::par(mar = c(2.8, 0.3, 2, 3.5))
    graphics::plot.new()
    graphics::plot.window(xlim = c(0, 1), ylim = bounds, yaxs = "i")
    y <- seq(bounds[1], bounds[2], length.out = length(palette) + 1L)
    graphics::rect(0.15, head(y, -1L), 0.85, tail(y, -1L), col = palette,
        border = NA)
    graphics::axis(4, pos = 0.85, las = 1, cex.axis = 0.8)
    graphics::mtext("CD4 intensity", side = 4, line = 2.4, cex = 0.8)
}
grDevices::pdf(file.path(out, "flow18-embeddings.pdf"), width = 6.6, height = 3.3,
    useDingbats = FALSE, title = "flow18 t-SNE and fuzzy UMAP")
draw_layouts()
invisible(grDevices::dev.off())
grDevices::png(file.path(out, "flow18-embeddings.png"),
    width = 1584, height = 792, res = 240)
draw_layouts()
invisible(grDevices::dev.off())

writeLines(c(
    sprintf("Input CSV MD5 %s", unname(tools::md5sum(csv))),
    "Selection: as.integer(seq.int(1L, 1000021L, length.out = 8000L))",
    capture.output(str(fit_config)), "",
    capture.output(sessionInfo())), file.path(out, "session-info.txt"))
