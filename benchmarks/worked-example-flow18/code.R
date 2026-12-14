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

# Match each plotted row to its original gate after the fits are complete.
class_key <- flow$classes
class_key$n <- tabulate(flow$label_id, nrow(class_key))
class_key$color <- c("#69666D", "#DC267F", "#AA0DFE", "#3283FE",
    "#FEAF16", "#B00068", "#067D76", "#416928", "#8FA300", "#F6222E",
    "#276174", "#CE71A2", "#85660D", "#C4451C", "#1C8356", "#3C2C6A")
utils::write.csv(class_key, file.path(out, "class-key.csv"), row.names = FALSE)

draw_layouts <- function() {
    # Draw the most common classes first so rare classes stay visible.
    points <- order(-class_key$n[flow$label_id])
    point_col <- class_key$color[flow$label_id[points]]
    panels <- matrix(c(1L, 2L, 3L, 3L), nrow = 2L, byrow = TRUE)
    graphics::layout(panels, heights = c(3.15, 1.4))
    graphics::par(mar = c(2.7, 2.9, 1.9, 0.5), cex.main = 0.95,
        mgp = c(1.6, 0.5, 0))
    for (name in names(layouts)) {
        coords <- layouts[[name]][points, , drop = FALSE]
        graphics::plot(coords[, 1L], coords[, 2L], asp = 1,
            xlab = "Coordinate 1", ylab = "Coordinate 2",
            main = name, pch = 16, cex = 0.36, col = point_col)
    }
    graphics::par(mar = rep(0, 4))
    graphics::plot.new()
    graphics::legend("center", legend = class_key$label,
        col = class_key$color, pch = 16, pt.cex = 1.15,
        title = "Expert-gated class", ncol = 2L, bty = "n",
        cex = 0.76, y.intersp = 0.94)
}
grDevices::pdf(file.path(out, "flow18-embeddings.pdf"), width = 6.6, height = 4.55,
    useDingbats = FALSE, title = "flow18 t-SNE and fuzzy UMAP by expert-gated class")
draw_layouts()
invisible(grDevices::dev.off())
grDevices::png(file.path(out, "flow18-embeddings.png"),
    width = 1584, height = 1092, res = 240)
draw_layouts()
invisible(grDevices::dev.off())

writeLines(c(
    "Input release: https://doi.org/10.6084/m9.figshare.9927986.v2",
    "Annotated FCS MD5: ce53f2d3759ced37595b21c9130396a5",
    "Class dictionary MD5: 4e4ae60b6bd89eb68c6eaef666c09c0e",
    "Selection: as.integer(seq.int(1L, 1000021L, length.out = 8000L))",
    capture.output(str(fit_config)), "",
    capture.output(sessionInfo())), file.path(out, "session-info.txt"))
