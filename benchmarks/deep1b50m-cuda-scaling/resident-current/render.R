# Resident Deep1B 50M, Figure 6. Base R, no fitting or receipt recovery.
# Rscript render.R results.csv figure6.pdf
# Rscript render.R two-card.csv figure6.pdf pair
# Rscript render.R supplied.csv historical.pdf historical
#
# CSV columns, one row per implementation, allocation and operation (12 or 24)
#   hardware        rtx-pro-6000
#   implementation  native (faissR, fastEmbedR) or nvidia (cuVS, cuML)
#   allocation      1, 2, 4 or 8 allocated cards, not active optimizer GPUs
#   operation       knn, tsne or umap (fuzzy)
#   cohort          current or historical, fixed throughout the file
#   run_date        YYYY-MM-DD, one study date for all allocations
#   initialization  none for KNN, pca_included for t-SNE, native_included
#                   for UMAP. Both embeddings exclude KNN. The historical
#                   study of 2026-12-11 used supplied starts for both.
#   status          pass only for a verified complete operation (750 t-SNE
#                   iterations, 200 UMAP epochs). cuML t-SNE on one card can
#                   report cuda_capacity. Its other cells are unsupported.
#                   With supplied KNN the current cuML UMAP cells for 2, 4
#                   and 8 allocated GPUs are single_gpu_only, not repeated
#                   measurements of the same one-GPU optimizer.
#   time_s          measured elapsed seconds, including initialization in
#                   the current fit. Never add a separate PCA measurement.
#   peak_ram_gib    sampled peak worker RSS in GiB for current fits,
#                   peak process-group RSS in GiB for historical fits
#   peak_total_vram_gib   peak simultaneous sum across devices in GiB
#   peak_card_vram_gib    highest reading on a single GPU in GiB
#
# The nonfinite_layout status records a rejected one-GPU cuML UMAP fit.
# Leave all four metrics blank for non-fits. For the historical native
# one-card t-SNE only, use excluded_partial with blank metrics or retain
# the archive's terminal_evidence column. This cell is never plotted.
# If present, terminal_evidence must confirm each completed fit. Extra
# columns are retained. The upstream audit must verify the source commits,
# inputs, timings and memory measurements before assigning pass.

operations <- c(knn = "KNN", tsne = "t-SNE", umap = "Fuzzy UMAP")
metrics <- list(time_s = "Time (s)",
    peak_ram_gib = c("Peak host", "RAM (GiB)"),
    peak_total_vram_gib = c("Peak total", "VRAM (GiB)"),
    peak_card_vram_gib = c("Peak VRAM", "per GPU (GiB)"))
colours <- c(native = "#005387", nvidia = "#8D406B")
cards <- c(1L, 2L, 4L, 8L)

require_figure <- function(ok, message) {
    if (!isTRUE(ok)) stop(message, call. = FALSE)
}

check_cells <- function(x, historical) {
    gpu_tsne <- x$operation == "tsne" & x$implementation == "nvidia"
    partial <- historical & x$operation == "tsne" &
        x$implementation == "native" & x$allocation == 1L
    if ("terminal_evidence" %in% names(x)) {
        ignored <- partial & x$terminal_evidence %in%
            "worker_audited_partial_allocation"
        x$status[ignored] <- "excluded_partial"
        x[ignored, names(metrics)] <- NA
        accepted <- c("provider_log_replay", "provider_exit_recovery",
            "verified", "completed")
        require_figure(all(x$status != "pass" |
            x$terminal_evidence %in% accepted), "Unverified terminal evidence")
    }
    expected <- rep("pass", nrow(x))
    expected[partial] <- "excluded_partial"
    expected[gpu_tsne & x$allocation > 1L] <- "unsupported"
    if (!historical) {
        single <- x$implementation == "nvidia" & x$operation == "umap"
        expected[single & x$allocation > 1L] <- "single_gpu_only"
        if (any(x$status == "nonfinite_layout"))
            expected[single & x$allocation == 1L] <- "nonfinite_layout"
    }
    if (historical || any(x$status == "cuda_capacity")) {
        expected[gpu_tsne & x$allocation == 1L] <- "cuda_capacity"
    }
    require_figure(all(x$status == expected), "Incomplete or ineligible fit")
    passed <- x$status == "pass"
    for (key in names(metrics)) {
        require_figure(all(is.na(x[[key]][!passed])),
            "A non-fit cannot have measurements")
        v <- suppressWarnings(as.numeric(x[[key]]))
        require_figure(all(is.finite(v[passed]) & v[passed] > 0),
            paste("Missing or invalid", key))
        x[[key]] <- v
    }
    card <- x$peak_card_vram_gib[passed]
    total <- x$peak_total_vram_gib[passed]
    require_figure(all(card <= total & total <= x$allocation[passed] * card),
        "Inconsistent per-GPU and aggregate VRAM")
    x
}

read_figure6 <- function(path, cohort = "current") {
    x <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE,
        colClasses = "character", na.strings = c("", "NA"), fill = FALSE,
        strip.white = TRUE)
    required <- c("hardware", "implementation", "allocation", "operation",
        "cohort", "run_date", "initialization", "status", names(metrics))
    require_figure(!anyDuplicated(names(x)) && all(required %in% names(x)),
        "Missing or duplicated Figure 6 columns")
    pair <- identical(cohort, "pair")
    if (pair) cohort <- "current"
    allocations <- if (pair) cards[1:2] else cards
    require_figure(length(cohort) == 1L &&
        cohort %in% c("historical", "current") && all(x$cohort == cohort),
        "Specify one timing cohort. Historical results require opt-in")
    historical <- cohort == "historical"
    date <- unique(x$run_date)
    require_figure(length(date) == 1L && !is.na(date) &&
        identical(format(as.Date(date, "%Y-%m-%d")), date) &&
        (if (historical) date == "2026-12-11" else date > "2026-12-11"),
        "Invalid or mixed study dates")
    require_figure(all(x$hardware == "rtx-pro-6000") &&
        all(x$implementation %in% names(colours)) &&
        all(x$operation %in% names(operations)) &&
        all(x$allocation %in% allocations) &&
        nrow(x) == length(allocations) * length(operations) * length(colours) &&
        !anyDuplicated(x[c("implementation", "operation", "allocation")]),
        "Expected a complete RTX PRO 6000 study for the selected allocations")
    x$allocation <- as.integer(x$allocation)
    starts <- c(knn = "none", tsne = "pca_included", umap = "native_included")
    if (historical) starts[c("tsne", "umap")] <- "supplied"
    require_figure(all(x$initialization == starts[x$operation] |
        (is.na(x$initialization) & x$status != "pass")),
        "Mixed or incorrect initialization timings")
    check_cells(x, historical)
}

figure6_scale <- function(values) {
    r <- range(log10(values), finite = TRUE)
    span <- max(diff(r), 0.35)
    limits <- mean(r) + c(-0.57, 0.57) * span
    exponents <- seq(floor(limits[1]), ceiling(limits[2]))
    ticks <- sort(as.vector(outer(c(1, 2, 5), 10^exponents)))
    ticks <- ticks[log10(ticks) >= limits[1] & log10(ticks) <= limits[2]]
    if (length(ticks) < 3L) {
        ticks <- pretty(10^limits, n = 5L)
        ticks <- ticks[ticks >= 10^limits[1] & ticks <= 10^limits[2]]
    }
    if (length(ticks) > 5L) ticks <- ticks[seq(1L, length(ticks), by = 2L)]
    list(limits = limits, at = log10(ticks), labels = ticks)
}

figure6_panel <- function(x, row, column, scale) {
    key <- names(metrics)[row]
    operation <- names(operations)[column]
    plot.new()
    cards <- sort(unique(x$allocation))
    plot.window(c(0.73, length(cards) + 0.27), scale$limits,
        xaxs = "i", yaxs = "i")
    abline(h = scale$at, col = "#D8E0EA", lwd = 0.8)
    axis(1, at = seq_along(cards),
        labels = if (row == length(metrics)) cards else FALSE, tcl = -0.23,
        lwd = 0.8)
    axis(2, at = scale$at, labels = if (column == 1L) scale$labels else FALSE,
        tcl = -0.23, lwd = 0.8, las = 1)
    box(bty = "l", lwd = 0.8)
    if (row == 1L) mtext(operations[column], side = 3, line = 0.45, cex = 1)
    if (column == 1L) {
        label <- metrics[[row]]
        if (key == "peak_ram_gib" && x$cohort[1L] == "historical")
            label <- c("Peak process-group", "RSS (GiB)")
        mtext(label, side = 2, line = if (length(label) == 1L) 3.3 else
            c(3.83, 2.78), cex = 0.9)
    }
    for (i in seq_along(colours)) {
        z <- x[x$operation == operation &
            x$implementation == names(colours)[i], ]
        values <- z[[key]][match(cards, z$allocation)]
        # Historical cuML UMAP fits differ in the KNN allocation only.
        # Connecting those points would suggest optimizer scaling.
        dots <- operation == "umap" && names(colours)[i] == "nvidia"
        lines(seq_along(cards), log10(values),
            type = if (dots) "p" else "o", pch = 16,
            lwd = 1.25, lty = i, cex = 1.03, col = colours[i])
    }
}

render_figure6 <- function(path, output, cohort = "current") {
    x <- read_figure6(path, cohort)
    historical <- cohort == "historical"
    capacity <- any(x$status == "cuda_capacity")
    rapids <- if (capacity && any(x$status == "nonfinite_layout"))
        "RAPIDS cuVS (KNN)" else "RAPIDS cuVS and cuML"
    subtitle <- if (historical) {
        "11 December 2026    |    t-SNE and UMAP used supplied starts"
    } else {
        "t-SNE includes PCA    |    UMAP includes spectral initialization"
    }
    require_figure(grepl("[.]pdf$", output, ignore.case = TRUE),
        "Expected a PDF output path")
    cairo_pdf(output, width = 6.5, height = if (capacity) 7.0 else 6.8,
        pointsize = 9,
        family = "DejaVu Sans")
    on.exit(dev.off())
    par(mfrow = c(length(metrics), length(operations)),
        oma = c(if (capacity) 8.2 else 7, 4.64, 3.2, 0.3),
        mar = c(1.3, 0.65, 0.4, 0.65), mgp = c(1.5, 0.37, 0),
        cex = 1, cex.axis = 0.86, las = 0, lend = "round")
    for (row in seq_along(metrics)) {
        scale <- figure6_scale(x[[names(metrics)[row]]])
        for (column in seq_along(operations)) {
            figure6_panel(x, row, column, scale)
        }
    }
    mtext(subtitle, side = 3, outer = TRUE, line = 1.82, cex = 0.85)
    mtext("Allocated RTX PRO 6000 GPUs", side = 1, outer = TRUE,
        line = 0.75, cex = 0.96)
    par(fig = c(0, 1, 0, 1), mar = rep(0, 4), oma = rep(0, 4), new = TRUE)
    plot.new()
    par(usr = c(0, 1, 0, 1))
    legend(0.5, if (capacity) 0.102 else 0.078,
        xjust = 0.5, yjust = 0.5, bty = "n", horiz = TRUE,
        legend = c("faissR and fastEmbedR     ", rapids),
        pch = 16, pt.cex = 1.18, lty = 1:2, lwd = 1.35,
        col = colours, cex = 0.89)
    single <- if (any(x$status == "nonfinite_layout")) {
        "cuML UMAP returned nonfinite coordinates on one GPU."
    } else if (historical) {
        "With supplied KNN, cuML UMAP ran on one GPU at every allocation."
    } else {
        "With supplied KNN, cuML UMAP runs on one GPU."
    }
    text(0.5, if (capacity) 0.061 else 0.035, single,
        cex = 0.82, col = "#444444")
    if (capacity) text(0.5, 0.031, "cuML t-SNE exceeded one GPU's memory.",
        cex = 0.82, col = "#444444")
    invisible(x)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly = TRUE)
    if (!length(args) %in% 2:3) {
        stop("Usage: Rscript render.R input.csv figure.pdf [historical|pair]")
    }
    render_figure6(args[1L], args[2L],
        if (length(args) == 3L) args[3L] else "current")
}
