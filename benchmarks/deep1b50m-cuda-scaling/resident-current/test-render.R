# From resident-current, run Rscript --vanilla test-render.R.
# Rendering checks only. Temporary PDFs and CSVs never enter the results.
source("render.R", local = TRUE)

current_fixture <- function() {
    x <- expand.grid(implementation = names(colours), allocation = cards,
        operation = names(operations), stringsAsFactors = FALSE)
    x$hardware <- "rtx-pro-6000"
    x$cohort <- "current"
    x$run_date <- "2026-12-23"
    x$initialization <- c(knn = "none", tsne = "pca_included",
        umap = "native_included")[x$operation]
    x$status <- "pass"
    unavailable <- x$implementation == "nvidia" & x$operation == "tsne" &
        x$allocation > 1L
    x$status[unavailable] <- "unsupported"
    single <- x$implementation == "nvidia" & x$operation == "umap" &
        x$allocation > 1L
    x$status[single] <- "single_gpu_only"
    x$time_s <- 100 / x$allocation
    x$peak_ram_gib <- 10 + x$allocation
    x$peak_total_vram_gib <- 4 * x$allocation
    x$peak_card_vram_gib <- 4
    x[unavailable | single, names(metrics)] <- NA
    x
}

test_render <- function() {
    input <- tempfile(fileext = ".csv")
    pdf <- tempfile(fileext = ".pdf")
    on.exit(unlink(c(input, pdf)))
    check <- function(x, cohort = "current", ok = FALSE) {
        write.csv(x, input, row.names = FALSE, na = "")
        if (file.exists(pdf)) unlink(pdf)
        result <- try(render_figure6(input, pdf, cohort), silent = TRUE)
        stopifnot(inherits(result, "try-error") == !ok, file.exists(pdf) == ok)
        if (!ok) return(invisible(NULL))
        stopifnot(file.size(pdf) > 1000, rawToChar(readBin(pdf, "raw", 4)) ==
            "%PDF")
        result
    }
    current <- current_fixture()
    pair <- current[current$allocation %in% 1:2, ]
    check(pair)
    check(current, "pair")
    check(pair[-1, ], "pair")
    check(transform(pair, allocation = allocation * 2L), "pair")
    check(transform(pair, cohort = "historical"), "pair")
    pair_result <- check(pair[12:1, ], "pair", TRUE)
    stopifnot(identical(sort(unique(pair_result$allocation)), 1:2))
    result <- check(current[24:1, ], ok = TRUE)
    stopifnot(sum(result$status == "pass") == 18L,
        sum(result$status == "single_gpu_only") == 3L)
    duplicate <- current
    wrong <- duplicate$status == "single_gpu_only"
    duplicate[wrong, names(metrics)] <- 1
    check(duplicate)
    duplicate$status[wrong] <- "pass"
    check(duplicate)
    check(current[-1L, ])
    check(current[c(1:23, 23), ])
    check(transform(current, operation = replace(operation, 1, "pca")))
    check(transform(current, cohort = replace(cohort, 1, "historical")))
    check(transform(current, run_date = replace(run_date, 1, "2026-12-24")))
    check(transform(current, status = replace(status, 1, "running")))
    check(transform(current, terminal_evidence = "worker_audited_partial"))
    check(transform(current, peak_ram_gib = replace(peak_ram_gib, 1, Inf)))
    check(transform(current, time_s = replace(time_s, 1, NA)))
    check(transform(current, peak_total_vram_gib =
        replace(peak_total_vram_gib, 1, 0)))
    check(subset(current, select = -peak_card_vram_gib))
    for (bad in c(1, 5, NA)) {
        wrong <- current
        wrong$peak_card_vram_gib[1] <- bad
        check(wrong)
    }
    for (method in c("tsne", "umap")) {
        bad <- current
        bad$initialization[bad$operation == method] <- "supplied"
        check(bad)
    }
    historical <- read.csv(file.path("..", "resident-paired-20261211",
        "figure4-resident-rtx.csv"), stringsAsFactors = FALSE)
    historical <- subset(historical, operation != "pca")
    historical$run_date <- "2026-12-11"
    historical$cohort <- "historical"
    historical$initialization <- ifelse(historical$operation == "knn",
        "none", "supplied")
    check(historical)
    result <- check(historical, "historical", TRUE)
    stopifnot(sum(result$status == "pass") == 19L,
        sum(result$status == "excluded_partial") == 1L,
        all(is.na(result[result$status != "pass", names(metrics)])))
    historical$terminal_evidence <- NULL
    check(historical, "historical")
    result$terminal_evidence <- NULL
    check(result, "historical", TRUE)
    invisible(TRUE)
}

test_render()
message("Figure 6 timing, coverage, resource and PDF checks passed.")
