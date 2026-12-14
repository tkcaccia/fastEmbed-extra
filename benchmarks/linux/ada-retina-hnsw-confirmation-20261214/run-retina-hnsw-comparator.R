#!/usr/bin/env Rscript

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
state <- new.env(parent = emptyenv())
state$reference <- readRDS(Sys.getenv("FER_RETINA_RECALL_REFERENCE"))
state$calls <- 0L
stopifnot(state$reference$method == "independent_float64_blas_l2",
    state$reference$reference_rows == 44808L, state$reference$features == 50L,
    state$reference$k == 30L, length(state$reference$rows) == 512L,
    !anyDuplicated(state$reference$rows))
outfile <- Sys.getenv("FER_RETINA_RECALL_OUTPUT")
stopifnot(nzchar(outfile), !file.exists(outfile))
# A missed safety margin may return the measured graph. The hook and
# independent exact-reference audit still enforce the selected recall.
options(faissR.knn.report_recall_miss = TRUE,
    fer_retina_comparator_state = state)

suppressPackageStartupMessages(library(fastEmbedR))
trace("run_faissr_hnsw", where = asNamespace("fastEmbedR"), print = FALSE,
    exit = quote({
        recorder <- getOption("fer_retina_comparator_state")
        returned <- returnValue()
        if (is.list(returned) && !is.null(returned$indices)) {
            if (!isTRUE(returned$recall_audited) ||
                !isTRUE(returned$target_met) || returned$target_recall != 0.99 ||
                !is.finite(returned$pilot_recall) || returned$pilot_recall < 0.99)
                stop("The native HNSW pilot missed selected recall 0.99.",
                    call. = FALSE)
            capture_start <- proc.time()[["elapsed"]]
            selected <- recorder$reference$rows
            recorder$calls <- recorder$calls + 1L
            recorder$ids <- returned$indices[selected, , drop = FALSE]
            recorder$meta <- returned[c("backend_used", "pilot_row_ids",
                "m", "requested_m", "ef_search", "hnsw_rebuilt",
                "initial_pilot_recall", "initial_pilot_ef_search",
                "pilot_recall", "pilot_guard_recall", "target_recall",
                "recall_status", "build_seconds", "pilot_seconds",
                "search_seconds")]
            recorder$capture_seconds <- proc.time()[["elapsed"]] - capture_start
        }
    }))
source(file.path(dirname(script), "run_r_comparator.R"))
untrace("run_faissr_hnsw", where = asNamespace("fastEmbedR"))

reference <- state$reference
meta <- state$meta
stopifnot(state$calls == 1L, meta$backend_used == "faiss_hnsw",
    meta$target_recall == 0.99,
    meta$recall_status %in% c("pilot_exact_reference_passed",
        "pilot_exact_reference_missed_guard"),
    meta$pilot_recall >= meta$target_recall,
    meta$pilot_guard_recall >= meta$target_recall,
    identical(meta$pilot_recall >= meta$pilot_guard_recall,
        meta$recall_status == "pilot_exact_reference_passed"),
    length(meta$pilot_row_ids) == 256L, !anyDuplicated(meta$pilot_row_ids),
    length(intersect(reference$rows, meta$pilot_row_ids)) == 0L,
    identical(dim(state$ids), dim(reference$indices)),
    all(state$ids >= 1L & state$ids <= reference$reference_rows),
    all(state$ids != reference$rows),
    all(apply(state$ids, 1L, anyDuplicated) == 0L))
overlap <- vapply(seq_along(reference$rows), function(i) {
    mean(state$ids[i, ] %in% reference$indices[i, ])
}, numeric(1L))
halves <- as.numeric(tapply(overlap, reference$half, mean))
write.csv(data.frame(row = reference$rows, half = reference$half,
    recall = overlap), paste0(outfile, ".csv"), row.names = FALSE)
audit <- list(status = if (min(halves) >= 0.99) "pass" else "recall_miss",
    scope = "same_timed_public_call", independent_reference = reference$method,
    reference_rows = reference$reference_rows, query_rows = length(overlap),
    mean_recall = mean(overlap), mean_recall_by_half = halves,
    minimum_recall = min(overlap), capture_seconds = state$capture_seconds,
    native_hnsw = meta, target_recall = 0.99,
    guard_policy = "pilot_target_plus_independent_exact_halves")
jsonlite::write_json(audit, paste0(outfile, ".part"), auto_unbox = TRUE,
    pretty = TRUE, digits = NA)
stopifnot(file.rename(paste0(outfile, ".part"), outfile))
