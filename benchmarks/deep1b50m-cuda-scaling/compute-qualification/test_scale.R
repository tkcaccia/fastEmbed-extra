# Hardware-independent check of script control flow. Emits no benchmark data.
s <- parse("protocol.R")
w <- parse("scale.R")
for (is_full in c(FALSE, TRUE)) local({
    for (expr in s) {
        if (is.call(expr) && identical(expr[[1]],as.name("<-")) &&
            as.character(expr[[2]])[1] %in% c("relative","as_dbl")) eval(expr)
    }
    n <- if (is_full) 1000000L else 131075L
    g <- 4L
    k <- 30L
    ledger <- new.env()
    ledger$timed <- ledger$seen <- character()
    timed <- function(label, expr) {
        stopifnot(!label %in% ledger$timed)
        ledger$timed <- c(ledger$timed, label)
        list(value = force(expr), seconds = 0)
    }
    emit <- function(key, ...) {
        force(key)
        stopifnot(!key %in% ledger$seen)
        ledger$seen <- c(ledger$seen,key)
        invisible(list(...))
    }
    writeBin <- saveRDS <- function(...) invisible(NULL)
    graph_run <- function(...) list()
    fixture_t <- function(dev, steps) {
        m <- length(dev)
        layout <- ys * 0.8
        attr(layout, "fastEmbedR_config") <- list(
            optimizer = "cuda_resident_coordinated_nccl",
            max_iter_actual = steps,
            per_device_attraction_edges = rep(n*k/m, m),
            affinity_upload_mode = "concurrent_cuda_shards",
            probabilities = if (m == 1L) "implicit_uniform_cuda" else
                "implicit_uniform_cuda_shards",
            graph_cache = list(graph_cache_mode = "resident_uniform_ids",
                graph_cache_bytes = 4 * n * k),
            fft_ownership = "coordinator_global_fft",
            per_device_repulsion_rows = c(n, rep(0, m - 1L)))
        layout
    }
    fixture_u <- function(method, dev, steps) {
        m <- length(dev)
        layout <- yu * 0.9
        attr(layout, "fastEmbedR_config") <- list(
            optimizer = if (m > 1L) "cuda_resident_umap_coordinated_nccl"
                else "cuda_resident_umap_coordinated",
            n_epochs = steps, init_backend = "external", min_dist = 0.1,
            learning_rate = 1, negative_sample_rate = 5L, repulsion_strength = 1,
            graph_cache = list(graph_cache_mode = "retained_device_csr"),
            graph_build = list(membership_rows_solved = n,
                membership_parameters_reused = TRUE),
            per_device_edge_visits = rep(n*k/m, m))
        layout
    }
    for (expr in w[-1L]) {
        text <- paste(deparse(expr), collapse = " ")
        if (startsWith(text, "if (full) {")) next
        if (startsWith(text, "t_fit <-")) t_fit <- fixture_t
        else if (startsWith(text, "u_fit <-")) u_fit <- fixture_u
        else eval(expr)
    }
    stopifnot(!length(failures), length(ledger$timed) == if (full) 18L else 12L)
    cat("Distinct receipts, checks and expected fit counts verified", full, "\n")
})
