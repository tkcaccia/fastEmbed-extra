# Verify the plotted data and independently recompute the text-only comparison.
args <- commandArgs(TRUE)
stopifnot(length(args) == 1L)
read_data <- function(file)
    read.csv(file.path(args[1], file), stringsAsFactors = FALSE)
x <- read_data("figure6.csv")
y <- read_data("rapids-umap.csv")
a <- subset(x, series == "cuml_supplied")
stopifnot(nrow(a) == 4L, nrow(y) == 5L, !anyDuplicated(y$receipt_sha256),
          !any(x$operation == "knn_umap"), !any(x$knn_included == "yes" &
             x$operation == "umap", na.rm = TRUE))
b <- y[match(a$receipt_sha256, y$receipt_sha256), ]
for (k in intersect(names(a), names(b)))
    stopifnot(identical(a[[k]], b[[k]]))
stopifnot(all(a$fit_gpus == 1L), all(a$cards == 1L),
          all(a$knn_included == "no"), all(a$figure_location=="umap_one_gpu"),
          all(abs(a$time_s-a$graph_load_s-a$start_load_s-a$fit_only_s)<1e-7),
          identical(sort(a$graph_build_gpus), c(1L, 2L, 4L, 8L)))
w <- subset(y, series == "cuml_integrated")
s <- subset(a, graph_build_gpus == 8)
k <- subset(x, operation == "knn" & series == "rapids" & cards == 8)
stopifnot(nrow(w) == 1L, w$cards == 8L, w$knn_included == "yes",
          nrow(k)==1L, nrow(s)==1L, w$figure_location=="text_only",
          all(y$status=="pass"), length(unique(y$start_sha256))==1L,
          all(y$umap_epochs==200), all(y$knn_k==30),
          k$status=="pass", all(x$operation %in% c("knn","umap","tsne")))
total <- k$time_s + s$time_s
saved <- total - w$time_s
pct <- saved / total * 100
stopifnot(round(total,2)==1424.59,round(w$time_s,2)==1382.39,
          round(saved,2)==42.2,round(pct,2)==2.96,
          round(max(s$peak_total_vram_gib,k$peak_total_vram_gib),2)==70.73,
          round(w$peak_total_vram_gib,2)==241.79)
q <- subset(x, figure_location=="scaling_curves")
stopifnot(nrow(q)==28L, all(q$status=="pass"),
          all(q$recall_at_30[q$operation=="knn"]>.99),
          all(q$held_out_recall[q$operation=="knn"]>.99))
# Each storage route and RAPIDS operation has four explicit GPU counts.
cards <- c(1L, 2L, 4L, 8L)
standard <- subset(x, series != "cuml_supplied")
stopifnot(nrow(x) == 40L, nrow(standard) == 36L,
          setequal(standard$series, c("resident", "file-backed", "rapids")),
          setequal(standard$cards, cards),
          all(with(standard, table(operation, series, cards)) == 1L))
metrics <- c("time_s", "peak_ram_gib", "peak_total_vram_gib",
             "peak_card_vram_gib")
good <- x$status == "pass"
stopifnot(all(is.na(x[!good, metrics])), sum(good) == 32L,
          all(is.finite(as.matrix(x[good, metrics]))),
          all(as.matrix(x[good, metrics]) > 0),
          all(x$peak_card_vram_gib[good] <= x$peak_total_vram_gib[good]))
missing <- subset(x, figure_location == "no_corresponding_fit")
stopifnot(nrow(missing) == 6L, all(missing$cards > 1L),
          all(missing$series == "rapids"),
          all(missing$status == ifelse(missing$operation == "tsne",
              "no_multigpu_tsne_fit", "no_multigpu_supplied_knn_fit")))
for (g in split(q, interaction(q$operation, q$series, drop = TRUE))) {
    stopifnot(identical(sort(g$cards), cards),
              all(abs(g$speedup_vs_1 - g$time_s[g$cards == 1L] /
                      g$time_s) < 1e-8))
}

# The two UMAP routes used different protocols. Preserve that distinction.
suite <- subset(q, series != "rapids")
emb <- subset(suite, operation != "knn")
t <- subset(emb, operation == "tsne")
u <- subset(emb, operation == "umap")
stopifnot(nrow(suite) == 24L, all(suite$knn_k == 30L),
          all(suite$series == suite$storage),
          all(emb$knn_included == "no"), all(emb$fit_gpus == emb$cards),
          all(grepl("^[0-9a-f]{64}$", emb$layout_sha256)),
          length(unique(emb$graph_sha256)) == 1L,
          all(grepl("^[0-9a-f]{64}$", emb$graph_sha256)),
          all(t$initialization == "native_pca"),
          all(t$tsne_perplexity == 30L), all(t$tsne_iterations == 750L),
          all(u$initialization == "native_spectral"),
          all(u$umap_epochs == 200L), all(u$umap_negatives == 5L),
          all(u$spectral_steps == ifelse(u$series == "resident", 25, 50)),
          all(u$umap_min_dist == ifelse(u$series == "resident", 0.01, 0.1)))

# Selected queries search the entire layout. Counts have different references
# and denominators from the within-panel preservation scores.
file_emb <- subset(emb, series == "file-backed")
stopifnot(all(emb$exact128_links %in% 0:(128L * 30L)),
          all(file_emb$saved_graph_links_2000 %in% 0:(2000L * 30L)),
          all(is.na(emb$saved_graph_links_2000[emb$series == "resident"])))
for (group in split(file_emb, file_emb$layout_sha256))
    stopifnot(length(unique(group$exact128_links)) == 1L,
              length(unique(group$saved_graph_links_2000)) == 1L)

# The two package trees for each build refer to a single benchmark lock.
locks <- read_data("source-locks.csv")
cohort <- ifelse(suite$series == "file-backed", "file-backed",
                 paste0("resident-", suite$operation))
stopifnot(nrow(locks) == 8L, setequal(locks$cohort, cohort),
          setequal(locks$package, c("faissR", "fastEmbedR")),
          all(with(locks, table(cohort, package)) == 1L),
          all(grepl("^[0-9a-f]{40}$", locks$tested_tree)),
          all(grepl("^[0-9a-f]{64}$", locks$source_sha256)))
for (pkg in unique(locks$package)) {
    ref <- locks[locks$package == pkg, ]
    stopifnot(all(suite$source_sha256 == ref$source_sha256[
                  match(cohort, ref$cohort)]))
}

# Device maxima need not occur simultaneously. The observed total lies
# between the largest individual peak and the sum of those peaks.
devices <- read_data("file-backed-devices.csv")
quality <- read_data("file-backed-quality.csv")
fb <- subset(suite, series == "file-backed")
stopifnot(nrow(devices) == sum(fb$cards), nrow(quality) == 24L)
for (i in seq_len(nrow(fb))) {
    p <- fb[i, ]
    z <- subset(devices, cards == p$cards & operation == p$operation)
    stopifnot(identical(sort(z$gpu_index_zero_based), seq_len(p$cards) - 1L),
              max(z$peak_vram_gib) == p$peak_card_vram_gib,
              sum(z$peak_vram_gib) >= p$peak_total_vram_gib)
    if (p$operation == "knn") next
    v <- subset(quality, cards == p$cards & operation == p$operation)
    stopifnot(identical(sort(v$neighbors), c(10L, 30L, 100L)))
    for (name in c("trustworthiness", "continuity", "preservation")) {
        stopifnot(all(v[[name]] >= 0 & v[[name]] <= 1),
                  v[[name]][v$neighbors == 30L] == p[[paste0(name, "_at_30")]])
    }
}

failures <- read_data("failed-attempts.csv")
stopifnot(nrow(failures)==2L, setequal(failures$method,c("tsne","umap")))
for (m in failures$method) {
    h <- subset(x, operation==m & figure_location=="failure_label")
    stopifnot(nrow(h)==1, h$status==failures$status[failures$method==m],
              is.na(h$time_s))
}
cat("Verified 28 scaling points, 4 single-GPU cuML fits and 2 failures.\n")
cat(sprintf("Text only: %.6f + %.6f = %.6f s vs %.6f s (%.4f%%).\n",
    k$time_s, s$time_s, total, w$time_s, pct))
