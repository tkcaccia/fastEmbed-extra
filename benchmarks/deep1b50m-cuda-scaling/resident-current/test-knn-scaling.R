# CPU-only tests of the four dispatch plans and the five recall panels.
Sys.setenv(CUDA_VISIBLE_DEVICES = "")
Sys.unsetenv("FAISSR_CUVS_CAGRA_NN_DESCENT_NITER")
source("resident-common.R")
source("knn-scaling.R")
reject <- function(x) stopifnot(inherits(try(force(x), silent = TRUE), "try-error"))
q <- seq_len(1152L)
gold <- outer(q, seq_len(30L), "+")
ref <- scaling_recall(gold, gold)
stopifnot(ref$passed, ref$hits$combined == 34560L, ref$hits$heldout == 1920L)
bad <- gold
bad[2L, 1:20] <- 2001:2020
penalty <- scaling_recall(bad, gold)
stopifnot(!penalty$passed, penalty$hits$heldout == 1900L, penalty$recall$combined > .99)
bad[2L, 1L] <- bad[2L, 2L]
reject(scaling_recall(bad, gold))
independent <- gold
independent[129L, ] <- 2101:2130
stopifnot(!scaling_recall(independent, gold)$passed)
s <- list(owner_remote_queue_policy = "merged_block_pilot_v2",
          owner_pilot = list(sampled_rows = 3001:3020),
          owner_attempts = list(list(frozen_graph_check = list(row_ids = 4001:4064))))
scaling_checks(s, q)
reject(scaling_checks(s, 3001L))
reject(scaling_checks(s, 4064L))
reject(scaling_checks(list(), q))
s$retry_pilot <- list(sampled_rows = 5011L)
s$owner_attempts[[2]] <- s$owner_attempts[[1]]
scaling_checks(s, q)
reject(scaling_checks(s, 5011L))
x <- structure(matrix(0, 128L, 96L), class = "float32")
.knn_current_call <- function(x, k, metric, backend, n.cores, storage,
                              target_recall, devices) {
    stopifnot(identical(devices, seq_len(cards) - 1L), k == 30L,
              target_recall == .99, identical(backend, "cuda"), metric == "euclidean",
              n.cores == 8L, storage == "resident", is.null(getOption("faissR.cuvs_itopk_size")),
              identical(getOption("faissR.cuvs_cagra_distribution"), "auto"))
    n <- nrow(x)
    one <- cards == 1L
    mode <- if (cards == 2L) "sharded" else "hybrid"
    groups <- cards %/% 2L
    list(backend_used = if (one) "cuda_cuvs_cagra" else "cuda_cuvs_multi_cagra",
         knn_provider = "faissR", result_residency = "host", exclude_self = TRUE,
         index_base = 1L, metric = "euclidean", full_host_input_copy = FALSE,
         input_bytes = 4*n*96, output_bytes = 8*n*30, target_recall = .99,
         cagra_settings = list(builder = "nn_descent", width = 4L, queue = 384L,
             graph_degree = 32L, intermediate_degree = 64L, batch_rows = if (one) 512L else 4096L),
         input_layout = "column_major", input_type = "float32", device_ids = devices,
         nn_descent_niter = if (one) 20L else 8L, devices = devices, distribution = mode,
         distribution_plan = list(requested = "auto", selected = mode,
             query_groups = groups, reference_shards = 2L), index_build_count = 2L,
         shard_rows = rep(n/2, cards), replication_bytes = 4*n*128*(groups - 1),
         build_timing = list(builder_final_iteration_limits = c(8, 8)),
         search_timing = list(device_query_rows = rep(n*2/cards, cards)))
}
options(faissR.cuvs_itopk_size = 999L)
for (cards in c(1L, 2L, 4L, 8L)) {
    devices <- seq_len(cards) - 1L
    out <- scaling_call(x, devices)
    stopifnot(identical(out$config$devices, devices),
              identical(getOption("faissR.cuvs_itopk_size"), 999L))
}
Sys.setenv(FAISSR_CUVS_CAGRA_NN_DESCENT_NITER = "20")
reject(scaling_call(x, devices))
cat("PASS: 1/2/4/8 device selection, scope, pilot exclusions and recall checks\n")
