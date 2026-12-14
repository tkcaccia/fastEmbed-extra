args <- commandArgs(TRUE)
stopifnot(length(args) == 6L)
mode <- args[[1L]]
input <- normalizePath(args[[2L]])
output <- normalizePath(args[[3L]])
ram <- as.double(args[[4L]])
vram <- as.double(args[[5L]])
uuid <- args[[6L]]
rows <- 1e9
rank <- 30L
stopifnot(mode %in% c("pilot", "plan", "full"),
    is.finite(ram), ram >= 240e9, ram <= 256e9,
    identical(vram, 76 * 1024^3), nzchar(uuid),
    identical(Sys.getenv("CUDA_VISIBLE_DEVICES"), uuid),
    identical(Sys.getenv("FASTEMBEDR_TSNE_FFT_GRID"), "1024"))
ns <- asNamespace("fastEmbedR")
stopifnot(ns$massive_cuda_device_count_cpp() == 1L,
    identical(tolower(as.character(ns$massive_cuda_device_uuids(0L))),
        tolower(uuid)))
ids <- file.path(input, "graph.indices.u32")
start <- file.path(input, "start.f32")
stopifnot(file.size(ids) == rows * rank * 4, file.size(start) == rows * 8)
graph <- ns$massive_tsne_direct_ids(ids, rows, rank, rank, "uint32")
init <- ns$massive_matrix(start, rows, 2L, format = "f32")
stopifnot(identical(graph$storage, "tsne_compact_ids"),
    identical(graph$index_dtype, "uint32"),
    is.null(graph$neighbor_corrections), is.null(graph$neighbor_repair),
    graph$n_edges == rows * rank)
options(fastEmbedR.experimental_cuda_tsne_id_prefetch = FALSE)
early <- if (mode == "pilot") 4L else 250L
normal <- if (mode == "pilot") 0L else 500L
controls <- list(graph = graph, init = init,
    output = file.path(output, "layout.f32"), backend = "cuda",
    early_exaggeration_iter = early, n_iter = normal,
    max_step_norm = 5, learning_rate = "auto",
    memory_limit = list(ram = ram, vram = vram), n.cores = 8L,
    devices = 0L, graph_access = "auto")
plan <- do.call(ns$massive_tsne_optimize_plan, list(graph = graph,
    init = init, output = controls$output, early_iter = early,
    normal_iter = normal, early_exag = 12, exag = 1,
    learning_rate = "auto", momentum = .8, final_momentum = .8,
    min_gain = .01, max_step = 5, memory_limit = controls$memory_limit,
    backend = "cuda", n.cores = 8L, devices = 0L, graph_access = "auto"))
message("Planned ", plan$graph_access, " graph access with ",
        format(ns$massive_auto_memory_limit(controls$memory_limit), scientific = FALSE),
        " usable RAM bytes.")
stopifnot(identical(plan$source_paths, c(ids, start)),
    identical(plan$graph_access, "mmap"),
    plan$fft_grid_size == 1024L, plan$peak_ram <= ram,
    plan$peak_vram <= vram)
if (mode == "plan") quit(save = "no", status = 0L)
message("Starting fresh CUDA t-SNE with ", early, " + ", normal, " iterations.")
fit <- do.call(ns$massive_tsne_optimize, c(controls,
    list(checkpoint = FALSE, resume = FALSE)))
values <- fit$resources
params <- fit$parameters
stopifnot(identical(fit$backend, "native_cuda_fft_compact_knn_ids"),
    identical(tolower(as.character(fit$gpu_identity)), tolower(uuid)),
    identical(fit$gpu_devices, 0L),
    identical(fit$mode, "out_of_core_graph"), fit$fft_grid_size == 1024L,
    params$early_exaggeration_iter == early, params$n_iter == normal,
    params$resumed_from_iteration == 0L,
    identical(values$graph_feeder, "compact_ids_device_and_host"),
    identical(values$graph_access, "mmap"), !isTRUE(values$neighbor_corrections_applied),
    sum(values$per_device_attraction_edges) == rows * rank * (early + normal),
    sum(values$per_device_expected_edges) == rows * rank * (early + normal),
    file.size(controls$output) == rows * 8,
    !file.exists(paste0(controls$output, ".part")))
receipt <- list(backend = fit$backend, gpu_uuid = uuid, rows = rows,
    rank = rank, dimensions = 2L, early = early, ordinary = normal,
    resumed = params$resumed_from_iteration,
    edges = sum(values$per_device_attraction_edges),
    expected_edges = sum(values$per_device_expected_edges),
    graph_access = values$graph_access,
    corrections_applied = isTRUE(values$neighbor_corrections_applied),
    cached_rows = values$compact_cached_rows, layout_bytes = file.size(controls$output),
    native_seconds = fit$elapsed_seconds_current_call,
    layout_write_seconds = fit$stage_seconds[["output_write"]],
    stages = fit$stage_seconds, resources = values, max_step_norm = 5)
jsonlite::write_json(receipt, file.path(output, "fit.json"),
    auto_unbox = TRUE, digits = NA, na = "null", null = "null")
