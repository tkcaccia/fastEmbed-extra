# Scoped one-GPU benchmark admission for the existing wide CUDA path.
build_prepared_umap_graph <- function(knn, cfg, graph_mode, allow_wide = FALSE, 
    cuda_fit = NULL) {
    graph <- umap_build_csr_graph(knn$indices, knn$distances, as.integer(knn$col_start), 
        as.integer(knn$n_neighbors), as.integer(knn$n_neighbors), as.integer(cfg$n_threads), 
        graph_mode = graph_mode, allow_wide = cfg$backend %in% c("cpu", "metal", 
            "cuda") || isTRUE(allow_wide), compact_metal = cfg$backend == "metal", 
        cuda_fit = cuda_fit)
    cfg$graph_prep_backend <- paste0("cpu_", graph_mode, "_csr")
    cfg$graph_storage <- cfg$graph_prep_backend
    cfg$graph_nnz <- as.double(graph$nnz)
    cfg$graph_offset_dtype <- graph$offset_dtype
    cfg$csr_offset_dtype <- graph$offset_dtype
    cfg$graph_max_weight <- as.numeric(graph$max_weight)
    cfg$graph_cuda_like_width <- graph$cuda_like_width
    cfg$graph_builder <- graph$graph_builder
    cfg$prepared <- TRUE
    cfg$prepared_reuse <- "csr_graph_epochs_per_sample"
    list(graph = graph, config = cfg)
}

prepare_cuda_umap_knn_with_init <- function(indices, initialization, n.cores, devices, 
    graph_mode = c("fuzzy", "binary")) {
    backend <- resolve_embedding_backend("cuda")
    if (backend != "cuda" || !isTRUE(massive_nccl_available_cpp())) 
        stop("Coordinated resident UMAP requires CUDA and NCCL.", call. = FALSE)
    graph_mode <- match.arg(graph_mode)
    source <- knn_input_source(indices, NULL, "indices")
    knn <- coerce_knn_input(indices)
    rows <- nrow(knn$indices)
    dimensions <- validate_n_components(ncol(initialization))
    if (!dimensions %in% c(2, 3)) 
        stop("Coordinated resident UMAP supports 2D or 3D.", call. = FALSE)
    initialization <- validate_reusable_umap_init(initialization, rows, dimensions)
    devices <- massive_validate_devices(devices, backend, rows)
    cuda_fit <- NULL
    if (graph_mode == "fuzzy" && !isTRUE(source$gpu_resident) && is.integer(source$indices) && 
        is_float32_matrix(source$distances) && is_float32_matrix(knn$distances) && 
        umap_csr_needs_wide(rows, knn$n_neighbors)) {
        input <- 8 * as.double(rows) * ncol(knn$indices)
        if (isTRUE(knn$materialized)) {
            input <- input + 8 * as.double(rows) * ncol(source$indices)
        }
        cuda_fit <- list(input_bytes = input, dimensions = dimensions, devices = length(devices))
    }
    prepared <- assemble_prepared_umap(knn, backend, n.cores, graph_mode, allow_wide = TRUE, 
        cuda_fit = cuda_fit)
    prepared$initialization <- initialization
    prepared$initialization_parameters <- list(init_backend = "external")
    prepared
}

assemble_prepared_umap <- function(knn, backend, n.cores, graph_mode, allow_wide, 
    cuda_fit = NULL) {
    cfg <- prepare_umap_configuration(knn, backend, n.cores, graph_mode)
    built <- build_prepared_umap_graph(knn, cfg, graph_mode, allow_wide = allow_wide, 
        cuda_fit = cuda_fit)
    out <- list(knn = knn, graph = built$graph, config = built$config)
    class(out) <- c("fastEmbedR_umap_prepared", "list")
    out
}

umap_check_resident_csr_capacity <- function(rows, width, memory_limit = fastembedr_memory_option(), 
    available = massive_available_ram_bytes(), n_threads = 1, allow_wide = FALSE, 
    distance_bytes = 4, compact = FALSE, cuda_fit = NULL) {
    if (!is.finite(rows) || !is.finite(width) || rows < 2 || width < 1 || (!allow_wide && 
        umap_csr_needs_wide(rows, width))) 
        stop("Resident UMAP CSR may exceed signed 32-bit offsets; ", "use a file-backed full graph with bounded reads.", 
            call. = FALSE)
    budget <- massive_memory_bytes(memory_limit)
    stages <- if (is.null(cuda_fit)) {
        umap_resident_csr_stage_bytes(rows, width, n_threads, distance_bytes, compact)
    }
    else {
        stopifnot(allow_wide, distance_bytes == 4, !compact, umap_csr_needs_wide(rows, 
            width))
        umap_cuda_initialized_csr_bytes(rows, width, n_threads, cuda_fit)
    }
    estimate <- stages$peak_ram_estimate_bytes
    if (!is.finite(available) || available <= 0 || !is.finite(estimate) || estimate > 
        0.7 * min(budget, available)) 
        stop("Resident UMAP graph construction exceeds the RAM budget; ", "increase options(memory_limit=...) only when RAM permits, ", 
            "or use a file-backed graph.", call. = FALSE)
    invisible(stages)
}

umap_cuda_initialized_csr_bytes <- function(rows, width, n_threads, fit) {
    directed <- as.double(rows) * width
    symmetric <- 2 * directed
    offsets <- 8 * (as.double(rows) + 1)
    counts <- 4 * as.double(rows)
    coordinates <- as.double(rows) * fit$dimensions
    input <- fit$input_bytes + 8 * coordinates
    row_scratch <- 16 * as.double(width) * n_threads
    stages <- c(directed_build = input + 12 * directed + 3 * offsets + 3 * counts + 
        row_scratch, reverse_build = input + 16 * directed + 3 * offsets + counts + 
        8 * as.double(rows) * (n_threads + 1), r_export = input + 16 * directed + 
        8 * symmetric + 4 * offsets + counts, coordinated_optimizer = input + 8 * 
        symmetric + offsets + 24 * coordinates + 48 * min(1e+06, symmetric) * fit$devices)
    list(stages = stages, max_edges = symmetric, offset_bytes = offsets, offset_dtype = "uint64", 
        peak_ram_estimate_bytes = max(stages) + 256 * 1024^2)
}

umap_build_csr_graph <- function(indices, distances, col_start, n_cols, edge_budget, 
    n_threads, graph_mode = c("fuzzy", "binary"), allow_wide = FALSE, force_wide = FALSE, 
    compact_cpu = FALSE, compact_metal = FALSE, cuda_fit = NULL) {
    graph_mode <- match.arg(graph_mode)
    rows <- nrow(indices)
    width <- if (identical(graph_mode, "binary")) 
        n_cols
    else min(n_cols, edge_budget)
    float_input <- is_float32_matrix(distances)
    metal_compact <- compact_metal && allow_wide && float_input
    compact <- metal_compact || (compact_cpu && float_input && umap_resident_cpu_needs_compact(rows, 
        width, n_threads)) || (compact_metal && allow_wide && umap_csr_needs_wide(rows, 
        width))
    force_wide <- force_wide || compact
    umap_check_resident_csr_capacity(rows, width, n_threads = n_threads, allow_wide = allow_wide, 
        distance_bytes = if (float_input) 
            4
        else 8, compact = compact, cuda_fit = cuda_fit)
    umap_admit_wide_graph(rows, width, distances, graph_mode, allow_wide, force_wide)
    if (identical(graph_mode, "binary")) {
        graph <- umap_graph_csr_binary_union_cpp(indices, as.integer(col_start), 
            as.integer(n_cols), as.integer(n_threads), force_wide = force_wide)
        graph$graph_mode <- "binary"
        graph$offset_dtype <- graph$offset_dtype %||% "int32"
        graph$metal_compact_resident <- metal_compact
        return(umap_graph_keep_float32(graph, TRUE))
    }
    graph <- umap_graph_csr_float_cpp(indices, distances, as.integer(col_start), 
        as.integer(n_cols), as.integer(edge_budget), as.integer(n_threads), force_wide = force_wide)
    graph$graph_mode <- "fuzzy"
    graph$metal_compact_resident <- metal_compact
    if (!force_wide) 
        graph$offset_dtype <- graph$offset_dtype %||% "int32"
    umap_graph_keep_float32(graph, TRUE)
}

