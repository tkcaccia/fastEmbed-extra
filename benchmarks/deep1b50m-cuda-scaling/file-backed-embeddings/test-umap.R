# Offline contract test. No package installation, input graph or GPU required.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
source(file.path(dirname(normalizePath(script)), "export-fixed.R"), chdir = TRUE)
source(file.path(dirname(normalizePath(script)), "umap.R"))
reject <- function(x) stopifnot(inherits(try(x, silent = TRUE), "try-error"))
pins <- read.csv(fixed_pin_file, colClasses = "character")
packages <- setNames(lapply(seq_len(nrow(pins)), function(i)
    list(version = pins$version[i], revision = pins$revision[i],
        native_sha256 = strrep("c", 64L))), pins$package)
stopifnot(identical(fixed_builds(packages), packages))
packages$fastEmbedR$revision <- strrep("0", 40L)
reject(fixed_builds(packages))
reject(fixed_devices("3"))
reject(fixed_devices("1.5"))
for (width in c(1L, 2L, 4L, 8L)) {
    gpu <- seq_len(width) - 1L
    request <- umap_call("saved", "xy.f32", as.character(width), run = list)
    stopifnot(identical(request, list("saved", output = "xy.f32",
        storage = "file_backed", backend = "cuda", devices = gpu,
        memory_limit = list(ram = 13743895347, vram = 4966055936),
        graph_mode = "fuzzy", seed = 42L, n.cores = 8L,
        checkpoint = FALSE, resume = FALSE)))
    owners <- rep(2591816408 / width, width)
    layout <- list(path = file.path(".", "xy.fuzzy.spectral.f32"))
    fit <- list(path = "xy.f32", nrow = 5e7, ncol = 2, method = "umap",
        backend = "cuda", layout_storage = "device", mode = "out_of_core_graph",
        optimizer = "synchronized_cuda_nccl", gpu_devices = gpu,
        native_backend_used = "native_cuda_umap_coordinated_nccl",
        graph = list(validated = TRUE, symmetrized = TRUE, storage = "reciprocal",
            source_k = 30, n_vertices = 5e7, n_edges = 2599713606,
            weight_method = "umap_fuzzy_union"),
        initialization = list(backend = "cuda", layout = layout,
            resources = list(basis_residency = "cuda", iterations = 50,
                resumed_iterations = 0, reciprocal_graph = TRUE,
                backend_used = "native_cuda_partially_cached_spectral",
                cuda_workspace_estimate_bytes = 100, memory_bytes_estimate = 200)),
        parameters = list(devices = gpu, gpu_identity = paste0("gpu", gpu),
            graph_storage = "reciprocal", graph_mode = "fuzzy",
            spectral_compression = TRUE, n_epochs = 200, negative_sample_rate = 5,
            seed = 42, n.cores = 8, learning_rate = 1, min_dist = .1,
            repulsion_strength = 1, resumed_from_epoch = 0, checkpoint_every = 0),
        resources = list(estimated_peak_ram_bytes = 200, owner_active_edges = owners,
            per_device_edge_visits = 200 * owners, reciprocal_graph = TRUE,
            active_directed_edges = sum(owners), device_buffer_bytes = 1296000000L,
            per_device_graph_cache_bytes = rep(1301021696L, width)),
        updates = list(edge_visits = 200 * sum(owners)))
    check <- function(x) umap_check(x, "xy.f32", width, TRUE)
    stopifnot(check(fit))
    reject(check(within(fit, parameters$n_epochs <- 199)))
    reject(check(within(fit, initialization$resources$iterations <- 25)))
    reject(check(within(fit, initialization$backend <- "cpu")))
    reject(check(within(fit, optimizer <- "streamed_cuda_sgd")))
    reject(check(within(fit, parameters$min_dist <- NULL)))
    reject(check(within(fit, graph$neighbor_repair <- list(rows = 42))))
    reject(check(within(fit, resources$per_device_edge_visits[1] <- 0)))
    reject(check(within(fit, resources$per_device_graph_cache_bytes[1] <- 5 * 2^30)))
    if (width > 1L) reject(check(within(fit, parameters$gpu_identity[] <- "same")))
}
cat("File-backed UMAP dispatch and output guards passed at 1, 2, 4, 8 devices.\n")
