# Compile validate-knn.cpp once and source this file before either runner.
.resident_inputs <- function(x, knn, devices, workers, seed) {
    stopifnot(inherits(x, "float32"), ncol(x) == 96L, nrow(x) > 30L,
        is.list(knn), is.numeric(devices), length(devices) %in% c(1L, 2L, 4L, 8L),
        all(devices == seq_along(devices) - 1L), isTRUE(workers == 8L),
        isTRUE(seed == 42L))
    as.integer(devices)
}

.resident_clock <- function() {
    times <- list()
    stage <- function(name, expr) {
        start <- proc.time()[["elapsed"]]
        value <- force(expr)
        times[[name]] <<- proc.time()[["elapsed"]] - start
        value
    }
    list(stage = stage, values = function() times)
}

.resident_graph <- function(knn, n, workers, validate) {
    stopifnot(is.list(knn), is.null(knn[["packed_graph"]]),
        is.null(knn[["neighbor_corrections"]]),
        is.null(knn[["neighbor_repair"]]),
        is.null(attr(knn, "neighbor_repair", exact = TRUE)))
    expected <- list(index_base = 1L, exclude_self = TRUE, metric = "euclidean")
    for (name in names(expected)) {
        for (value in list(knn[[name]], attr(knn, name, exact = TRUE))) {
            if (!is.null(value) && !isTRUE(value == expected[[name]]))
                stop("Unexpected input graph metadata for ", name)
        }
    }
    ids <- knn[["indices"]]
    distances <- knn[["distances"]]
    stopifnot(validate(ids, distances, n, 30L, workers))
    c(list(indices = ids, distances = distances), expected)
}
