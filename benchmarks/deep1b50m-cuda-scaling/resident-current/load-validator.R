# The build and fit run in separate processes on the GPU host.
load_validator <- function(path) {
    stopifnot(requireNamespace("Rcpp", quietly = TRUE))
    library_handle <- dyn.load(normalizePath(path, mustWork = TRUE))
    symbol <- getNativeSymbolInfo("fer_check_neighbors", library_handle)
    function(indices, distances, n, k, workers) {
        .Call(symbol, indices, distances, n, k, workers)
    }
}
