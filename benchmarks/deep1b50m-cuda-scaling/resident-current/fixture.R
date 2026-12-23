test_fixture <- function() {
    set.seed(42L)
    n <- 129L
    x <- matrix(rnorm(96L * n), n)
    x[1:32, ] <- 0
    d <- as.matrix(dist(x))
    diag(d) <- Inf
    ids <- t(apply(d, 1L, function(row) head(order(row), 30L)))
    dist <- matrix(d[cbind(as.vector(row(ids)), as.vector(ids))], n)
    list(x = float::fl(x), graph = list(indices = unname(ids), distances = float::fl(dist)),
        init = matrix(seq_len(2L * n) / 2^20, ncol = 2L))
}
