# Source the two resident t-SNE commits from the published Figure 6 lock.
source("../file-backed-embeddings/export-fixed.R", local = TRUE)

tsne_sources <- function() {
    locks <- read.csv(file.path("../../../manuscript/jss/replication",
        "figure6-current/source-locks.csv"), colClasses = "character")
    pins <- subset(locks, cohort == "resident-tsne",
        select = c(package, exact_public_commit, tested_tree))
    order <- c("faissR", "fastEmbedR")
    stopifnot(identical(sort(pins$package), sort(order)),
        all(grepl("^[a-f0-9]{40}$", pins$exact_public_commit)),
        all(grepl("^[a-f0-9]{40}$", pins$tested_tree)))
    pins[match(order, pins$package), ]
}

check_tsne_builds <- function(packages = fixed_packages()) {
    pins <- tsne_sources()
    stopifnot(identical(sort(names(packages)), sort(pins$package)))
    for (i in seq_len(nrow(pins))) {
        name <- pins$package[i]
        pkg <- packages[[name]]
        if (!identical(pkg$revision, pins$exact_public_commit[i]))
            stop("Install the Figure 6 resident t-SNE revision of ", name)
        stopifnot(isTRUE(grepl("^[0-9a-f]{64}$", pkg$native_sha256)))
    }
    packages
}

if (sys.nframe() == 0L) {
    write.table(tsne_sources(), sep = ",", quote = FALSE,
        row.names = FALSE, col.names = FALSE)
}
